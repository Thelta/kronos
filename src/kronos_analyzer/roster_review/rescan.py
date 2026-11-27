"""Keep the review store in step with its analysis artifacts, in the background.

``review-serve`` points at analysis artifacts directly; nobody runs a separate
ingest. A daemon thread rescans the corpus every few seconds -- a ``stat`` per
artifact, so 200 files cost nothing -- and re-ingests only what changed (see
:mod:`.ingest` for what "changed" means). A fresh store fills in while the page
is already up; a re-analysed video is picked up on the next pass, its moved
segments re-attached or flagged ``needs_rereview`` exactly as a CLI re-ingest
would.

Locking
-------
The server has one DuckDB connection behind one lock. Reading L1 and running
signals happens outside it; only the per-video write takes it, so a verdict
save waits for at most one video's insert rather than a whole pass.

Each pass that finds work gets its own ``review_run`` row, so per-run history
still says which artifacts were read when.
"""

from __future__ import annotations

import threading
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from .ingest import (
    config_hash,
    derive_video,
    ingest_config,
    resolve_corpus,
    source_key,
    stale_paths,
    start_run,
    write_video,
)
from .join import StudentJoin
from .signals import DEFAULT_CARD_FLOOR, ExternalSources

# An artifact an analyzer is still writing cannot be opened; it gets retried on
# its next fingerprint change, and also after this long in case the writer
# finished without touching the file again.
UNREADABLE_RETRY_SECONDS = 60.0


@dataclass(slots=True)
class RescanStatus:
    """What the index page shows about the background ingest."""

    state: str = "starting"           # starting | ingesting | idle | error
    total: int = 0                    # artifacts in the corpus at last pass
    pending: int = 0                  # still to read in the current pass
    done: int = 0                     # read so far in the current pass
    current: str = ""                 # artifact being read right now
    last_check: float | None = None   # time.time() of the last finished pass
    # Most recent re-reads, newest first: (when, video_id, segments needing re-review).
    recent: list[tuple[float, str, int]] = field(default_factory=list)
    unreadable: list[str] = field(default_factory=list)
    error: str = ""
    # Videos written since the server started. The page compares it against
    # the value it was rendered with to offer a reload, never to force one.
    written: int = 0

    def snapshot(self) -> dict[str, Any]:
        return {
            "state": self.state, "total": self.total, "pending": self.pending,
            "done": self.done, "current": self.current,
            "last_check": self.last_check, "recent": list(self.recent),
            "unreadable": list(self.unreadable), "error": self.error,
            "written": self.written,
        }


class Rescanner:
    def __init__(
        self,
        *,
        connection: Any,
        lock: threading.Lock,
        store: Path,
        patterns: Sequence[str],
        join: StudentJoin,
        description_db: Path | None = None,
        card_floor: float = DEFAULT_CARD_FLOOR,
        card_margin: float = 0.0,
        interval: float = 5.0,
    ) -> None:
        self.connection = connection
        self.lock = lock
        self.store = store
        self.patterns = list(patterns)
        self.join = join
        self.description_db = description_db
        self.card_floor = card_floor
        self.card_margin = card_margin
        self.interval = interval
        self._status = RescanStatus()
        self._status_lock = threading.Lock()
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._retry_at: dict[str, float] = {}
        self._thread: threading.Thread | None = None

    # -- control ---------------------------------------------------------

    def start(self) -> None:
        self._thread = threading.Thread(
            target=self._loop, name="review-rescan", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()

    def poke(self) -> None:
        """Rescan now rather than at the next interval (page load)."""
        self._wake.set()

    def status(self) -> dict[str, Any]:
        with self._status_lock:
            return self._status.snapshot()

    def _update(self, **changes: Any) -> None:
        with self._status_lock:
            for name, value in changes.items():
                setattr(self._status, name, value)

    # -- work ------------------------------------------------------------

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self.scan_once()
            except Exception as error:  # noqa: BLE001 - the thread must survive
                traceback.print_exc()
                self._update(state="error", error=f"{type(error).__name__}: {error}")
            self._wake.wait(self.interval)
            self._wake.clear()

    def scan_once(self) -> int:
        """One pass. Returns how many artifacts were (re)read."""
        paths = resolve_corpus(self.patterns, exclude=[self.store])
        # A fresh ExternalSources per pass: its thumbnail cache is keyed by
        # video id and would otherwise serve a re-analysed video's old reading,
        # and its description cache would never see a new parse.
        sources = ExternalSources(description_db=self.description_db)
        config = ingest_config(sources, self.card_floor, self.card_margin)
        current_hash = config_hash(config)
        with self.lock:
            stale = stale_paths(self.connection, paths, current_hash)
            unreadable_keys = {
                key for (key,) in self.connection.execute(
                    "SELECT source_key FROM video_source WHERE NOT readable").fetchall()}
        # Unreadable artifacts whose fingerprint has not moved are only retried
        # on a timer; a fingerprint change puts them in `stale` on its own.
        now = time.time()
        pending = set(stale)
        for path in paths:
            key = source_key(path)
            if (key in unreadable_keys and path not in pending
                    and now >= self._retry_at.get(key, 0.0)):
                stale.append(path)

        if not stale:
            self._update(state="idle", total=len(paths), pending=0, current="",
                         last_check=time.time())
            return 0

        self._update(state="ingesting", total=len(paths), pending=len(stale),
                     done=0, error="")
        with self.lock:
            run_id = start_run(self.connection, patterns=self.patterns,
                               paths=stale, config=config)
        unreadable: list[str] = []
        for index, path in enumerate(stale):
            if self._stop.is_set():
                break
            self._update(current=Path(path).name)
            try:
                derived = derive_video(
                    path, join=self.join, sources=sources,
                    card_floor=self.card_floor, card_margin=self.card_margin)
            except OSError:
                continue  # vanished between glob and read
            with self.lock:
                write_video(self.connection, run_id, derived, current_hash)
                rereview = 0
                if derived.video is not None:
                    rereview = int(self.connection.execute(
                        "SELECT count(*) FROM segment WHERE video_id = ? "
                        "AND last_seen_run = ? AND needs_rereview",
                        [derived.video.video_id, run_id]).fetchone()[0])
            key = source_key(path)
            if derived.video is None:
                unreadable.append(path)
                self._retry_at[key] = time.time() + UNREADABLE_RETRY_SECONDS
            else:
                self._retry_at.pop(key, None)
                with self._status_lock:
                    self._status.recent.insert(
                        0, (time.time(), derived.video.video_id, rereview))
                    del self._status.recent[20:]
                    self._status.written += 1
            self._update(done=index + 1, pending=len(stale) - index - 1)
        self._update(state="idle", current="", last_check=time.time(),
                     unreadable=[Path(path).name for path in unreadable])
        return len(stale)


__all__ = ["RescanStatus", "Rescanner", "UNREADABLE_RETRY_SECONDS"]
