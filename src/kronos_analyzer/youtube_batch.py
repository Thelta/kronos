"""YouTube batches with three editable, line-based state files."""

from __future__ import annotations

import logging
from contextlib import closing, contextmanager
from datetime import datetime, timedelta, timezone
import queue
import sqlite3
import subprocess
import threading
import time
import traceback
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from .video_discovery import DEFAULT_COLLECTION_DAYS, extract_title_points


logger = logging.getLogger(__name__)

DEFAULT_BATCH_SIZE = 20
DEFAULT_IDLE_SECONDS = 300.0
DISCOVERY_BACKOFF_INITIAL_SECONDS = 300.0
DISCOVERY_BACKOFF_MAX_SECONDS = 3600.0


@dataclass(frozen=True)
class BatchPaths:
    """The permanent on-disk layout for one season's downloaded videos."""

    root: Path

    @property
    def videos_dir(self) -> Path:
        """Directory holding source videos that must not be moved afterwards."""

        return self.root / "videos"

    @property
    def analysis_dir(self) -> Path:
        """Directory holding canonical per-video analysis DuckDB artifacts."""

        return self.root / "analysis"

    @property
    def logs_dir(self) -> Path:
        return self.root / "logs"

    @property
    def banned_channels_path(self) -> Path:
        """Shared, manually editable exclusion list for all seasons."""

        return self.root.parent / "banned-channels.txt"

    def queue_path(self, state: str) -> Path:
        return self.root / f"{state}.txt"

    @property
    def current_download_path(self) -> Path:
        return self.root / "current-download.txt"

    @property
    def current_analysis_path(self) -> Path:
        return self.root / "current-analysis.txt"

    def video_path(self, video_id: str) -> Path:
        """Return the permanent source path for a safe YouTube video ID."""

        return self.videos_dir / f"{_safe_video_id(video_id)}.mp4"

    def analysis_path(self, video_id: str) -> Path:
        """Return the canonical analysis path for a safe YouTube video ID."""

        return self.analysis_dir / f"{_safe_video_id(video_id)}.analysis.duckdb"

    def ensure_directories(self) -> None:
        """Create the layout, without altering existing downloaded files."""

        self.videos_dir.mkdir(parents=True, exist_ok=True)
        self.analysis_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class BatchCandidate:
    """A discovery catalog entry eligible for download and analysis."""

    video_id: str
    title: str
    published_at: str
    points: int
    raid_label: str = ""
    channel_id: str = ""

    @property
    def url(self) -> str:
        """The canonical watch URL used by downloaders."""

        return f"https://www.youtube.com/watch?v={self.video_id}"


class VideoDownloader(Protocol):
    """Download a candidate directly into its final, permanent source path."""

    def download(self, candidate: BatchCandidate, destination: Path) -> Path | None:
        """Download ``candidate`` to ``destination`` or raise on failure."""


class VideoAnalyzer(Protocol):
    """Analyze a permanent source video into the requested artifact path."""

    def __call__(
        self,
        candidate: BatchCandidate,
        source_video_path: Path,
        analysis_path: Path,
    ) -> object:
        """Analyze one candidate or raise on failure."""


class DiscoveryRunner(Protocol):
    """Populate the pre-existing discovery catalog when its queue is empty."""

    def __call__(self) -> object:
        """Run a single discovery pass or raise on failure."""


@dataclass(frozen=True)
class BatchFailure:
    """A failure isolated to one operation so the rest of a batch can continue."""

    video_id: str
    stage: str
    message: str


@dataclass(frozen=True)
class BatchResult:
    """Outcome of one batch cycle."""

    attempted_video_ids: tuple[str, ...]
    downloaded_video_ids: tuple[str, ...]
    analyzed_video_ids: tuple[str, ...]
    failures: tuple[BatchFailure, ...]
    discovery_ran: bool

    @property
    def attempted_count(self) -> int:
        """Number of candidates selected for this batch."""

        return len(self.attempted_video_ids)


class YtDlpDownloader:
    """Default downloader using an installed ``yt-dlp`` executable.

    ``yt-dlp`` writes to the supplied final filename.  The runner verifies that
    exact path exists before starting analysis, preserving a stable source path.
    """

    def __init__(self, executable: str = "yt-dlp") -> None:
        self.executable = executable

    def download(self, candidate: BatchCandidate, destination: Path) -> Path:
        """Download one video, merging streams to the requested MP4 path."""

        destination.parent.mkdir(parents=True, exist_ok=True)
        (destination.parent.parent / "logs").mkdir(parents=True, exist_ok=True)
        with (destination.parent.parent / "logs" / f"{candidate.video_id}.log").open("a+", encoding="utf-8", errors="replace") as output:
            attempt_start = output.tell()
            try:
                subprocess.run(
                    [
                        self.executable,
                        "--no-playlist",
                        "--no-progress",
                        "--format",
                        'bv*[vcodec~="^(vp9|vp09|avc1|h264|av01|av1)"][height<=1080]+ba/'
                        'b[vcodec~="^(vp9|vp09|avc1|h264|av01|av1)"][height<=1080]',
                        "--format-sort",
                        "res:1080,vcodec:vp9.2",
                        "--merge-output-format",
                        "mp4",
                        "--remux-video",
                        "mp4",
                        "--output",
                        str(destination),
                        candidate.url,
                    ],
                    check=True,
                    stdout=output,
                    stderr=subprocess.STDOUT,
                    # Ctrl+C targets the parent console group on Windows.  Keep a
                    # started yt-dlp process independent so runner shutdown can
                    # let its current download complete and join normally.
                    creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
                )
            except subprocess.CalledProcessError as exc:
                output.flush()
                output.seek(attempt_start)
                errors = [line.strip() for line in output if line.startswith("ERROR:")]
                reason = errors[-1] if errors else f"yt-dlp exited with status {exc.returncode}; see {output.name}"
                raise RuntimeError(reason) from exc
        return destination


class BatchRunner:
    """Overlap sequential downloads with single-worker analysis.

    The text state files are the source of truth.  The small in-memory queue
    only hands completed downloads from this invocation to the analyzer.
    """

    def __init__(
        self,
        catalog_path: Path,
        *,
        season: str,
        paths: BatchPaths,
        downloader: VideoDownloader,
        analyzer: VideoAnalyzer,
        discover: DiscoveryRunner | None = None,
        batch_size: int = DEFAULT_BATCH_SIZE,
        video_ids: Iterable[str] = (),
        direct_video_ids: bool = False,
        raid_boss: str | None = None,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if not season.strip():
            raise ValueError("season must not be empty")
        self.catalog_path = Path(catalog_path)
        self.season = season.strip().upper()
        self.paths = paths
        self.downloader = downloader
        self.analyzer = analyzer
        self.discover = discover
        self.batch_size = batch_size
        self.video_ids = frozenset(_safe_video_id(value) for value in video_ids)
        self.direct_video_ids = direct_video_ids
        self.raid_boss = raid_boss
        self._state_lock = threading.RLock()
        # Discovery is best-effort in the loop.  Keep retry state in memory so
        # transient API failures do not hammer the provider every poll.
        self._discovery_failures = 0
        self._next_discovery_at = 0.0

    def run_batch(self) -> BatchResult:
        """Discover if needed, then overlap downloads and analysis for one batch."""

        self.paths.ensure_directories()
        self._set_current(self.paths.current_download_path, None)
        self._set_current(self.paths.current_analysis_path, None)
        discovery_ran = False
        candidates = self._eligible_candidates()
        if (
            not candidates
            and self.discover is not None
            and time.monotonic() >= self._next_discovery_at
            and not self._historical_discovery_complete()
        ):
            discovery_ran = True
            try:
                outcome = self.discover()
                # ``2`` is the CLI's partial-failure status.  Retained results
                # remain usable, but the next pass must still be retried.
                if isinstance(outcome, int) and outcome != 0:
                    self._record_discovery_failure()
                else:
                    self._record_discovery_success()
            except Exception as exc:
                logger.exception("YouTube discovery failed")
                self._record_discovery_failure()
                # Discovery failures do not make a video permanently failed;
                # continue with anything already retained in the catalog.
                candidates = self._eligible_candidates()
                if not candidates:
                    return BatchResult((), (), (), (BatchFailure("<discovery>", "discovery", str(exc)),), True)
            candidates = self._eligible_candidates()

        downloaded_backlog = [
            candidate
            for candidate in candidates
            if self.paths.video_path(candidate.video_id).is_file()
        ]
        backlog = downloaded_backlog[:self.batch_size]
        backlog_ids = {candidate.video_id for candidate in backlog}
        downloads = [
            candidate for candidate in candidates
            if candidate.video_id not in backlog_ids and not self.paths.video_path(candidate.video_id).is_file()
        ][: self.batch_size - len(backlog)]
        selected = [*backlog, *downloads]
        attempted: list[str] = [candidate.video_id for candidate in selected]
        downloaded: list[str] = []
        analyzed: list[str] = []
        failures: list[BatchFailure] = []
        result_lock = threading.Lock()
        ready: queue.Queue[BatchCandidate | None] = queue.Queue(maxsize=2)
        ready_slots = threading.Semaphore(2)
        stop = threading.Event()
        worker_errors: list[Exception] = []

        def record_failure(candidate: BatchCandidate, stage: str, exc: Exception) -> None:
            self._move(candidate.video_id, "failure")
            with result_lock:
                failures.append(BatchFailure(candidate.video_id, stage, str(exc)))
            self._append_log(candidate.video_id, stage, "ERROR", traceback.format_exc())

        def acquire_ready_slot() -> bool:
            announced_wait = False
            while not stop.is_set():
                try:
                    if ready_slots.acquire(timeout=0.1):
                        if announced_wait:
                            logger.info("Downloader resumed: analysis freed a prefetch slot")
                        return True
                    if not announced_wait:
                        logger.info("Downloader paused: two prefetched videos are waiting for analysis")
                        announced_wait = True
                except KeyboardInterrupt:
                    raise
            return False

        def put_ready(candidate: BatchCandidate) -> bool:
            while not stop.is_set():
                try:
                    ready.put(candidate, timeout=0.1)
                    return True
                except queue.Full:
                    continue
            return False

        def download_worker() -> None:
            try:
                for candidate in downloads:
                    if stop.is_set():
                        break
                    # This file is deliberately reread so manual exclusions
                    # take effect without restarting a long batch.
                    if self._is_banned(candidate):
                        continue
                    # Reserve capacity before downloading. This bounds the
                    # number of completed, not-yet-analyzed videos at two.
                    if not acquire_ready_slot():
                        break
                    if self._is_banned(candidate):
                        ready_slots.release()
                        continue
                    self._set_current(self.paths.current_download_path, candidate.video_id)
                    try:
                        logger.info("Download started: %s", candidate.video_id)
                        self._append_log(candidate.video_id, "download", "INFO", "Starting download attempt")
                        self.downloader.download(candidate, self.paths.video_path(candidate.video_id))
                        if not self.paths.video_path(candidate.video_id).is_file():
                            raise RuntimeError(f"Downloader did not create {self.paths.video_path(candidate.video_id)}")
                        self._append_log(candidate.video_id, "download", "INFO", "download completed")
                        logger.info("Download completed: %s", candidate.video_id)
                        with result_lock:
                            downloaded.append(candidate.video_id)
                        self._set_current(self.paths.current_download_path, None)
                        if not put_ready(candidate):
                            ready_slots.release()
                            break
                    except Exception as exc:
                        record_failure(candidate, "download", exc)
                        ready_slots.release()
                    finally:
                        self._set_current(self.paths.current_download_path, None)
            except Exception as exc:
                with result_lock:
                    worker_errors.append(exc)
            finally:
                # Do not deadlock shutdown while the consumer is interrupted.
                while not stop.is_set():
                    try:
                        ready.put(None, timeout=0.1)
                        break
                    except queue.Full:
                        continue

        worker = threading.Thread(target=download_worker, name="youtube-download", daemon=False)
        worker.start()
        ready_backlog = iter(backlog)
        download_finished = False
        try:
            while True:
                candidate: BatchCandidate | None
                try:
                    candidate = next(ready_backlog)
                except StopIteration:
                    if download_finished:
                        break
                    try:
                        candidate = ready.get(timeout=0.1)
                    except queue.Empty:
                        continue
                    if candidate is None:
                        download_finished = True
                        continue
                    ready_slots.release()
                if self._is_banned(candidate):
                    continue
                self._set_current(self.paths.current_analysis_path, candidate.video_id)
                try:
                    self._append_log(candidate.video_id, "analysis", "INFO", "Starting analysis attempt")
                    with self._analysis_log(candidate.video_id, excluded_thread_id=worker.ident):
                        self.analyzer(candidate, self.paths.video_path(candidate.video_id), self.paths.analysis_path(candidate.video_id))
                    if not self.paths.analysis_path(candidate.video_id).is_file():
                        raise RuntimeError(f"Analyzer did not create {self.paths.analysis_path(candidate.video_id)}")
                    self._move(candidate.video_id, "analyzed")
                    self._append_log(candidate.video_id, "analysis", "INFO", "analysis completed")
                    with result_lock:
                        analyzed.append(candidate.video_id)
                except KeyboardInterrupt:
                    # Leave the persistent state pending so an intentional
                    # interruption is never mistaken for a failure.
                    raise
                except Exception as exc:
                    record_failure(candidate, "analysis", exc)
                finally:
                    self._set_current(self.paths.current_analysis_path, None)
        finally:
            stop.set()
            self._set_current(self.paths.current_analysis_path, None)
            # The active yt-dlp run is allowed to finish. The worker observes
            # stop before it begins another candidate or waits on a full queue.
            worker.join()
            self._set_current(self.paths.current_download_path, None)

        if worker_errors:
            raise worker_errors[0]

        return BatchResult(tuple(attempted), tuple(downloaded), tuple(analyzed), tuple(failures), discovery_ran)

    def run_forever(self, *, idle_seconds: float = DEFAULT_IDLE_SECONDS) -> Iterable[BatchResult]:
        """Yield batches forever, polling only after the current queue is drained.

        Consumer code can stop iteration on Ctrl+C.  A positive idle delay makes
        an empty catalog (or a catalog of failed attempts) safe to leave running.
        """

        if idle_seconds <= 0:
            raise ValueError("idle_seconds must be positive")
        while True:
            result = self.run_batch()
            yield result
            if result.attempted_count == 0:
                time.sleep(idle_seconds)

    def queue_counts(self) -> dict[str, int]:
        """Return how many videos sit in each persistent queue state."""

        with self._state_lock:
            return {state: len(self._read_queue(state)) for state in ("not-analyzed", "analyzed", "failure")}

    def _read_queue(self, state: str) -> list[str]:
        path = self.paths.queue_path(state)
        if not path.exists():
            return []
        return list(dict.fromkeys(_safe_video_id(line.strip()) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()))

    def _write_queue(self, state: str, ids: list[str]) -> None:
        path = self.paths.queue_path(state)
        temporary = path.with_suffix(".txt.tmp")
        temporary.write_text("".join(f"{video_id}\n" for video_id in ids), encoding="utf-8")
        temporary.replace(path)

    def _move(self, video_id: str, target: str) -> None:
        with self._state_lock:
            # Write the destination first so interruption cannot lose an ID.
            ids = self._read_queue(target)
            if video_id not in ids:
                self._write_queue(target, [*ids, video_id])
            for state in ("not-analyzed", "analyzed", "failure"):
                if state != target:
                    self._write_queue(state, [item for item in self._read_queue(state) if item != video_id])

    def _set_current(self, path: Path, video_id: str | None) -> None:
        with self._state_lock:
            temporary = path.with_suffix(".txt.tmp")
            temporary.write_text(f"{video_id}\n" if video_id else "", encoding="utf-8")
            temporary.replace(path)

    def _append_log(self, video_id: str, stage: str, level: str, message: str) -> None:
        timestamp = datetime.now(timezone.utc).isoformat()
        with self._state_lock:
            with (self.paths.logs_dir / f"{_safe_video_id(video_id)}.log").open("a", encoding="utf-8") as output:
                output.write(f"{timestamp} {level} {stage}: {message}\n")

    @contextmanager
    def _analysis_log(self, video_id: str, *, excluded_thread_id: int | None):
        """Capture analyzer package logs, including its child worker threads.

        The downloader writes directly to its own file and never attaches a
        root handler, so its concurrent output cannot leak into this handler.
        """
        handler = logging.FileHandler(self.paths.logs_dir / f"{_safe_video_id(video_id)}.log", encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        handler.addFilter(lambda record: record.thread != excluded_thread_id)
        package_logger = logging.getLogger("kronos_analyzer")
        previous_level = package_logger.level
        package_logger.addHandler(handler)
        package_logger.setLevel(logging.INFO)
        try:
            yield
        finally:
            package_logger.removeHandler(handler)
            package_logger.setLevel(previous_level)
            handler.close()

    def _banned_channels(self) -> set[str]:
        path = self.paths.banned_channels_path
        if not path.is_file():
            return set()
        return {line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()}

    def _is_banned(self, candidate: BatchCandidate) -> bool:
        return bool(candidate.channel_id) and candidate.channel_id in self._banned_channels()

    def _record_discovery_success(self) -> None:
        self._discovery_failures = 0
        self._next_discovery_at = 0.0

    def _record_discovery_failure(self) -> None:
        self._discovery_failures += 1
        delay = min(
            DISCOVERY_BACKOFF_MAX_SECONDS,
            DISCOVERY_BACKOFF_INITIAL_SECONDS * (2 ** (self._discovery_failures - 1)),
        )
        self._next_discovery_at = time.monotonic() + delay
        logger.warning("YouTube discovery retry deferred for %.0f seconds", delay)

    def _historical_discovery_complete(self) -> bool:
        """Return true after a historical season's final collection pass.

        A successful run before the collection window closes is insufficient:
        it may not have seen uploads from the final two weeks.  Missing or
        unpopulated catalogs remain discoverable, as do seasons with only
        failed or partial post-window runs.
        """
        if not self.catalog_path.is_file():
            return False
        try:
            connection = sqlite3.connect(f"{self.catalog_path.resolve().as_uri()}?mode=ro", uri=True)
            row = connection.execute(
                """
                SELECT rs.start_at, MAX(dr.started_at)
                FROM raid_seasons AS rs
                LEFT JOIN discovery_runs AS dr
                  ON UPPER(dr.raid_season) = UPPER(rs.season)
                 AND dr.status = 'success'
                WHERE UPPER(rs.season) = ?
                GROUP BY rs.season, rs.start_at
                """,
                (self.season,),
            ).fetchone()
        except sqlite3.Error:
            return False
        finally:
            if "connection" in locals():
                connection.close()
        if row is None or row[1] is None:
            return False
        try:
            collection_end = _parse_discovery_time(str(row[0])) + timedelta(days=DEFAULT_COLLECTION_DAYS)
            latest_success = _parse_discovery_time(str(row[1]))
        except ValueError:
            return False
        return datetime.now(timezone.utc) > collection_end and latest_success >= collection_end

    def _eligible_candidates(self) -> list[BatchCandidate]:
        candidates = load_candidates(self.catalog_path, self.season) if self.catalog_path.is_file() else []
        if self.direct_video_ids and self.video_ids:
            known_ids = {candidate.video_id for candidate in candidates}
            missing = self.video_ids - known_ids
            if missing:
                label = self.raid_boss
                if not label and self.catalog_path.is_file():
                    with closing(sqlite3.connect(f"{self.catalog_path.resolve().as_uri()}?mode=ro", uri=True)) as connection:
                        row = connection.execute(
                            "SELECT label FROM raid_seasons WHERE UPPER(season) = ?", (self.season,)
                        ).fetchone()
                    label = row[0] if row else None
                if not label:
                    raise ValueError("Direct video analysis needs a raid boss. Pass --raid-boss when local season metadata is unavailable.")
                from .raid_boss_catalog import resolve_raid_boss

                label = resolve_raid_boss(label).label
                candidates.extend(BatchCandidate(video_id, video_id, "", 0, label)
                                  for video_id in sorted(missing))
        states = ("not-analyzed", "analyzed", "failure")
        with self._state_lock:
            first_run = not any(self.paths.queue_path(state).exists() for state in states)
            queues = {state: self._read_queue(state) for state in states}
            # Terminal states win if a crash interrupted a move between files.
            terminal = set(queues["analyzed"]) | set(queues["failure"])
            queues["not-analyzed"] = [item for item in queues["not-analyzed"] if item not in terminal]
            known = set().union(*map(set, queues.values()))
            for candidate in candidates:
                if candidate.video_id not in known:
                    state = "analyzed" if first_run and self.paths.analysis_path(candidate.video_id).is_file() else "not-analyzed"
                    queues[state].append(candidate.video_id)
                    known.add(candidate.video_id)
            for state, ids in queues.items():
                self._write_queue(state, ids)
            pending = set(queues["not-analyzed"])
        # Exclusions never change a persistent queue file; they merely make an
        # ID unrunnable until the user removes its channel from the shared list.
        return [
            candidate for candidate in candidates
            if candidate.video_id in pending
            and (not self.video_ids or candidate.video_id in self.video_ids)
            and not self._is_banned(candidate)
        ]


def load_candidates(catalog_path: Path, season: str) -> list[BatchCandidate]:
    """Read season-scoped discovery candidates sorted by score, then stable ties.

    This intentionally opens the catalog read-only and never calls discovery
    database initialization, so batch processing cannot create tables or mutate
    the discovery history.
    """

    path = Path(catalog_path)
    if not path.is_file():
        raise FileNotFoundError(f"Discovery catalog not found: {path}")
    normalized_season = season.strip().upper()
    if not normalized_season:
        raise ValueError("season must not be empty")
    try:
        connection = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
        rows = connection.execute(
            """
            SELECT v.video_id, v.title, v.published_at, v.channel_id, MIN(r.raid_label)
            FROM videos AS v
            JOIN discoveries AS d ON d.video_id = v.video_id
            JOIN discovery_runs AS r ON r.id = d.run_id
            WHERE UPPER(r.raid_season) = ?
            GROUP BY v.video_id, v.title, v.published_at, v.channel_id
            """,
            (normalized_season,),
        ).fetchall()
    except sqlite3.Error as exc:
        raise ValueError(f"Could not read discovery catalog {path}: {exc}") from exc
    finally:
        if "connection" in locals():
            connection.close()

    candidates: list[BatchCandidate] = []
    for video_id, title, published_at, channel_id, raid_label in rows:
        video_id = str(video_id)
        points_text = extract_title_points(str(title))
        if points_text is None:
            continue
        try:
            _safe_video_id(video_id)
        except ValueError:
            logger.warning("Ignoring unsafe YouTube video ID in discovery catalog: %r", video_id)
            continue
        candidates.append(BatchCandidate(
            video_id, str(title), str(published_at), int(points_text),
            str(raid_label or ""), str(channel_id or ""),
        ))
    return sorted(candidates, key=lambda item: (-item.points, item.published_at, item.video_id))


def _parse_discovery_time(value: str) -> datetime:
    """Parse the UTC timestamps stored by the discovery catalog."""
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _safe_video_id(video_id: str) -> str:
    """Validate that a catalog ID cannot escape the season's file layout."""

    if not video_id or any(character not in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-" for character in video_id):
        raise ValueError(f"Unsafe YouTube video ID: {video_id!r}")
    return video_id


__all__ = [
    "BatchCandidate",
    "BatchFailure",
    "BatchPaths",
    "BatchResult",
    "BatchRunner",
    "DEFAULT_BATCH_SIZE",
    "DEFAULT_IDLE_SECONDS",
    "DISCOVERY_BACKOFF_INITIAL_SECONDS",
    "DISCOVERY_BACKOFF_MAX_SECONDS",
    "DiscoveryRunner",
    "VideoAnalyzer",
    "VideoDownloader",
    "YtDlpDownloader",
    "load_candidates",
]
