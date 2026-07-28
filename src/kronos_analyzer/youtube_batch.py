"""Small, filesystem-backed batch processing for discovered YouTube videos.

This is intentionally a temporary orchestration layer.  The discovery SQLite
catalog remains discovery-only: a video is considered complete solely when its
per-video analysis artifact exists on disk.  Downloaded source files live at a
stable path so the ``source_video_path`` recorded by analysis continues to work
with ``view-analysis``.
"""

from __future__ import annotations

import logging
import sqlite3
import subprocess
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from .video_discovery import extract_title_points


logger = logging.getLogger(__name__)

DEFAULT_BATCH_SIZE = 20
DEFAULT_IDLE_SECONDS = 300.0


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


@dataclass(frozen=True)
class BatchCandidate:
    """A discovery catalog entry eligible for download and analysis."""

    video_id: str
    title: str
    published_at: str
    points: int
    raid_label: str = ""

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
        subprocess.run(
            [
                self.executable,
                "--no-playlist",
                "--no-progress",
                "--format",
                "bv*[ext=mp4]+ba[ext=m4a]/b[ext=mp4]/bv*+ba/b",
                "--merge-output-format",
                "mp4",
                "--remux-video",
                "mp4",
                "--output",
                str(destination),
                candidate.url,
            ],
            check=True,
        )
        return destination


class BatchRunner:
    """Drain discovered videos in batches without adding processing DB state.

    Failures are remembered only for this runner instance.  Consequently a
    looping invocation will not spin forever on one broken video, while a fresh
    command invocation naturally retries it from the permanent files.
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
        self._attempted_video_ids: set[str] = set()

    def run_batch(self) -> BatchResult:
        """Discover only if necessary, then download and analyze up to one batch."""

        self.paths.ensure_directories()
        discovery_ran = False
        candidates = self._eligible_candidates()
        if not candidates and self.discover is not None:
            discovery_ran = True
            try:
                self.discover()
            except Exception as exc:
                logger.exception("YouTube discovery failed")
                return BatchResult((), (), (), (BatchFailure("<discovery>", "discovery", str(exc)),), True)
            candidates = self._eligible_candidates()

        downloaded_backlog = [
            candidate
            for candidate in candidates
            if self.paths.video_path(candidate.video_id).is_file()
        ]
        # Drain already-downloaded work before fetching anything new. Both
        # queues retain the catalog's descending score order, and we do not
        # fill a short analysis batch with downloads while backlog exists.
        selected = (
            downloaded_backlog[:self.batch_size]
            if downloaded_backlog
            else candidates[:self.batch_size]
        )
        attempted: list[str] = []
        downloaded: list[str] = []
        analyzed: list[str] = []
        failures: list[BatchFailure] = []
        ready_for_analysis: list[BatchCandidate] = []

        # Keep downloading separate from analysis when this is a fresh-video
        # batch. The downloaded-backlog selection above makes this loop a set
        # of no-op existence checks while older videos await analysis.
        for candidate in selected:
            self._attempted_video_ids.add(candidate.video_id)
            attempted.append(candidate.video_id)
            source_path = self.paths.video_path(candidate.video_id)
            try:
                if not source_path.is_file():
                    self.downloader.download(candidate, source_path)
                    if not source_path.is_file():
                        raise RuntimeError(f"Downloader did not create {source_path}")
                    downloaded.append(candidate.video_id)
            except Exception as exc:
                logger.exception("Download failed for %s", candidate.video_id)
                failures.append(BatchFailure(candidate.video_id, "download", str(exc)))
                continue
            ready_for_analysis.append(candidate)

        for candidate in ready_for_analysis:
            source_path = self.paths.video_path(candidate.video_id)
            analysis_path = self.paths.analysis_path(candidate.video_id)
            try:
                self.analyzer(candidate, source_path, analysis_path)
                if not analysis_path.is_file():
                    raise RuntimeError(f"Analyzer did not create {analysis_path}")
                analyzed.append(candidate.video_id)
            except Exception as exc:
                logger.exception("Analysis failed for %s", candidate.video_id)
                failures.append(BatchFailure(candidate.video_id, "analysis", str(exc)))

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
                # Completed artifacts remain excluded by the filesystem. Clear
                # the in-memory guard only at this idle boundary so transient
                # failures can retry without forming a tight loop.
                self._attempted_video_ids.clear()

    def _eligible_candidates(self) -> list[BatchCandidate]:
        if not self.catalog_path.is_file():
            return []
        return [
            candidate
            for candidate in load_candidates(self.catalog_path, self.season)
            if candidate.video_id not in self._attempted_video_ids
            and not self.paths.analysis_path(candidate.video_id).is_file()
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
            SELECT v.video_id, v.title, v.published_at, MIN(r.raid_label)
            FROM videos AS v
            JOIN discoveries AS d ON d.video_id = v.video_id
            JOIN discovery_runs AS r ON r.id = d.run_id
            WHERE UPPER(r.raid_season) = ?
            GROUP BY v.video_id, v.title, v.published_at
            """,
            (normalized_season,),
        ).fetchall()
    except sqlite3.Error as exc:
        raise ValueError(f"Could not read discovery catalog {path}: {exc}") from exc
    finally:
        if "connection" in locals():
            connection.close()

    candidates: list[BatchCandidate] = []
    for video_id, title, published_at, raid_label in rows:
        video_id = str(video_id)
        points_text = extract_title_points(str(title))
        if points_text is None:
            continue
        try:
            _safe_video_id(video_id)
        except ValueError:
            logger.warning("Ignoring unsafe YouTube video ID in discovery catalog: %r", video_id)
            continue
        candidates.append(BatchCandidate(video_id, str(title), str(published_at), int(points_text), str(raid_label or "")))
    return sorted(candidates, key=lambda item: (-item.points, item.published_at, item.video_id))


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
    "DiscoveryRunner",
    "VideoAnalyzer",
    "VideoDownloader",
    "YtDlpDownloader",
    "load_candidates",
]
