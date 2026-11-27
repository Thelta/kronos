"""Season-wide thumbnail analysis planning and execution.

Pure helpers for ``analyze-thumbnails``: pair ``<id>.jpg`` thumbnails with
``<id>.analysis.duckdb`` artifacts, decide what to skip, and run an injected
per-video callable while continuing past individual failures. Model loading and
cv2 stay in the CLI so these helpers remain cheap to test.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

THUMBNAIL_SUFFIXES = (".jpg", ".jpeg", ".png", ".webp")
ANALYSIS_SUFFIX = ".analysis.duckdb"


@dataclass(frozen=True, slots=True)
class ThumbnailJob:
    video_id: str
    thumbnail: Path
    analysis: Path
    artifact_output: Path


@dataclass(slots=True)
class ThumbnailBatchPlan:
    jobs: list[ThumbnailJob] = field(default_factory=list)
    missing_analysis: list[str] = field(default_factory=list)
    already_attached: list[str] = field(default_factory=list)


@dataclass(slots=True)
class ThumbnailBatchSummary:
    attached: list[str] = field(default_factory=list)
    failed: dict[str, str] = field(default_factory=dict)
    missing_analysis: list[str] = field(default_factory=list)
    already_attached: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "attached": len(self.attached),
            "failed": len(self.failed),
            "missing_analysis": len(self.missing_analysis),
            "already_attached": len(self.already_attached),
            "failures": dict(self.failed),
        }


def list_thumbnails(thumbnails_dir: Path) -> list[Path]:
    """Thumbnail images directly below the directory, sorted by video ID."""

    if not thumbnails_dir.is_dir():
        raise FileNotFoundError(f"Thumbnails directory was not found: {thumbnails_dir}")
    return sorted(
        (path for path in thumbnails_dir.iterdir()
         if path.is_file() and path.suffix.lower() in THUMBNAIL_SUFFIXES),
        key=lambda path: path.stem,
    )


def plan_thumbnail_batch(
    thumbnails_dir: Path,
    analysis_dir: Path,
    artifact_dir: Path | None = None,
    *,
    video_ids: Iterable[str] = (),
    force: bool = False,
    is_attached: Callable[[Path], bool] = lambda _path: False,
) -> ThumbnailBatchPlan:
    """Pair thumbnails with analysis artifacts and drop what needs no work.

    ``is_attached`` is only consulted for artifacts that exist, and not at all
    under ``force``. ``video_ids`` restricts the plan; an empty value means every
    thumbnail.
    """

    wanted = set(video_ids)
    output_dir = artifact_dir or thumbnails_dir
    plan = ThumbnailBatchPlan()
    for thumbnail in list_thumbnails(thumbnails_dir):
        video_id = thumbnail.stem
        if wanted and video_id not in wanted:
            continue
        analysis = analysis_dir / f"{video_id}{ANALYSIS_SUFFIX}"
        if not analysis.is_file():
            plan.missing_analysis.append(video_id)
            continue
        if not force and is_attached(analysis):
            plan.already_attached.append(video_id)
            continue
        plan.jobs.append(ThumbnailJob(video_id, thumbnail, analysis, output_dir / f"{video_id}.json"))
    return plan


def run_thumbnail_batch(
    plan: ThumbnailBatchPlan,
    process: Callable[[ThumbnailJob], Any],
) -> ThumbnailBatchSummary:
    """Run ``process`` for every job; one video's error never stops the rest."""

    summary = ThumbnailBatchSummary(
        missing_analysis=list(plan.missing_analysis),
        already_attached=list(plan.already_attached),
    )
    total = len(plan.jobs)
    for index, job in enumerate(plan.jobs, start=1):
        try:
            process(job)
        except Exception as exc:  # noqa: BLE001 - reported per video, batch continues
            logger.error("Thumbnail analysis failed video=%s error=%s", job.video_id, exc)
            summary.failed[job.video_id] = f"{type(exc).__name__}: {exc}"
        else:
            summary.attached.append(job.video_id)
            logger.info("Thumbnail attached %d/%d video=%s", index, total, job.video_id)
    return summary
