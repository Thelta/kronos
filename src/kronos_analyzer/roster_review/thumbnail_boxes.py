"""Where each student sits in a video's thumbnail, read from the L1 analysis.

The review store records *that* the thumbnail signal named a student; only the
per-video analysis artifact records *where in the picture* it saw them. Read at
display time rather than copied into the review store: the boxes are already
durable in L1, and duplicating them would add a re-ingest step to keep two
copies of an immutable fact agreeing.

``is_current`` is mandatory, not defensive
------------------------------------------
``analyze-thumbnail`` has been run twice over this corpus, so every video has
two ``thumbnail_analysis`` rows and only one is current. Measured across all 147
analysis files: 2730 slot rows unfiltered, 1416 with the filter, and every file
has exactly one current analysis. Without the filter every box is drawn twice
and half of them come from the superseded run.

Connections
-----------
Opened read-only, one per read, and deliberately NOT routed through the review
server's single write connection and its lock: DuckDB takes an exclusive file
lock per database, but these are *different* databases, and borrowing the review
lock would serialise every evidence request behind verdict writes for no reason.

The cache key carries the file's mtime so re-running the analyser while the
review server is up is picked up on the next request instead of serving boxes
from a superseded run until someone restarts.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import duckdb


@dataclass(frozen=True, slots=True)
class ThumbnailBox:
    """One detected student portrait in the thumbnail, in image pixels."""

    team_index: int
    slot_index: int
    sid: str | None
    character_id: str | None
    x1: int
    y1: int
    x2: int
    y2: int

    def as_percent(self, width: int, height: int) -> tuple[float, float, float, float]:
        """``(left, top, width, height)`` in percent, for CSS positioning.

        Percentages rather than pixels so the overlay tracks the rendered image
        at whatever size the browser lays it out at, with no client-side
        measurement and nothing to re-run on resize.
        """
        if width <= 0 or height <= 0:
            return (0.0, 0.0, 0.0, 0.0)
        return (
            100.0 * self.x1 / width,
            100.0 * self.y1 / height,
            100.0 * (self.x2 - self.x1) / width,
            100.0 * (self.y2 - self.y1) / height,
        )


@dataclass(frozen=True, slots=True)
class ThumbnailLayout:
    """The current thumbnail analysis for one video: image, size and boxes."""

    image_path: str
    image_width: int
    image_height: int
    boxes: tuple[ThumbnailBox, ...]

    def box(self, team_index: int, slot_index: int) -> ThumbnailBox | None:
        for candidate in self.boxes:
            if candidate.team_index == team_index \
                    and candidate.slot_index == slot_index:
                return candidate
        return None


def _read(path: str) -> ThumbnailLayout | None:
    connection: Any = duckdb.connect(path, read_only=True)
    try:
        tables = {
            str(name) for (name,) in connection.execute(
                "SELECT table_name FROM information_schema.tables").fetchall()
        }
        if not {"thumbnail_analysis", "thumbnail_team_slots"} <= tables:
            return None
        header = connection.execute(
            "SELECT source_image_path, image_width, image_height "
            "FROM thumbnail_analysis WHERE is_current").fetchall()
        if len(header) != 1:
            # Exactly one current analysis is the invariant the whole join rests
            # on. Zero or several means the artifact is in a state this reader
            # cannot interpret, and drawing boxes from an arbitrary one of them
            # would put a box on the wrong student without saying so.
            return None
        image_path, width, height = header[0]
        rows = connection.execute(
            "SELECT s.team_index, s.slot_index, s.student_id, s.character_id, "
            "       s.box_x1, s.box_y1, s.box_x2, s.box_y2 "
            "FROM thumbnail_team_slots s "
            "JOIN thumbnail_analysis a ON a.analysis_id = s.analysis_id "
            "WHERE a.is_current "
            "ORDER BY s.team_index, s.slot_index").fetchall()
    finally:
        connection.close()
    boxes = tuple(
        ThumbnailBox(
            team_index=int(team), slot_index=int(slot),
            sid=str(sid) if sid is not None else None,
            character_id=str(character) if character is not None else None,
            x1=int(x1), y1=int(y1), x2=int(x2), y2=int(y2))
        for team, slot, sid, character, x1, y1, x2, y2 in rows
        if None not in (x1, y1, x2, y2)
    )
    return ThumbnailLayout(
        image_path=str(image_path or ""),
        image_width=int(width or 0), image_height=int(height or 0),
        boxes=boxes)


@lru_cache(maxsize=64)
def _cached(path: str, mtime: float) -> ThumbnailLayout | None:  # noqa: ARG001
    # `mtime` is part of the key and nothing else: a re-analysed file is a cache
    # miss rather than a stale hit.
    return _read(path)


def layout_for(analysis_path: str | Path) -> ThumbnailLayout | None:
    """The current thumbnail layout for one video, or None if unreadable.

    Never raises: a missing or half-written analysis artifact must degrade to
    "no box shown", not to a broken review page.
    """
    path = Path(analysis_path)
    try:
        mtime = path.stat().st_mtime
    except OSError:
        return None
    try:
        return _cached(str(path), mtime)
    except Exception:  # noqa: BLE001 - see docstring; evidence is never critical
        return None


__all__ = ["ThumbnailBox", "ThumbnailLayout", "layout_for"]
