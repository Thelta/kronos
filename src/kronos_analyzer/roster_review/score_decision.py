"""Append-only reviewer decisions on which score a video publishes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

SCORE_SOURCES = ("auto", "title", "result", "calculated", "none")


@dataclass(frozen=True, slots=True)
class ScoreDecision:
    seq: int
    video_id: str
    source: str
    score: int | None
    note: str

    @property
    def overrides(self) -> bool:
        """Whether the export publishes this decision instead of its default rule."""
        return self.source != "auto"


def set_score_decision(connection: Any, *, video_id: str, source: str,
                       score: int | None = None, note: str = "") -> int:
    """Append a decision. Never updates, never deletes; ``auto`` undoes one."""
    if source not in SCORE_SOURCES:
        raise ValueError(f"unknown score source: {source!r}")
    if source in ("auto", "none"):
        score = None
    elif score is None or score <= 0:
        raise ValueError(f"source {source!r} needs a positive score")
    if not connection.execute(
            "SELECT count(*) FROM video WHERE video_id = ?", [video_id]).fetchone()[0]:
        raise ValueError(f"no such video: {video_id}")
    # Same guard as video_status: a restored store can hold rows above the
    # sequence's position, and the sequence must never hand out one of those.
    latest = int(connection.execute(
        "SELECT coalesce(max(seq), 0) FROM score_decision").fetchone()[0])
    seq = int(connection.execute("SELECT nextval('score_decision_seq')").fetchone()[0])
    while seq <= latest:
        seq = int(connection.execute("SELECT nextval('score_decision_seq')").fetchone()[0])
    connection.execute("INSERT INTO score_decision VALUES (?, ?, ?, ?, ?, now())",
                       [seq, video_id, source, score, note.strip()])
    return seq


def current_score_decisions(connection: Any, video_id: str | None = None) -> dict[str, ScoreDecision]:
    """Current decision per video. Videos never decided on are absent.

    A store from before the table existed reads as having no decisions.
    """
    tables = {str(row[0]) for row in connection.execute("SHOW TABLES").fetchall()}
    if "score_decision_current" not in tables:
        return {}
    rows = connection.execute(
        "SELECT seq, video_id, source, score, note FROM score_decision_current "
        "WHERE ? IS NULL OR video_id = ?", [video_id, video_id]).fetchall()
    return {str(video): ScoreDecision(int(seq), str(video), str(source),
                                      int(score) if score is not None else None, note or "")
            for seq, video, source, score, note in rows}


__all__ = ["SCORE_SOURCES", "ScoreDecision", "current_score_decisions", "set_score_decision"]
