"""Append-only logical sequence overrides for edited or reordered footage."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

SEQUENCE_KINDS = ("main", "showcase", "other")


@dataclass(frozen=True, slots=True)
class SequenceOverride:
    seq: int
    video_id: str
    start_frame: int
    end_frame: int
    sequence_id: str
    sequence_kind: str
    note: str = ""
    reviewer: str = ""


def set_sequence_override(
    connection: Any,
    *,
    video_id: str,
    start_frame: int,
    end_frame: int,
    sequence_id: str,
    sequence_kind: str = "main",
    note: str = "",
    reviewer: str = "",
) -> int:
    """Append one sequence decision keyed by stable segment identity."""
    if not sequence_id.strip():
        raise ValueError("sequence_id must not be empty")
    if sequence_kind not in SEQUENCE_KINDS:
        raise ValueError(f"unknown sequence kind: {sequence_kind!r}")
    present = connection.execute(
        "SELECT 1 FROM segment WHERE video_id=? AND start_frame=? AND end_frame=?",
        [video_id, start_frame, end_frame],
    ).fetchone()
    if present is None:
        raise ValueError("sequence override must reference an existing segment")
    latest = int(connection.execute(
        "SELECT coalesce(max(seq), 0) FROM sequence_override").fetchone()[0])
    seq = int(connection.execute("SELECT nextval('sequence_override_seq')").fetchone()[0])
    while seq <= latest:
        seq = int(connection.execute("SELECT nextval('sequence_override_seq')").fetchone()[0])
    connection.execute(
        "INSERT INTO sequence_override VALUES (?, ?, ?, ?, ?, ?, now(), ?, ?)",
        [seq, video_id, start_frame, end_frame, sequence_id.strip(),
         sequence_kind, reviewer, note],
    )
    return seq


def current_sequence_overrides(connection: Any, video_id: str) -> dict[tuple[int, int], SequenceOverride]:
    rows = connection.execute(
        "SELECT seq,start_frame,end_frame,sequence_id,sequence_kind,note,reviewer "
        "FROM sequence_override_current WHERE video_id=?", [video_id]
    ).fetchall()
    return {
        (int(start), int(end)): SequenceOverride(
            int(seq), video_id, int(start), int(end), str(sequence_id),
            str(kind), str(note or ""), str(reviewer or ""),
        )
        for seq, start, end, sequence_id, kind, note, reviewer in rows
    }


__all__ = ["SEQUENCE_KINDS", "SequenceOverride", "current_sequence_overrides", "set_sequence_override"]
