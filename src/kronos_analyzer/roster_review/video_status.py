"""Whether a whole video belongs in the dataset at all (append-only).

A video that is off-target -- the search that discovered it returned something
that is not this raid, or not gameplay at all -- must be excluded from the
published dataset without losing the fact that it was looked at and rejected.

Why this is a table and not a column on ``video``
-------------------------------------------------
``video.last_seen_run`` is rewritten by every ingest (``INSERT OR REPLACE``), so
anything living on that row is one re-derivation away from being silently
overwritten. A human decision must never be exposed to re-derivation, so it
lives in its own append-only table keyed on ``video_id`` -- the YouTube id, a
natural key that survives re-analysis untouched. None of the frame-bound
re-attachment machinery in :mod:`.reattach` is needed or wanted here.

Why disabled videos keep being ingested
---------------------------------------
Filtering happens at read/export time, never at ingest. Skipping a disabled
video would save a few seconds of ingest and make re-enabling it require a full
re-ingest to get its claims back; the decision has to be as cheap to reverse as
it was to make, because a mis-drop is otherwise unrecoverable in practice.

Why the reason is an enum plus a free-text note
-----------------------------------------------
"How many videos were excluded, and why" is a question a published dataset has
to answer without archaeology. Free text cannot be counted and will not be
consistent across a season of reviewing; the note carries the specifics that
would not fit a category.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

VIDEO_STATUSES = ("enabled", "disabled")

# Grounded in how this corpus is assembled and in what the review store can
# actually distinguish, not in categories invented for symmetry. Videos enter
# via keyword+date-window YouTube search (see `video_discovery`), so the failure
# modes are search precision, footage readability, and our own segmentation.
#
# The split that matters is between "this video should never have been in the
# dataset" (wrong_raid, not_gameplay, duplicate) and "this video is on-topic but
# something on our side failed" (unreadable_footage, segmentation_broken). The
# first group is a discovery-precision number; the second is a bug backlog. A
# single "excluded" count that mixed them would hide the fact that a rising
# exclusion rate is our code getting worse rather than YouTube getting noisier.
DISABLE_REASONS: dict[str, str] = {
    "wrong_raid": "not this raid, boss or difficulty",
    "not_gameplay": "commentary, guide or showcase -- no readable run",
    "duplicate": "the same run already in the corpus under another id",
    "unreadable_footage": "on-topic but the frames cannot be read (overlay, crop, edit)",
    "segmentation_broken": "our segmentation produced nonsense for this video",
    "other": "anything else -- note required",
}


@dataclass(frozen=True, slots=True)
class VideoStatusRecord:
    seq: int
    video_id: str
    status: str
    reason: str
    note: str


def set_video_status(
    connection: Any,
    *,
    video_id: str,
    status: str,
    reason: str = "",
    note: str = "",
) -> int:
    """Append a video-level enable/disable decision. Never updates, never deletes.

    Re-enabling is an append of ``enabled``; the disabling row stays in history,
    so a mis-drop and its reversal are both inspectable afterwards.
    """
    if status not in VIDEO_STATUSES:
        raise ValueError(f"unknown video status: {status!r}")
    note = note.strip()
    if status == "disabled":
        if reason not in DISABLE_REASONS:
            raise ValueError(
                f"unknown disable reason: {reason!r}; "
                f"expected one of {', '.join(sorted(DISABLE_REASONS))}")
        if reason == "other" and not note:
            # `other` exists so a reviewer is never forced to mis-file a video
            # into a category that does not fit. Without a note it carries no
            # information at all and defeats the point of having an enum.
            raise ValueError("reason 'other' requires a note saying why")
    else:
        # A re-enable is not a categorised decision; keeping a stale reason on
        # it would make the current row read as a disablement to any query that
        # looks at `reason` without also checking `status`.
        reason = ""
    if not connection.execute(
        "SELECT count(*) FROM video WHERE video_id = ?", [video_id]
    ).fetchone()[0]:
        raise ValueError(f"no such video: {video_id}")

    latest = int(connection.execute(
        "SELECT coalesce(max(seq), 0) FROM video_status").fetchone()[0])
    seq = int(connection.execute(
        "SELECT nextval('video_status_seq')").fetchone()[0])
    while seq <= latest:
        seq = int(connection.execute(
            "SELECT nextval('video_status_seq')").fetchone()[0])
    connection.execute(
        "INSERT INTO video_status VALUES (?, ?, ?, ?, ?, now())",
        [seq, video_id, status, reason, note],
    )
    return seq


def current_video_status(connection: Any) -> dict[str, VideoStatusRecord]:
    """Current decision per video. Videos never decided on are absent."""
    rows = connection.execute(
        "SELECT seq, video_id, status, reason, note FROM video_status_current"
    ).fetchall()
    return {
        str(video_id): VideoStatusRecord(
            seq=int(seq), video_id=str(video_id), status=str(status),
            reason=reason or "", note=note or "")
        for seq, video_id, status, reason, note in rows
    }


def disabled_reason_counts(connection: Any) -> dict[str, int]:
    """How many videos are currently excluded, per reason. The dataset answer."""
    rows = connection.execute(
        "SELECT reason, count(*) FROM video_status_current "
        "WHERE status = 'disabled' GROUP BY 1 ORDER BY 1").fetchall()
    return {str(reason): int(count) for reason, count in rows}


__all__ = [
    "DISABLE_REASONS",
    "VIDEO_STATUSES",
    "VideoStatusRecord",
    "current_video_status",
    "disabled_reason_counts",
    "set_video_status",
]
