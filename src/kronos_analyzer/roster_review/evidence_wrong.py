"""Why a signal deviated: it misread its evidence, or the evidence was wrong.

Fixing a roster already records that a signal was wrong. It does not record
*how*, and the two ways are not interchangeable when the deviations become a
training set:

* the signal misread its evidence -- a training example, the model should have
  read the image or the line correctly;
* the evidence itself was wrong -- the uploader wrote the wrong team in the
  description, or put a team in the thumbnail they never ran. The signal read a
  wrong source correctly. Training on it teaches the model to misread a picture
  it already got right.

Only a human can tell those apart, which is why this is a table and not a
derivation from anything already stored.

Why only ``thumbnail`` and ``description``
------------------------------------------
Those two are uploader-authored: a person typed the line or built the image, and
a person can be wrong about their own run. ``character_select`` and ``cards``
are game footage. Footage can be blurry, cropped or misread, but it cannot be
*wrong* about what the game displayed, so the distinction this table draws does
not exist there. The restriction is a CHECK in the schema rather than a UI
convention, because a meaningless mark that is only discouraged by the UI is one
refactor away from being written.

Why per (segment, signal, student)
----------------------------------
An uploader wrong about one student in a thumbnail is usually right about the
other five. A per-column flag would throw those five away, which is the same
data loss this table exists to prevent, just in the other direction.

Append-only, keyed on the stable segment identity ``(video_id, start_frame,
end_frame)`` -- never ``attempt_index``/``team_index``, which move when
segmentation is re-derived. Highest ``seq`` wins and ``wrong = FALSE`` is how a
mark is taken back, so a reviewer changing their mind is recorded rather than
erased.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

# The uploader-authored signals: the only ones whose evidence a human can author
# and therefore get wrong. Mirrors the CHECK on `evidence_wrong.signal`; the
# schema is the enforcement, this is the lookup the UI asks.
EVIDENCE_AUTHORED_SIGNALS = ("thumbnail", "description")


@dataclass(frozen=True, slots=True)
class EvidenceWrongMark:
    """One standing mark: this signal's evidence was wrong about this student."""

    seq: int
    video_id: str
    start_frame: int
    end_frame: int
    signal: str
    sid: str
    note: str


def set_evidence_wrong(
    connection: Any,
    *,
    video_id: str,
    start_frame: int,
    end_frame: int,
    signal: str,
    sid: str,
    wrong: bool,
    note: str = "",
) -> int:
    """Append one mark (or its retraction). Never updates, never deletes."""
    if signal not in EVIDENCE_AUTHORED_SIGNALS:
        # Rejected rather than ignored: silently dropping a mark would leave the
        # reviewer believing they recorded something they did not.
        raise ValueError(
            f"signal {signal!r} is not uploader-authored; evidence-wrong applies "
            f"only to {', '.join(EVIDENCE_AUTHORED_SIGNALS)} -- game footage can "
            f"be misread but not wrong")
    latest = int(connection.execute(
        "SELECT coalesce(max(seq), 0) FROM evidence_wrong").fetchone()[0])
    seq = int(connection.execute(
        "SELECT nextval('evidence_wrong_seq')").fetchone()[0])
    while seq <= latest:
        seq = int(connection.execute(
            "SELECT nextval('evidence_wrong_seq')").fetchone()[0])
    connection.execute(
        "INSERT INTO evidence_wrong VALUES (?, ?, ?, ?, ?, ?, ?, now(), ?)",
        [seq, video_id, int(start_frame), int(end_frame), signal, sid,
         bool(wrong), note.strip()],
    )
    return seq


def sync_segment_marks(
    connection: Any,
    *,
    video_id: str,
    start_frame: int,
    end_frame: int,
    marked: Iterable[tuple[str, str]],
    offered: Iterable[tuple[str, str]],
    note: str = "",
) -> tuple[int, int]:
    """Bring one segment's marks in line with a submitted verdict.

    ``marked`` is what the reviewer ticked, ``offered`` is every (signal, sid)
    pair the form actually showed a tick-box for. Only pairs that *changed*
    are appended: a mark that already stands is left alone rather than
    re-appended on every save, and a pair that was marked and is now unticked
    gets an explicit ``wrong = FALSE`` retraction.

    Restricting retractions to ``offered`` is what keeps a save from silently
    clearing a mark whose row is not on the page -- a claim that has since
    disappeared from the signal's output still has a standing mark, and the
    absence of a tick-box for it is not the reviewer unticking it.

    Returns ``(added, retracted)``.
    """
    marked = {(s, i) for s, i in marked}
    offered = {(s, i) for s, i in offered} | marked
    standing = {
        (str(signal), str(sid))
        for signal, sid in connection.execute(
            "SELECT signal, sid FROM evidence_wrong_current "
            "WHERE video_id = ? AND start_frame = ? AND end_frame = ?",
            [video_id, int(start_frame), int(end_frame)],
        ).fetchall()
    }
    added = retracted = 0
    for signal, sid in sorted(marked - standing):
        set_evidence_wrong(
            connection, video_id=video_id, start_frame=start_frame,
            end_frame=end_frame, signal=signal, sid=sid, wrong=True, note=note)
        added += 1
    for signal, sid in sorted((standing & offered) - marked):
        set_evidence_wrong(
            connection, video_id=video_id, start_frame=start_frame,
            end_frame=end_frame, signal=signal, sid=sid, wrong=False, note=note)
        retracted += 1
    return added, retracted


def segment_marks(
    connection: Any, video_id: str, start_frame: int, end_frame: int,
) -> set[tuple[str, str]]:
    """The (signal, sid) marks currently standing for one segment."""
    return {
        (str(signal), str(sid))
        for signal, sid in connection.execute(
            "SELECT signal, sid FROM evidence_wrong_current "
            "WHERE video_id = ? AND start_frame = ? AND end_frame = ?",
            [video_id, int(start_frame), int(end_frame)],
        ).fetchall()
    }


def video_marks(connection: Any, video_id: str) -> set[tuple[int, int, str, str]]:
    """Every standing mark on one video, keyed by segment as well as signal."""
    return {
        (int(start), int(end), str(signal), str(sid))
        for start, end, signal, sid in connection.execute(
            "SELECT start_frame, end_frame, signal, sid FROM evidence_wrong_current "
            "WHERE video_id = ?", [video_id],
        ).fetchall()
    }


def evidence_wrong_counts(connection: Any) -> dict[str, int]:
    """How often each uploader-authored signal had wrong evidence.

    The separate, interesting number this table makes answerable: not "how bad
    is the recogniser" but "how often do uploaders misdescribe their own runs".
    """
    rows = connection.execute(
        "SELECT signal, count(*) FROM evidence_wrong_current GROUP BY 1 ORDER BY 1"
    ).fetchall()
    return {str(signal): int(count) for signal, count in rows}


__all__ = [
    "EVIDENCE_AUTHORED_SIGNALS",
    "EvidenceWrongMark",
    "evidence_wrong_counts",
    "segment_marks",
    "set_evidence_wrong",
    "sync_segment_marks",
    "video_marks",
]
