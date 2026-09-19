"""Append-only human verdicts (phase 2 write path).

Every write is an INSERT. No verdict is ever mutated or deleted: changing your
mind appends a new row with a higher ``seq``, and ``truth_current`` picks the
latest exactly the way ``claim_current`` picks the latest ingest. That means the
history of a reviewer's decisions is itself data -- a segment that was confirmed,
then corrected, then corrected differently is a stronger signal about how hard
that segment is than any single verdict.

Writes never touch L1 and never touch ``signal_claim``: the review store only
ever gains rows.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

STATUSES = ("confirmed", "corrected", "unverifiable", "not_a_team")

# Statuses that settle a segment without producing a roster. They store no
# members and contribute no `deviation` rows, but they are NOT interchangeable
# and nothing may collapse them into one another or into a shared bucket:
#   unverifiable -- "I cannot judge this segment" (formation screen never shown,
#                   thumbnail cropped). A fact about the footage.
#   not_a_team   -- "this is not a team and does not belong in the dataset": an
#                   informational or explanatory transition that segmentation
#                   split out as if it were a team. A fact about *our* code.
# The second is a diagnostic: if it climbs past a handful, the fix is
# phase_normalization's segmentation, not the owner hand-dropping segments every
# season. Averaged into `unverifiable` that signal disappears.
ROSTERLESS_STATUSES = ("unverifiable", "not_a_team")

# A Blue Archive team fields at most six students, so a larger *verdict* is a
# data-entry slip -- a stray click, a stale prefill -- and not a rare team.
#
# This cap applies to the human truth path only. Signal claims are deliberately
# left uncapped: `character_select` and `l1_roster` emit several members at the
# same `rank` when a display name is genuinely ambiguous (ホシノ（臨戦）is both
# 10098 and 10099, two different units), so a claim of eight members can be six
# slots read correctly. Capping claims would delete that information; capping
# truth only removes a mistake.
MAX_ROSTER_SIZE = 6


@dataclass(frozen=True, slots=True)
class TruthMember:
    sid: str
    slot_index: int | None = None
    level: int | None = None
    star: int | None = None
    # Which signal's slot ordering placed this member; see :mod:`.slots`. NULL
    # on every verdict written before slot ordering existed, and those are never
    # backfilled -- their `slot_index` is the reviewer's click order and saying
    # so is more useful than guessing a position years after the fact.
    slot_source: str | None = None


@dataclass(frozen=True, slots=True)
class TruthRecord:
    seq: int
    video_id: str
    start_frame: int
    end_frame: int
    status: str
    note: str
    reviewer: str
    members: tuple[TruthMember, ...]


def resolve_status(
    prefill: Sequence[str],
    submitted: Sequence[str],
    prefill_stars: Mapping[str, int | None] | None = None,
    submitted_stars: Mapping[str, int | None] | None = None,
) -> str:
    """``confirmed`` when the reviewer accepted the prefill, else ``corrected``.

    Derived rather than asked for. Making the reviewer classify their own edit
    is a second decision per segment for no information gain, and it is the kind
    of bookkeeping people get wrong when tired -- the store can see whether the
    roster changed.

    A star-only change counts as ``corrected``. The star prefill is a signal's
    proposal exactly like the roster prefill is, so overriding it is the
    reviewer disagreeing with a signal -- and that disagreement is the entire
    reason stars are being collected, because it is what will eventually settle
    which of ``thumbnail`` and ``l1_roster`` is misreading the badge. Recording
    it as ``confirmed`` would hide the one datum the exercise is for.

    Note for anyone counting statuses across time: the 212 verdicts written
    before stars existed were judged on the roster alone, so a rise in
    ``corrected`` after this point is partly a definition change and not only a
    change in the corpus. Both star maps default to empty, which reproduces the
    old behaviour exactly for every caller that does not pass them.
    """
    if set(prefill) != set(submitted):
        return "corrected"
    before = prefill_stars or {}
    after = submitted_stars or {}
    # Compared only over the roster actually saved: a stale star left behind for
    # a student the reviewer removed is not a correction, it is a dead entry.
    for sid in set(submitted):
        if before.get(sid) != after.get(sid):
            return "corrected"
    return "confirmed"


def write_truth(
    connection: Any,
    *,
    video_id: str,
    start_frame: int,
    end_frame: int,
    status: str,
    members: Iterable[TruthMember],
    note: str = "",
    reviewer: str = "",
) -> int:
    """Append a verdict plus a snapshot of the claims it was judged against."""
    if status not in STATUSES:
        raise ValueError(f"unknown truth status: {status!r}")
    members = tuple(members)
    if status in ROSTERLESS_STATUSES and members:
        # Both statuses assert that this segment contributes no roster --
        # `unverifiable` because it cannot be read, `not_a_team` because there is
        # no team there. Storing members alongside either would make the segment
        # look reviewed-with-a-roster to every downstream reader.
        raise ValueError(f"{status} verdicts cannot carry members")
    if len(members) > MAX_ROSTER_SIZE:
        # Last line of defence, below the web form's own check: any caller that
        # reaches the store at all is subject to it.
        raise ValueError(
            f"a team is at most {MAX_ROSTER_SIZE} students; "
            f"{len(members)} were submitted")

    # Restored/imported verdicts can be ahead of the persisted sequence. Keep
    # using nextval (rather than MAX + 1) but advance it beyond all history,
    # including gaps, so the new verdict is also the latest one.
    latest = int(connection.execute(
        "SELECT coalesce(max(seq), 0) FROM truth").fetchone()[0])
    seq = int(connection.execute("SELECT nextval('truth_seq')").fetchone()[0])
    while seq <= latest:
        seq = int(connection.execute("SELECT nextval('truth_seq')").fetchone()[0])
    connection.execute(
        "INSERT INTO truth VALUES (?, ?, ?, ?, ?, now(), ?, ?)",
        [seq, video_id, start_frame, end_frame, status, reviewer, note],
    )
    for index, member in enumerate(members, start=1):
        # Columns named explicitly: this table gained `slot_source` after the
        # first 196 verdicts were written, and a positional INSERT silently
        # writes the wrong column the next time one is added.
        connection.execute(
            "INSERT INTO truth_member "
            "(seq, video_id, start_frame, end_frame, sid, slot_index, level, "
            " star, slot_source) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [seq, video_id, start_frame, end_frame, member.sid,
             member.slot_index if member.slot_index is not None else index,
             member.level, member.star, member.slot_source],
        )

    # Freeze the segment-scoped claims as the reviewer saw them. Video-scoped
    # rows are excluded by the start_frame predicate, which the schema CHECK
    # guarantees is equivalent to scope <> 'video'.
    connection.execute(
        """INSERT INTO truth_scan
           SELECT ?, signal, status, member_count FROM scan_current
           WHERE video_id = ? AND start_frame = ? AND end_frame = ?""",
        [seq, video_id, start_frame, end_frame],
    )
    connection.execute(
        """INSERT INTO truth_claim
           SELECT ?, signal, sid, rank, confidence FROM claim_current
           WHERE video_id = ? AND start_frame = ? AND end_frame = ?""",
        [seq, video_id, start_frame, end_frame],
    )
    return seq


def current_truth(connection: Any, video_id: str) -> dict[tuple[int, int], TruthRecord]:
    """Latest verdict per segment of one video, keyed by frame bounds."""
    rows = connection.execute(
        "SELECT seq, start_frame, end_frame, status, note, reviewer "
        "FROM truth_current WHERE video_id = ?", [video_id]).fetchall()
    records: dict[tuple[int, int], TruthRecord] = {}
    for seq, start, end, status, note, reviewer in rows:
        members = connection.execute(
            "SELECT sid, slot_index, level, star, slot_source FROM truth_member "
            "WHERE seq = ? ORDER BY slot_index, sid", [seq]).fetchall()
        records[(int(start), int(end))] = TruthRecord(
            seq=int(seq),
            video_id=video_id,
            start_frame=int(start),
            end_frame=int(end),
            status=status,
            note=note or "",
            reviewer=reviewer or "",
            members=tuple(TruthMember(str(sid), slot, level, star, source)
                          for sid, slot, level, star, source in members),
        )
    return records


def prefill_members(claims: dict[str, list[str]]) -> tuple[list[str], str]:
    """Best current guess for a segment's roster, plus why it was chosen.

    Preference order is by how much independent corroboration a set has, not by
    how much any one signal is trusted: signals agreeing is strong evidence
    because an OCR misread and an ArcFace misrecognition have no mechanism that
    would make them fail identically.

    Returns an empty list when nothing claimed anything -- an empty form is an
    honest starting point, whereas seeding it from a single weak signal invites
    a reviewer to click through a wrong roster.
    """
    present = {name: set(sids) for name, sids in claims.items() if sids}
    if not present:
        return [], "no signal claimed this segment"

    # An exact match between two or more independent signals is the strongest
    # thing available, so it wins outright.
    for name, sids in sorted(present.items()):
        agreeing = sorted(key for key, other in present.items()
                          if key != name and other == sids)
        if agreeing:
            return sorted(sids), f"{name} and {', '.join(agreeing)} agree exactly"

    ranked = sorted(
        present.items(),
        key=lambda item: (_corroboration(item[1], present, item[0]), len(item[1])),
        reverse=True,
    )
    best, sids = ranked[0][0], ranked[0][1]
    return sorted(sids), f"{best} (no two signals agree exactly)"


def _corroboration(sids: set[str], present: dict[str, set[str]], own: str) -> int:
    """How many of this set's members another signal independently named."""
    return sum(
        len(sids & other)
        for name, other in present.items()
        if name != own
    )


__all__ = [
    "MAX_ROSTER_SIZE",
    "ROSTERLESS_STATUSES",
    "STATUSES",
    "TruthMember",
    "TruthRecord",
    "current_truth",
    "prefill_members",
    "resolve_status",
    "write_truth",
]
