"""Carry review decisions across a re-derivation of L1.

Segmentation is known to be wrong and will change. Corrections must therefore
never key on ``attempt_index``/``team_index``: those are outputs of the buggy
logic, so a segmentation change silently re-points every correction at a
different team and destroys the labelling work with no error anywhere.

The stable key is ``(video_id, start_frame, end_frame)``. When L1 is re-derived
the frame bounds move too, so a new segment inherits an old segment's identity
only when one prior interval overlaps it *clearly* more than any other:

* best overlap (intersection over union) must reach :data:`MIN_OVERLAP`;
* it must beat the runner-up by :data:`DOMINANCE`;
* the winner must not already have been claimed by another new segment.

Anything else -- no overlap, a weak best match, two prior segments splitting a
merged one, one prior segment splitting into two -- is returned as
``needs_rereview``. The failure mode being designed against is a *silent* wrong
inheritance, so ambiguity is always surfaced and never resolved by guessing.

This module is deliberately pure: the same decision function drives phase 0
segment provenance and, later, phase 2 truth carry-over.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Literal

SegmentKey = tuple[str, int, int]

MIN_OVERLAP = 0.5
DOMINANCE = 1.5

Decision = Literal["new", "unchanged", "reattached", "needs_rereview"]


@dataclass(frozen=True, slots=True)
class Reattachment:
    key: SegmentKey
    decision: Decision
    inherits_from: SegmentKey | None
    overlap: float
    runner_up: float
    note: str


def _overlap(a: SegmentKey, b: SegmentKey) -> float:
    """Intersection over union of two frame intervals; 0 when disjoint."""
    lower = max(a[1], b[1])
    upper = min(a[2], b[2])
    if upper < lower:
        return 0.0
    intersection = upper - lower + 1
    union = (max(a[2], b[2]) - min(a[1], b[1])) + 1
    return intersection / union if union > 0 else 0.0


def plan_reattachment(
    previous: Iterable[SegmentKey],
    current: Iterable[SegmentKey],
) -> tuple[Reattachment, ...]:
    """Decide, per current segment, which prior segment's decisions it inherits."""
    previous_keys = sorted(previous)
    current_keys = sorted(current)
    survivors = set(previous_keys)

    # Exact matches are settled first so a re-ingest that changed nothing never
    # goes near the fuzzy path, and so a surviving exact key cannot be stolen by
    # a neighbouring segment that merely overlaps it well.
    plans: dict[SegmentKey, Reattachment] = {}
    unmatched: list[SegmentKey] = []
    for key in current_keys:
        if key in survivors:
            survivors.discard(key)
            plans[key] = Reattachment(key, "unchanged", key, 1.0, 0.0, "")
        else:
            unmatched.append(key)

    if not previous_keys:
        for key in unmatched:
            plans[key] = Reattachment(key, "new", None, 0.0, 0.0, "no prior ingest")
        return tuple(plans[key] for key in current_keys)

    # Score every remaining pair up front. Dominance is then checked in *both*
    # directions, because the two ways segmentation drifts are symmetric and
    # only one of them is visible from the new segment's side:
    #   merge -- one new segment straddles two prior ones (caught by the new
    #            segment's own runner-up);
    #   split -- two new segments carve up one prior segment, and each of them
    #            sees a single, comfortable-looking best match. Only the prior
    #            segment's view shows the contest.
    # Checking one direction lets a split hand the whole prior segment's
    # decisions to whichever half happened to score a hair higher.
    scored: dict[SegmentKey, list[tuple[float, SegmentKey]]] = {}
    claimants: dict[SegmentKey, list[tuple[float, SegmentKey]]] = {}
    for key in unmatched:
        candidates: list[tuple[float, SegmentKey]] = []
        for other in survivors:
            if other[0] != key[0]:
                continue
            overlap = _overlap(key, other)
            if overlap > 0:
                candidates.append((overlap, other))
                claimants.setdefault(other, []).append((overlap, key))
        scored[key] = sorted(candidates, key=lambda item: (-item[0], item[1]))
    for entries in claimants.values():
        entries.sort(key=lambda item: (-item[0], item[1]))

    for key in unmatched:
        candidates = scored[key]
        if not candidates:
            plans[key] = Reattachment(key, "new", None, 0.0, 0.0,
                                      "no overlapping prior segment")
            continue
        overlap, source = candidates[0]
        runner_up = candidates[1][0] if len(candidates) > 1 else 0.0
        if overlap < MIN_OVERLAP:
            plans[key] = Reattachment(
                key, "needs_rereview", None, overlap, runner_up,
                f"best overlap {overlap:.2f} below {MIN_OVERLAP:.2f}")
            continue
        if not _dominates(overlap, runner_up):
            plans[key] = Reattachment(
                key, "needs_rereview", None, overlap, runner_up,
                f"two prior segments overlap comparably "
                f"({overlap:.2f} vs {runner_up:.2f})")
            continue
        rivals = claimants[source]
        rival_overlap = rivals[1][0] if len(rivals) > 1 else 0.0
        if rivals[0][1] != key or not _dominates(rivals[0][0], rival_overlap):
            plans[key] = Reattachment(
                key, "needs_rereview", None, overlap, rival_overlap,
                f"prior segment {source[1]}-{source[2]} is claimed comparably by "
                f"more than one current segment")
            continue
        plans[key] = Reattachment(key, "reattached", source, overlap, runner_up, "")
    return tuple(plans[key] for key in current_keys)


def _dominates(best: float, runner_up: float) -> bool:
    return runner_up <= 0.0 or best >= runner_up * DOMINANCE


__all__ = [
    "DOMINANCE",
    "MIN_OVERLAP",
    "Reattachment",
    "SegmentKey",
    "plan_reattachment",
]
