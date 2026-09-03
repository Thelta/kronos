"""Targeted tests for review-decision re-attachment.

Nothing else in the suite covers this, and nothing can: the failure mode is a
*silent* wrong inheritance after L1 is re-derived, which produces no exception,
no empty result and no visibly odd row -- just labels attached to the wrong
team. It only becomes detectable once a model has already trained on them, so
the guarantees have to be asserted directly rather than observed downstream.
"""

from __future__ import annotations

from kronos_analyzer.roster_review.reattach import plan_reattachment


def _decisions(previous, current):
    return {plan.key: (plan.decision, plan.inherits_from)
            for plan in plan_reattachment(previous, current)}


def test_identical_segmentation_is_unchanged():
    keys = [("v", 0, 100), ("v", 200, 300)]
    assert _decisions(keys, keys) == {
        ("v", 0, 100): ("unchanged", ("v", 0, 100)),
        ("v", 200, 300): ("unchanged", ("v", 200, 300)),
    }


def test_small_boundary_shift_reattaches():
    previous = [("v", 0, 100)]
    current = [("v", 4, 103)]
    assert _decisions(previous, current) == {
        ("v", 4, 103): ("reattached", ("v", 0, 100)),
    }


def test_merged_segments_are_flagged_not_guessed():
    """Two prior segments overlapping one new one must never pick a winner."""
    previous = [("v", 0, 100), ("v", 101, 200)]
    current = [("v", 0, 200)]
    plan = plan_reattachment(previous, current)[0]
    assert plan.decision == "needs_rereview"
    assert plan.inherits_from is None


def test_split_segment_flags_both_successors():
    """One prior segment cannot hand its decisions to two successors."""
    previous = [("v", 0, 200)]
    current = [("v", 0, 99), ("v", 100, 200)]
    decisions = _decisions(previous, current)
    assert all(value[0] == "needs_rereview" for value in decisions.values())


def test_weak_overlap_is_not_inherited():
    previous = [("v", 0, 100)]
    current = [("v", 90, 400)]
    plan = plan_reattachment(previous, current)[0]
    assert plan.decision == "needs_rereview"


def test_segments_never_cross_videos():
    previous = [("a", 0, 100)]
    current = [("b", 0, 100)]
    plan = plan_reattachment(previous, current)[0]
    assert plan.decision == "new"
    assert plan.inherits_from is None


def test_first_ingest_is_new():
    plan = plan_reattachment([], [("v", 0, 100)])[0]
    assert plan.decision == "new"


def test_exact_match_is_not_stolen_by_a_better_overlap():
    """An unchanged segment keeps its own identity even when a neighbour
    overlaps it more than it overlaps itself is impossible -- but a *new*
    neighbour must not be able to claim the surviving key either."""
    previous = [("v", 0, 100)]
    current = [("v", 0, 100), ("v", 10, 95)]
    decisions = _decisions(previous, current)
    assert decisions[("v", 0, 100)] == ("unchanged", ("v", 0, 100))
    assert decisions[("v", 10, 95)][0] in {"new", "needs_rereview"}
    assert decisions[("v", 10, 95)][1] is None
