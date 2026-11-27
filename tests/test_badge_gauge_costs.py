"""Cost trust rules for spend detection (v7): gauge readings plus badge-only frames."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kronos_analyzer.cost_correction import ResolvedCostPoint  # noqa: E402
from kronos_analyzer.skill_card_use_inference import (  # noqa: E402
    SkillCardUseInferenceConfig, _reconcile_costs,
)

STEP_MS = 100


def gauge(i, value, reason="gauge_accepted", safe=True, t=None):
    return ResolvedCostPoint(i, t if t is not None else i * STEP_MS, None, value, float(int(value)),
                             value, "gauge", reason, safe)


def badge(i, number, reason="reliable_badge_fallback", safe=False, t=None):
    return ResolvedCostPoint(i, t if t is not None else i * STEP_MS, None, None, float(number),
                             float(number), "badge_fallback", reason, safe)


def reconcile(points, **config):
    return _reconcile_costs([], SkillCardUseInferenceConfig(**config), resolved_costs=points)


def values(points):
    return [round(p.value, 3) for p in points]


def test_drop_right_after_badge_only_frame_is_found():
    points = reconcile([
        gauge(0, 3.2), badge(1, 3, "reliable_badge_fallback;source_barrier"),
        gauge(2, 3.24, "gauge_accepted;source_barrier", safe=False), gauge(3, 0.25),
    ])
    assert values(points) == [3.2, 3.2, 3.24, 0.25]
    assert len({p.continuity_run for p in points}) == 1
    assert points[-2].value - points[-1].value >= .75


def test_badge_rollover_is_not_a_drop():
    points = reconcile([gauge(0, 3.9), badge(1, 4), gauge(2, 4.05)])
    assert values(points) == [3.9, 4.0, 4.05]
    assert all(a.value <= b.value for a, b in zip(points, points[1:]))


def test_badge_lower_than_previous_whole_number_keeps_fraction():
    points = reconcile([gauge(0, 4.25), badge(1, 1)])
    assert values(points) == [4.25, 1.25]


def test_badge_jump_of_two_or_more_is_ignored():
    points = reconcile([gauge(0, 3.5), badge(1, 5), gauge(2, 3.6)])
    assert values(points) == [3.5, 3.6]
    assert points[0].continuity_run != points[1].continuity_run


def test_badge_without_previous_gauge_is_ignored():
    assert values(reconcile([badge(0, 3), gauge(1, 3.1)])) == [3.1]


def test_synthesized_badge_points_do_not_move_the_gauge_reference():
    # 4.25 -> badge 1 (1.25) -> badge 1 again: both use the 4.25 fraction.
    points = reconcile([gauge(0, 4.25), badge(1, 1), badge(2, 1)])
    assert values(points) == [4.25, 1.25, 1.25]


def test_other_unsafe_gauge_readings_stay_skipped():
    points = reconcile([
        gauge(0, 3.0), gauge(1, 0.5, "gauge_accepted;unexplained_jump", safe=False), gauge(2, 3.1),
    ])
    assert values(points) == [3.0, 3.1]
    assert points[0].continuity_run != points[1].continuity_run


def test_gap_longer_than_limit_splits_continuity():
    limit = SkillCardUseInferenceConfig().cost_max_gap_ms
    split = reconcile([gauge(0, 4.0, t=0), gauge(1, 0.5, t=limit + 1)])
    assert split[0].continuity_run != split[1].continuity_run
    joined = reconcile([gauge(0, 4.0, t=0), gauge(1, 0.5, t=limit)])
    assert joined[0].continuity_run == joined[1].continuity_run


def test_gap_limit_is_configurable_and_validated():
    points = reconcile([gauge(0, 4.0, t=0), gauge(1, 0.5, t=500)], cost_max_gap_ms=400)
    assert points[0].continuity_run != points[1].continuity_run
    with pytest.raises(ValueError):
        SkillCardUseInferenceConfig(cost_max_gap_ms=0)
