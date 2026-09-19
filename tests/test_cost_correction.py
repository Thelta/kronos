from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kronos_analyzer.cost_correction import (  # noqa: E402
    CostObservation,
    RosterCostContext,
    load_cost_correction_rules,
    observations_from_scene_raids,
    resolve_team_costs,
)


def point(time_ms: int, gauge: float | None, badge: float | None = None,
          *, reliable: bool = False) -> CostObservation:
    return CostObservation(time_ms // 10, time_ms, time_ms,
                           gauge, badge, reliable)


def test_rules_contain_only_catalog_verified_mechanics() -> None:
    rules = load_cost_correction_rules()
    assert rules.policy_version == "cost-gauge-v1"
    assert rules.opening_grant_sids == frozenset({"10011", "10144"})
    assert rules.negative_cost_sids == frozenset({"20048"})
    assert rules.conditional_recovery_sids == frozenset({"10116"})
    assert rules.stack_recovery_sids == frozenset({"10031"})


def test_repairs_single_flash_and_preserves_raw_precision() -> None:
    resolved = resolve_team_costs(
        [point(0, 0.58), point(200, -2.19), point(400, 0.62)],
        roster=RosterCostContext(("10000",), complete=True, skill_levels_by_sid={"10000": 10}),
    )
    assert resolved[1].source == "temporal_repair"
    assert resolved[1].value == 0.6
    assert resolved[1].raw_gauge_value == -2.19
    assert resolved[1].safe_for_inference


def test_repairs_short_multi_frame_popup_flash() -> None:
    resolved = resolve_team_costs(
        [point(0, 3.0), point(200, -1.8), point(400, -2.1), point(600, 3.2)],
        roster=RosterCostContext(("10000",), complete=True, skill_levels_by_sid={"10000": 10}),
    )
    assert [item.source for item in resolved] == [
        "gauge", "temporal_repair", "temporal_repair", "gauge",
    ]


def test_preserves_sustained_negative_cost_overload() -> None:
    resolved = resolve_team_costs(
        [point(0, 1.0), point(200, -0.5), point(900, -1.0), point(1800, -1.4), point(2200, 0.2)],
        roster=RosterCostContext(("20048",), complete=True, skill_levels_by_sid={"20048": 10}),
    )
    assert [item.value for item in resolved[1:4]] == [-0.5, -1.0, -1.4]
    assert all(item.source == "gauge" for item in resolved[1:4])


def test_complete_roster_rejects_negative_without_cost_overload() -> None:
    resolved = resolve_team_costs(
        [point(0, 1.0), point(200, -2.0)],
        roster=RosterCostContext(("10000",), complete=True, skill_levels_by_sid={"10000": 10}),
    )
    assert resolved[1].value is None
    assert resolved[1].source == "unresolved"


def test_badge_fallback_requires_explicit_reliability_and_is_not_inference_safe() -> None:
    unresolved, accepted, supported = resolve_team_costs([
        point(0, None, 4, reliable=False), point(200, None, 5, reliable=True),
        point(400, None, 5, reliable=True),
    ])
    assert unresolved.value is None
    assert accepted.value == 5.0
    assert accepted.source == "badge_fallback"
    assert not accepted.safe_for_inference
    assert supported.source == "badge_fallback"
    assert supported.safe_for_inference


def test_gauge_repair_precedes_supported_badge_fallback() -> None:
    context = RosterCostContext(("10000",), complete=True, skill_levels_by_sid={"10000": 10})
    resolved = resolve_team_costs([
        point(0, 3.0, 3, reliable=True),
        point(200, -2.0, 3, reliable=True),
        point(400, 3.2, 3, reliable=True),
    ], roster=context)
    assert resolved[1].source == "temporal_repair"
    assert resolved[1].value == 3.1


def test_gap_and_unexplained_refill_are_not_inference_safe() -> None:
    context = RosterCostContext(("10000",), complete=True, skill_levels_by_sid={"10000": 10})
    gap = resolve_team_costs([point(0, 1.0), point(2_000, 1.8)], roster=context)
    assert not gap[1].safe_for_inference
    jump = resolve_team_costs([point(0, 1.0), point(200, 5.0)], roster=context)
    assert jump[1].value == 5.0
    assert not jump[1].safe_for_inference


def test_opening_grants_and_conditional_recoveries_have_finite_budgets() -> None:
    shun = RosterCostContext(("10011",), complete=True, skill_levels_by_sid=None)
    opening = resolve_team_costs([point(0, 0), point(200, 4.0)], roster=shun)
    assert opening[1].safe_for_inference
    too_large = resolve_team_costs([point(0, 0), point(200, 5.0)], roster=shun)
    assert not too_large[1].safe_for_inference

    saori = RosterCostContext(("10116",), complete=True, skill_levels_by_sid=None)
    rows = [point(0, 0), point(200, 2)]
    for base in (1_300, 2_600, 3_900):
        rows.extend((point(base, 0), point(base + 200, 2)))
    resolved = resolve_team_costs(rows, roster=saori)
    rises = [item for item in resolved if item.raw_gauge_value == 2]
    assert [item.safe_for_inference for item in rises] == [True, True, True, False]


def test_unknown_roster_does_not_assert_mechanic_absence() -> None:
    resolved = resolve_team_costs([point(0, 1), point(200, -0.5), point(400, 1.2)])
    assert resolved[1].value is None
    assert resolved[1].reason == "ambiguous_short_negative_gauge_run"


def test_repairs_in_range_spike_and_impossible_short_dip() -> None:
    context = RosterCostContext(("10000",), complete=True, skill_levels_by_sid={"10000": 10})
    spike = resolve_team_costs([point(0, 1), point(200, 5), point(400, 1.2)], roster=context)
    assert spike[1].source == "temporal_repair"
    assert spike[1].reason == "isolated_gauge_spike"
    dip = resolve_team_costs([point(0, 5), point(200, 1), point(400, 5.2)], roster=context)
    assert dip[1].source == "temporal_repair"
    assert dip[1].reason == "impossible_short_gauge_dip"


def test_recovery_roster_leaves_short_excursion_ambiguous() -> None:
    context = RosterCostContext(("10116",), complete=True, skill_levels_by_sid={"10116": 10})
    resolved = resolve_team_costs([point(0, 5), point(200, 1), point(400, 5.2)], roster=context)
    assert resolved[1].value is None
    assert resolved[1].reason == "ambiguous_short_gauge_excursion"


def test_scene_adapter_uses_existing_classifier_diagnostics_and_gauge_gate() -> None:
    diagnostics = {
        "cost_gauge": {"accepted": False, "issue": "cached_geometry_unverified"},
        "fields": [{
            "name": "cost", "selected_source": "classifier", "issue": None,
            "anchor": {"usable": True},
            "classifier": {"accepted": True, "issue": None, "magnitude_confidence": 0.97},
        }],
    }
    scene = SimpleNamespace(
        frame_index=1, video_time_ms=200,
        raid=SimpleNamespace(timer="02:59.800", cost_gauge_raw=3.2, cost=3),
        scene_diagnostics=diagnostics,
    )
    adapted = observations_from_scene_raids([scene])[0]
    assert not adapted.gauge_reliable
    assert adapted.badge_reliable


def test_scene_adapter_keeps_each_frames_observed_capacity() -> None:
    scenes = []
    for frame, capacity in enumerate((10, 20), 1):
        scenes.append(SimpleNamespace(
            frame_index=frame, video_time_ms=frame * 200,
            raid=SimpleNamespace(timer=f"02:59.{800 - frame * 100:03d}", cost_gauge_raw=1.0, cost=1),
            scene_diagnostics={
                "cost_gauge": {"accepted": True, "issue": None, "capacity": capacity},
                "fields": [],
            },
        ))
    adapted = observations_from_scene_raids(scenes)
    assert [item.gauge_capacity for item in adapted] == [10.0, 20.0]


def test_observed_gauge_capacity_overrides_normal_default() -> None:
    item = CostObservation(1, 0, 0, 14.5, None, gauge_capacity=20)
    resolved = resolve_team_costs([item])[0]
    assert resolved.value == 14.5
    assert resolved.source == "gauge"


def test_regen_uses_battle_time_and_stationary_timer_blocks_repair() -> None:
    context = RosterCostContext(("10000",), complete=True, skill_levels_by_sid={"10000": 10})
    fast_video = [
        CostObservation(0, 0, 0, 1, None),
        CostObservation(1, 200, 1_000, 2, None),
    ]
    assert resolve_team_costs(fast_video, roster=context)[1].safe_for_inference

    stationary = [
        CostObservation(0, 0, 0, 1, None),
        CostObservation(1, 200, 0, 5, None),
        CostObservation(2, 400, 0, 1.2, None),
    ]
    resolved = resolve_team_costs(stationary, roster=context)
    assert resolved[1].source == "gauge"
    assert not resolved[1].safe_for_inference

    stationary_drop = resolve_team_costs([
        CostObservation(0, 0, 0, 5, None),
        CostObservation(1, 200, 0, 1, None),
    ], roster=context)
    assert not stationary_drop[1].safe_for_inference
    assert "battle_time_stationary" in stationary_drop[1].reason
