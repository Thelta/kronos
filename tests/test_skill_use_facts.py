"""Per-use facts: Rio copy, AUTO, screen dim and cost reduction."""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import json
import sys

import duckdb

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kronos_analyzer import skill_card_use_inference as inference
from kronos_analyzer.analysis_reader import load_dim_spans, load_video_analysis
from kronos_analyzer.burst_sampling import DimSpan
from kronos_analyzer.phase_normalization import aggregate_observations
from test_skill_card_use_inference import _artifact
from test_skill_replacement_cutoffs import observation

P = "Skill_Portrait_"
SPAN = ((0, 3000),)


def infer(cards, values, raised=(), copies=(), auto_spans=(), tag_spans=None, roster=None, **config):
    """One row per 200 ms; slot 0 shows ``cards[i]``. ``values`` is the gauge per row (None: unreadable)."""
    rows = [observation(i, 120000 - i * 200, card, raised=i in raised) for i, card in enumerate(cards)]
    for i in copies:
        rows[i].raid.skills[0].copy_probability = 1.0
    points = [inference.ResolvedCostPoint(row.frame_index, row.video_time_ms, row.video_time_ms,
                                          value, None, value, "gauge", "ok", True)
              for row, value in zip(rows, values) if value is not None]
    return inference._infer_team_detailed(
        rows, 1, 1, inference.SkillCardUseInferenceConfig(**config), points,
        auto_spans=auto_spans, tag_spans=tag_spans, roster=roster)


PLAYED = (["A"] * 6 + ["D"] * 6, [8] * 5 + [4] * 7, {3, 4})  # cards, gauge, raised rows: A paid 4 at 1000 ms


def key(use):
    return use.skill_card_id, use.video_time_ms


def test_plain_use_is_not_a_copy_and_a_copy_is_tagged():
    cards, values, raised = PLAYED
    assert [use.copy for use in infer(cards, values, raised).uses] == [False]
    assert [use.copy for use in infer(cards, values, raised, copies=range(0, 6)).uses] == [True]


def test_family_routed_rio_copy_keeps_the_copy_flag():
    base = P + "CH0187"
    cards = [base] * 4 + ["D"] * 4
    result = infer(cards, [None] * len(cards), raised={2}, copies=range(0, 4))
    (use,) = result.uses
    assert use.skill_card_id == base and use.copy
    assert result.diagnostics[0]["transitions"][0]["use"]["copy"] is True
    assert not infer(cards, [None] * len(cards), raised={2}).uses[0].copy


RIO, TOKI, ARIS = "20041", "10062", "10134"


def test_copies_need_rio_on_the_roster():
    cards, values, raised = PLAYED
    assert [use.copy for use in infer(cards, values, raised, copies=range(0, 6), roster={"10000"}).uses] == [False]
    with_rio = infer(cards, values, raised, copies=range(0, 6), roster={"10000", RIO})
    assert [use.copy for use in with_rio.uses] == [True]
    assert with_rio.diagnostics[0]["copies_allowed"] is True


def test_families_are_active_only_for_students_on_the_roster():
    cards = [P + "CH0334"] * 3 + [P + "CH0334_01", P + "CH0334"] * 6 + [P + "CH0334"] * 4 + ["D"] * 6
    values = [8] * 5 + [4] * 13 + [0] * 7
    on_team = infer(cards, values, raised={3, 4, 16, 17}, roster={ARIS, RIO})
    assert "in_place_cost" in [d["reason"] for d in on_team.diagnostics[0]["transitions"] if d["use"]]
    assert on_team.diagnostics[0]["active_stateful_families"] == ["aris_armed", "rio"]
    off_team = infer(cards, values, raised={3, 4, 16, 17}, roster={TOKI})
    assert off_team.diagnostics[0]["active_stateful_families"] == ["toki"]
    assert off_team.diagnostics[0]["stateful_families"] == {}
    assert "in_place_cost" not in [d["reason"] for d in off_team.diagnostics[0]["transitions"] if d["use"]]
    assert off_team.diagnostics[0]["copies_allowed"] is False


def test_video_rosters_reach_each_team(tmp_path):
    artifact = _artifact(str(tmp_path), USE_ROWS)
    loaded = load_video_analysis(artifact)
    summaries = aggregate_observations(loaded.observations)
    team = summaries[0].team_segments[0]
    bounds = (team.started_at_frame_index, team.ended_at_frame_index)
    gated = _detailed(artifact, rosters={bounds: [10000]})
    assert gated.diagnostics[0]["active_stateful_families"] == []
    assert gated.diagnostics[0]["copies_allowed"] is False
    assert _detailed(artifact).diagnostics[0]["copies_allowed"] is True


def test_in_place_uses_are_never_copies():
    cards = [P + "CH0334"] * 3 + [P + "CH0334_01", P + "CH0334"] * 6 + [P + "CH0334"] * 4 + ["D"] * 6
    values = [8] * 5 + [4] * 13 + [0] * 7
    result = infer(cards, values, raised={3, 4, 16, 17})
    assert [d["reason"] for d in result.diagnostics[0]["transitions"] if d["use"]][-1] == "in_place_cost"
    assert [use.copy for use in result.uses] == [False, False]


def test_auto_tag_follows_the_span_and_does_not_depend_on_the_flag():
    cards, values, raised = PLAYED
    outside = ((0, 500),)
    for flag in (False, True):
        inside = infer(cards, values, raised, auto_spans=SPAN, use_auto_state=flag)
        assert [(key(u), u.auto) for u in inside.uses] == [(("A", 1000), True)]
        assert [u.auto for u in infer(cards, values, raised, auto_spans=outside, use_auto_state=flag).uses] == [False]
    assert [u.auto for u in infer(cards, values, raised).uses] == [False]
    # Tagging spans are separate from decision spans: flag off, nothing steers decisions.
    tagged = infer(cards, values, raised, auto_spans=(), tag_spans=SPAN)
    assert [u.auto for u in tagged.uses] == [True] and tagged.diagnostics[0]["auto_spans"] == []


def test_tagging_never_changes_which_uses_are_found():
    # No raise: without AUTO rules the contested spend yields nothing, flag off or not.
    slots = (["A"] * 10 + ["D"] * 30)
    values = [5] * 9 + [1] * 31
    plain = infer(slots, values)
    tagged = infer(slots, values, auto_spans=((0, 60_000),))
    assert [key(u) for u in plain.uses] == [key(u) for u in tagged.uses]
    assert [replace(u, auto=False) for u in tagged.uses] == list(plain.uses)


def _artifact_with_luma(directory, rows, goldness=None):
    path = _artifact(directory, rows)
    with duckdb.connect(str(path)) as db:
        db.execute("CREATE TABLE frame_luma (frame_index BIGINT PRIMARY KEY, video_time_ms BIGINT, luma FLOAT, auto_goldness FLOAT)")
        for index, time in enumerate(range(0, 1700, 100)):
            db.execute("INSERT INTO frame_luma VALUES (?,?,100,?)", [index, time, goldness])
    return path


USE_ROWS = [
    (0, 2, ("A", "B", "C"), None, False), (200, 2, ("A", "B", "C"), None, False),
    (400, None, ("A", "B", "C"), None, False), (600, None, ("A", "B", "C"), 0, False),
    (800, -4, ("A", "B", "C"), 0, False), (1000, -4, ("A", "B", "C"), None, False),
    (1200, None, ("D", "B", "C"), None, False), (1400, None, ("D", "B", "C"), None, False),
    (1600, None, ("D", "B", "C"), None, False),
]


def _detailed(artifact, **options):
    loaded = load_video_analysis(artifact)
    return inference.infer_video_skill_card_uses_detailed(
        artifact, observations=loaded.observations, summaries=aggregate_observations(loaded.observations),
        cost_policy="legacy_badge", **options)


def test_artifact_goldness_tags_auto_with_the_flag_off(tmp_path):
    gold = _detailed(_artifact_with_luma(str(tmp_path), USE_ROWS, goldness=150.0))
    assert [(u.video_time_ms, u.auto) for u in gold.uses] == [(800, True)]
    assert gold.diagnostics[0]["transitions"][0]["use"]["auto"] is True
    assert gold.diagnostics[0]["auto_spans"] == []
    off = tmp_path / "off"
    off.mkdir()
    assert [u.auto for u in _detailed(_artifact_with_luma(str(off), USE_ROWS, goldness=0.0)).uses] == [False]


def test_artifact_without_luma_tags_nothing(tmp_path):
    (use,) = _detailed(_artifact(str(tmp_path), USE_ROWS)).uses
    assert (use.auto, use.dim_start_video_time_ms, use.dim_end_video_time_ms) == (False, None, None)


def test_dim_is_attached_to_use_and_diagnostics(tmp_path):
    result = _detailed(_artifact(str(tmp_path), USE_ROWS), dims=[DimSpan(300, 700, 100, 50), DimSpan(5000, 5200, 100, 50)])
    (use,) = result.uses
    assert (use.dim_start_video_time_ms, use.dim_end_video_time_ms) == (300, 700)
    assert result.diagnostics[0]["transitions"][0]["use"]["dim_end_video_time_ms"] == 700
    assert json.loads(json.dumps(result.to_dict()))["uses"][0]["dim_start_video_time_ms"] == 300


def uses_at(*times):
    return [SimpleNamespace(video_time_ms=time) for time in times]


def dim(end):
    return DimSpan(end - 300, end, 100, 50)


def test_dim_match_takes_the_nearest_end_within_tolerance():
    uses = uses_at(1100)
    assert inference.match_dims(uses, [dim(1000), dim(1090), dim(1500)], 500)[0].end_ms == 1090
    assert inference.match_dims(uses, [dim(1500)], 500)[0].end_ms == 1500  # +/- tolerance is inclusive
    assert inference.match_dims(uses, [dim(1601), dim(400)], 500) == {}


def test_dim_match_is_one_to_one_and_the_closer_use_wins():
    matched = inference.match_dims(uses_at(1000, 1100, 5000), [dim(980)], 500)
    assert {index: d.end_ms for index, d in matched.items()} == {0: 980}
    # The second use falls back to the next dim rather than sharing the first.
    matched = inference.match_dims(uses_at(1000, 1100), [dim(990), dim(1300)], 500)
    assert {index: d.end_ms for index, d in matched.items()} == {0: 990, 1: 1300}


def test_dim_match_ties_go_to_the_earlier_use_then_the_earlier_dim():
    assert list(inference.match_dims(uses_at(1000, 1000), [dim(1000)], 500)) == [0]
    assert inference.match_dims(uses_at(1000), [dim(900), dim(1100)], 500)[0].end_ms == 900


def test_use_with_no_dim_keeps_null_dim_fields(tmp_path):
    result = _detailed(_artifact(str(tmp_path), USE_ROWS), dims=[DimSpan(3000, 3300, 100, 50)])
    assert result.uses[0].dim_end_video_time_ms is None


def test_cost_reduction_is_the_spend_for_paid_uses():
    cards, values, raised = PLAYED
    (use,) = infer(cards, values, raised).uses
    assert (use.inferred_use_cost, use.cost_reduction) == (4, 4)


def test_cost_reduction_is_zero_only_when_the_cost_was_watched_flat():
    cards = ["A"] * 6 + ["D"] * 6
    flat = infer(cards, [5] * 12, raised={3, 4}).uses
    assert [(u.inferred_use_cost, u.cost_reduction) for u in flat] == [(None, 0.0)]
    blind = infer(cards, [None] * 12, raised={3, 4}).uses
    assert [(u.inferred_use_cost, u.cost_reduction) for u in blind] == [(None, None)]


def test_free_in_place_notes_are_zero_only_with_a_readable_flat_cost():
    base, n1, n2, final = (P + "CH0230" + suffix for suffix in ("", "_01", "_02", "_03"))
    cards = [base] * 5 + [n1] * 5 + [n2] * 5 + [final] * 5 + ["D"] * 5
    raised = {2, 3, 7, 8, 12, 13, 17, 18}
    flat = infer(cards, [8] * 25, raised=raised).uses
    assert [u.skill_card_id for u in flat] == [P + "CH0230" + s for s in ("", "_01", "_02", "_03")]
    assert [u.cost_reduction for u in flat] == [0.0] * 4
    blind = infer(cards, [None] * 25, raised=raised).uses
    assert [u.cost_reduction for u in blind] == [None] * 4


def test_paid_in_place_use_reports_its_spend():
    cards = [P + "CH0334"] * 3 + [P + "CH0334_01", P + "CH0334"] * 6 + [P + "CH0334"] * 4 + ["D"] * 6
    values = [8] * 5 + [4] * 13 + [0] * 7
    uses = infer(cards, values, raised={3, 4, 16, 17}).uses
    assert [u.cost_reduction for u in uses] == [u.inferred_use_cost for u in uses] == [4, 4]


def _dim_artifact(path, policy, dark_from=2000, dark_to=3000):
    with duckdb.connect(str(path)) as db:
        db.execute("CREATE TABLE analysis_run (raid_timer_max_ms BIGINT, frame_sampling_policy_json VARCHAR)")
        db.execute("INSERT INTO analysis_run VALUES (180000, ?)", [json.dumps(policy)])
        db.execute("CREATE TABLE frame_luma (frame_index BIGINT, video_time_ms BIGINT, luma FLOAT, auto_goldness FLOAT)")
        db.execute("CREATE TABLE frame_events (frame_index BIGINT, video_time_ms BIGINT, scene VARCHAR, sampling_reason VARCHAR)")
        for index, time in enumerate(range(0, 6000, 16)):
            db.execute("INSERT INTO frame_luma VALUES (?,?,?,NULL)", [index, time, 60 if dark_from <= time < dark_to else 100])
        for index, time in enumerate(range(0, 6000, 200)):
            db.execute("INSERT INTO frame_events VALUES (?,?,'raid','base')", [index * 12, time])


def test_load_dim_spans_rebuilds_dims_with_the_recorded_config(tmp_path):
    path = tmp_path / "a.duckdb"
    _dim_artifact(path, {"base_fps": 5, "burst": {"dim_threshold": 9.0, "pause_scenes": ["raid_pause"]}})
    (span,) = load_dim_spans(path, observations=[])
    assert 1990 <= span.start_ms <= 2050 and 2990 <= span.end_ms <= 3050
    # The run's own threshold applies: a 40-unit dim is not a dim at threshold 80.
    other = tmp_path / "b.duckdb"
    _dim_artifact(other, {"base_fps": 5, "burst": {"dim_threshold": 80.0}})
    assert load_dim_spans(other, observations=[]) == ()
    # No burst recorded: the default config.
    third = tmp_path / "c.duckdb"
    _dim_artifact(third, {"base_fps": 5, "burst": None})
    assert len(load_dim_spans(third, observations=[])) == 1


def test_load_dim_spans_tolerates_artifacts_without_luma(tmp_path):
    path = tmp_path / "old.duckdb"
    with duckdb.connect(str(path)) as db:
        db.execute("CREATE TABLE analysis_run (schema_version INTEGER)")
    assert load_dim_spans(path) == ()
