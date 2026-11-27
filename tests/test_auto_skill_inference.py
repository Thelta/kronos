from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kronos_analyzer import skill_card_use_inference as inference
from kronos_analyzer.analysis_reader import load_auto_goldness
from kronos_analyzer.raid import RaidResult, RaidSkillResult
from kronos_analyzer.session_aggregator import SceneObservation

ARIS = "Skill_Portrait_CH0334"
WHOLE_BATTLE = ((0, 60_000),)


def row(index, cards):
    """One sample every 200 ms; ``cards`` are slots 0-2, none raised."""
    skills = [RaidSkillResult(
        slot, (slot * 100, 100, slot * 100 + 80, 200), .9, 0, "card", 0, False, card, card, .9, .2,
        x_slot=slot, native_state="normal", state_probabilities=(1., 0., 0., 0., 0.),
        copy_probability=0., copy_flag=False,
    ) for slot, card in enumerate(cards)]
    timer_ms = 120000 - index * 200
    timer = f"{timer_ms // 60000:02}:{timer_ms // 1000 % 60:02}.{timer_ms % 1000:03}"
    return SceneObservation(index * 12, index * 200, "raid", raid=RaidResult(None, None, timer, skills=skills))


def infer(slots, values, *, auto, spans=WHOLE_BATTLE):
    """``slots`` holds one card list per slot; ``values`` the gauge per row (None: unreadable)."""
    rows = [row(i, cards) for i, cards in enumerate(zip(*slots))]
    points = [inference.ResolvedCostPoint(r.frame_index, r.video_time_ms, r.video_time_ms,
                                          value, None, value, "gauge", "ok", True)
              for r, value in zip(rows, values) if value is not None]
    config = inference.SkillCardUseInferenceConfig(use_auto_state=auto)
    return inference._infer_team_detailed(rows, 1, 1, config, points, auto_spans=spans)


def uses(result):
    return [(use.x_slot, use.skill_card_id, use.video_time_ms) for use in result.uses]


def test_goldness_spans_bridge_short_dips_and_drop_short_flashes():
    samples = ([(t, 150.0) for t in range(0, 1000, 100)]
               + [(1000, 0.0), (1100, None)]                     # 300 ms dip: bridged
               + [(t, 150.0) for t in range(1200, 2000, 100)]
               + [(t, 0.0) for t in range(2000, 5000, 100)]
               + [(5000, 150.0), (5100, 150.0)]                  # 100 ms flash: dropped
               + [(t, 0.0) for t in range(5200, 6000, 100)])
    assert inference.auto_spans_from_goldness(samples, 40.0, 500) == ((0, 1900),)


def test_auto_gives_a_contested_spend_to_the_card_replaced_right_after_it():
    # One 4-cost spend at 1800 ms; slot 0 is replaced 200 ms later, slot 1 1.4 s
    # later (outside the AUTO window, but too soon to count as having stayed).
    slots = (["A"] * 10 + ["D"] * 30, ["B"] * 16 + ["E"] * 24, ["C"] * 40)
    values = [5] * 9 + [1] * 31
    assert uses(infer(slots, values, auto=False)) == []
    result = infer(slots, values, auto=True)
    assert uses(result) == [(0, "A", 1800)]
    deduction = result.diagnostics[0]["deductions"][0]
    assert deduction["auto"] and deduction["reason"] == "unique_auto_replacement_match"


def test_auto_change_counts_only_while_the_cost_is_unreadable():
    slots = (["A"] * 10 + ["D"] * 10, ["B"] * 20, ["C"] * 20)
    blind = [None] * 20
    assert uses(infer(slots, blind, auto=False)) == []
    result = infer(slots, blind, auto=True)
    assert uses(result) == [(0, "A", 1800)]
    assert result.diagnostics[0]["transitions"][0]["reason"] == "auto_change"
    # Readable cost that never drops: the card left unused (death or misread).
    assert uses(infer(slots, [5] * 20, auto=True)) == []
    # The change happens after AUTO was switched off.
    assert uses(infer(slots, blind, auto=True, spans=((0, 1000),))) == []


def test_auto_in_place_spend_without_raise_goes_to_the_card_that_stayed():
    slots = ([ARIS] * 20, ["B"] * 20, ["C"] * 20)
    values = [8] * 5 + [4] * 15
    assert uses(infer(slots, values, auto=False)) == []
    result = infer(slots, values, auto=True)
    assert uses(result) == [(0, ARIS, 1000)]
    assert result.diagnostics[0]["transitions"][-1]["reason"] == "in_place_cost"


def test_flag_off_ignores_supplied_spans():
    slots = (["A"] * 10 + ["D"] * 10, ["B"] * 20, ["C"] * 20)
    result = infer(slots, [None] * 20, auto=False)
    assert result.diagnostics[0]["auto_spans"] == []
    assert inference.SkillCardUseInferenceConfig().to_dict()["use_auto_state"] is False


def test_load_auto_goldness_reads_frame_luma_and_tolerates_old_artifacts(tmp_path):
    import duckdb

    path = tmp_path / "a.duckdb"
    with duckdb.connect(str(path)) as db:
        db.execute("CREATE TABLE analysis_run (schema_version INTEGER)")
    assert load_auto_goldness(path) == ()
    with duckdb.connect(str(path)) as db:
        db.execute("CREATE TABLE frame_luma (frame_index BIGINT, video_time_ms BIGINT, luma FLOAT, auto_goldness FLOAT)")
        db.execute("INSERT INTO frame_luma VALUES (1, 16, 90, NULL), (0, 0, 90, 150.5)")
    assert load_auto_goldness(path) == ((0, 150.5), (16, None))
