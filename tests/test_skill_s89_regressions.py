"""Small inspected S89 excerpts: no DuckDB, model, or source video required."""
from pathlib import Path
import json

import pytest

from kronos_analyzer.cost_correction import ResolvedCostPoint
from kronos_analyzer.raid import RaidResult, RaidSkillResult
from kronos_analyzer.session_aggregator import SceneObservation
from kronos_analyzer.skill_card_use_inference import SkillCardUseInferenceConfig, _infer_team_detailed

CASES = json.loads((Path(__file__).parent / "fixtures/skill_inference_s89.json").read_text(encoding="utf-8"))["cases"]
CASES += json.loads((Path(__file__).parent / "fixtures/skill_inference_6w_team1.json").read_text(encoding="utf-8"))["cases"]
CASES += json.loads((Path(__file__).parent / "fixtures/skill_inference_team2_selections.json").read_text(encoding="utf-8"))["cases"]


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.get("case_id", case["video_id"]))
def test_inspected_s89_use_sequences(case):
    rows, points = [], []
    for raw in case["observations"]:
        skills = [RaidSkillResult(
            detection_index=skill["detection_index"], box_xyxy=tuple(skill["box_xyxy"]),
            yolo_confidence=1, class_id=0, class_name="card", empty_probability=float(skill["empty_flag"]),
            empty_flag=skill["empty_flag"], skill_card_id=skill["skill_card_id"],
            native_state="empty" if skill["empty_flag"] else "normal",
            state_probabilities=(0., 0., 0., 0., 1.) if skill["empty_flag"] else (1., 0., 0., 0., 0.),
            copy_probability=0., copy_flag=False,
            character_id=skill["character_id"], similarity=1, similarity_margin=1, x_slot=skill["x_slot"],
        ) for skill in raw["skills"]]
        rows.append(SceneObservation(
            frame_index=raw["frame_index"], video_time_ms=raw["video_time_ms"], scene="raid",
            raid=RaidResult(None, None, raw["timer"], cost=raw.get("cost"), skills=skills,
                            brightness_darkened_triggered=raw["brightness_darkened_triggered"]),
            timer_validation_status=raw["timer_validation_status"], timer_resolution_method=raw["timer_resolution_method"],
            scene_diagnostics=raw.get("scene_diagnostics"),
        ))
        if raw["resolved_cost"] is not None:
            points.append(ResolvedCostPoint(**raw["resolved_cost"]))
    result = _infer_team_detailed(rows, 1, 1,
                                 SkillCardUseInferenceConfig(skill_recognition_fps=case["analysis_fps"]), points)
    for expected in case["expected_uses"]:
        matching = [use for use in result.uses if use.skill_card_id == expected["skill_card_id"]
                    and use.video_time_ms == expected["video_time_ms"]]
        assert len(matching) == 1
        assert matching[0].cost_evidence == expected["cost_evidence"]
        if expected["video_time_ms"] in (69600, 141400, 304000):
            # Since v7 the spend is measured on the gauge (fractional) where it is
            # readable, instead of on whole badge numbers, so compare whole parts.
            assert int(matching[0].cost_before) == (4 if expected["video_time_ms"] == 304000 else 3)
            assert matching[0].cost_after < 1
    if case.get("case_id") == "6wAdicaJYZs-285000":
        assert not any(use.skill_card_id == "Skill_Portrait_CH0337" for use in result.uses)
    if case["video_id"] == "rbqzD0dlsLU":
        use = next(use for use in result.uses if use.skill_card_id == "Skill_Portrait_Eimi")
        assert use.cost_before == pytest.approx(3.956808516706713)
        assert use.cost_after == pytest.approx(0.07722614174453823)
        assert use.video_time_ms == 6600
        assert use.evidence_start_video_time_ms <= use.video_time_ms
