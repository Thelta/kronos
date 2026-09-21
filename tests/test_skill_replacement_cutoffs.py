from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kronos_analyzer.raid import RaidResult, RaidSkillResult
from kronos_analyzer.session_aggregator import SceneObservation
from kronos_analyzer.skill_card_use_inference import (
    SkillCardUseInferenceConfig, _infer_team_detailed,
)
from kronos_analyzer.cost_correction import ResolvedCostPoint



def observation(index, timer_ms, card="A", raised=False, cost=None):
    timer = "" if timer_ms is None else f"{timer_ms // 60000:02}:{timer_ms // 1000 % 60:02}.{timer_ms % 1000:03}"
    skills = []
    for slot, identity in enumerate((card, "B", "C")):
        top = 70 if raised and slot == 0 else 100
        skills.append(RaidSkillResult(
            slot, (slot * 100, top, slot * 100 + 80, top + 100),
            .9, 0, "card", 0, False, identity, identity, .9, .2,
            x_slot=slot,
        ))
    return SceneObservation(index * 12, index * 200, "raid", raid=RaidResult(
        None, None, timer, cost=cost, skills=skills,
    ))


class PositionProximityTests(unittest.TestCase):
    def result(self, rows, **config):
        return _infer_team_detailed(rows, 1, 1, SkillCardUseInferenceConfig(**config))

    def rows(self, elapsed, card="A"):
        rows = [observation(0, 120200, card), observation(1, 120000, card, raised=True)]
        rows.extend(observation(i, 120000 - elapsed, "D") for i in range(2, 5))
        return rows

    def test_position_only_boundary_is_generic_including_rio(self):
        for card in ("A", "Skill_Portrait_rio", "Skill_Portrait_CH0158"):
            for elapsed, accepted in ((1000, True), (1001, False)):
                with self.subTest(card=card, elapsed=elapsed):
                    result = self.result(self.rows(elapsed, card))
                    self.assertEqual(bool(result.uses), accepted)
                    self.assertEqual(len(result.diagnostics[0]["transitions"]), 1)
                    if not accepted:
                        self.assertEqual(result.diagnostics[0]["transitions"][0]["reason"], "position_too_distant")

    def test_missing_held_and_increasing_timers_use_sample_count(self):
        for mode in ("missing", "held", "increasing"):
            for count, accepted in ((5, True), (6, False)):
                rows = [observation(i, None if mode == "missing" else 120000 + i * 200,
                                    "A" if i <= count else "D", raised=i == 1)
                        for i in range(count + 4)]
                if mode == "held":
                    rows = [replace(row, timer_resolution_method="held_previous") for row in rows]
                self.assertEqual(bool(self.result(rows).uses), accepted, (mode, count))

    def test_frozen_valid_game_time_is_allowed(self):
        rows = [observation(i, 120000, "A" if i < 12 else "D", raised=i == 1) for i in range(15)]
        self.assertEqual(len(self.result(rows).uses), 1)

    def test_cost_supported_replacement_has_no_horizon(self):
        rows = [observation(i, 120000 - i * 200, "A" if i < 30 else "D", raised=i == 1)
                for i in range(33)]
        points = [ResolvedCostPoint(row.frame_index, row.video_time_ms, row.video_time_ms,
                                   value, None, value, "gauge", "ok", True)
                  for row, value in zip(rows, [5, 5, 1] + [1] * 30)]
        result = _infer_team_detailed(rows, 1, 1, SkillCardUseInferenceConfig(), points)
        self.assertEqual(len(result.uses), 1)
        self.assertEqual(result.uses[0].video_time_ms, 400)
        self.assertTrue(result.uses[0].cost_evidence)

    def test_configurable_position_threshold(self):
        self.assertEqual(len(self.result(self.rows(1400), position_only_proximity_ms=1500).uses), 1)


if __name__ == "__main__":
    unittest.main()
