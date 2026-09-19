from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kronos_analyzer.raid import RaidResult, RaidSkillResult
from kronos_analyzer.session_aggregator import SceneObservation
from kronos_analyzer.skill_card_use_inference import (
    SkillCardUseInferenceConfig, _infer_team, _reconcile_identities,
    _reconcile_confirmed_identities, _within_replacement_cutoff,
)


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


class ReplacementCutoffTests(unittest.TestCase):
    def test_single_observation_is_enough_and_confirmation_is_preserved(self):
        rows = [observation(i, 120000 - i * 200) for i in range(3)]
        rows.append(observation(3, 119400, "D"))
        config = SkillCardUseInferenceConfig()
        self.assertEqual(_reconcile_identities(rows, config)[-1].new.skill_card_id, "D")
        self.assertFalse(any(c.new.skill_card_id == "D" for c in _reconcile_confirmed_identities(rows, config)))

    def test_game_timer_boundaries_and_rio_variant(self):
        for card, elapsed, expected in [("A", 400, True), ("A", 401, False),
                                        ("Skill_Portrait_rio", 4400, True),
                                        ("Skill_Portrait_rio", 4401, False),
                                        ("Skill_Portrait_rio_battle", 401, False),
                                        ("A", 0, True)]:
            with self.subTest(card=card, elapsed=elapsed):
                rows = [observation(0, 120000, card), observation(1, 120000 - elapsed, "D")]
                config = SkillCardUseInferenceConfig()
                change = _reconcile_identities(rows, config)[-1]
                self.assertEqual(_within_replacement_cutoff(rows[0], change, rows, config), expected)

    def test_missing_timer_uses_recognition_intervals_not_video_frame_indices(self):
        for card, intervals, expected in [("A", 2, True), ("A", 3, False),
                                           ("Skill_Portrait_rio", 22, True),
                                           ("Skill_Portrait_rio", 23, False)]:
            with self.subTest(card=card, intervals=intervals):
                rows = [observation(i, None, card) for i in range(intervals)]
                rows.append(observation(intervals, None, "D"))
                config = SkillCardUseInferenceConfig()
                self.assertEqual(_within_replacement_cutoff(rows[0], _reconcile_identities(rows, config)[-1], rows, config), expected)

    def test_unreliable_and_increasing_timer_fall_back_to_samples(self):
        for invalid in (True, False):
            rows = [observation(i, 120000 if invalid else 120000 + i * 200) for i in range(3)]
            rows.append(observation(3, 120000 if invalid else 120600, "D"))
            if invalid:
                rows = [replace(row, timer_validation_status="missing") for row in rows]
            config = SkillCardUseInferenceConfig()
            self.assertFalse(_within_replacement_cutoff(rows[0], _reconcile_identities(rows, config)[-1], rows, config))

    def test_raised_deadline_starts_at_last_raised_sample(self):
        rows = [observation(i, 120000 - i * 200, raised=i in (1, 2, 3)) for i in range(4)]
        rows.append(observation(4, 119200, "D"))
        uses = _infer_team(rows, 1, 1, SkillCardUseInferenceConfig())
        self.assertEqual(len(uses), 1)
        self.assertTrue(uses[0].raised_evidence)
        self.assertEqual(uses[0].skill_card_id, "A")

    def test_cost_only_obeys_same_cutoff(self):
        for card, elapsed, expected in [("A", 400, 1), ("A", 401, 0),
                                        ("Skill_Portrait_rio", 4400, 1),
                                        ("Skill_Portrait_rio", 4401, 0)]:
            with self.subTest(card=card, elapsed=elapsed):
                rows = [observation(0, 120200, card, cost=5),
                        observation(1, 120000, card, cost=1),
                        observation(2, 120000 - elapsed, "D", cost=1)]
                config = SkillCardUseInferenceConfig(cost_min_observations=1)
                uses = _infer_team(rows, 1, 1, config, use_legacy_badge=True)
                self.assertEqual(len(uses), expected)


if __name__ == "__main__":
    unittest.main()
