from __future__ import annotations

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kronos_analyzer.cost_correction import ResolvedCostPoint
from kronos_analyzer.raid import RaidResult, RaidSkillResult
from kronos_analyzer.session_aggregator import SceneObservation
from kronos_analyzer.skill_card_use_inference import (
    SkillCardUseInferenceConfig, _infer_team_detailed,
)

STATES = ("normal", "flash", "dim_gauge", "disabled_gauge", "empty")


def card(slot, identity, *, raised=False, copy=0.0, state="normal", similarity=0.9):
    top = 70 if raised else 100
    probabilities = tuple(1.0 if item == state else 0.0 for item in STATES)
    return RaidSkillResult(
        slot, (slot * 100, top, slot * 100 + 80, top + 100),
        .9, 0, "card", 0, False, identity, identity, similarity, .2,
        x_slot=slot, native_state=state, state_probabilities=probabilities,
        copy_probability=copy, copy_flag=copy >= .5,
    )


def row(index, slot0=None, *, timer_ms=None):
    """``slot0`` is a card() for slot 0, or None when nothing is detected there."""
    timer_ms = 120000 - index * 200 if timer_ms is None else timer_ms
    timer = f"{timer_ms // 60000:02}:{timer_ms // 1000 % 60:02}.{timer_ms % 1000:03}"
    skills = [card(1, "B"), card(2, "C")] + ([slot0] if slot0 is not None else [])
    return SceneObservation(index * 12, index * 200, "raid", raid=RaidResult(None, None, timer, skills=skills))


def costs(rows, values):
    return [ResolvedCostPoint(item.frame_index, item.video_time_ms, item.video_time_ms,
                              value, None, value, "gauge", "ok", True)
            for item, value in zip(rows, values)]


def infer(rows, values=None, **config):
    points = costs(rows, values) if values is not None else None
    return _infer_team_detailed(rows, 1, 1, SkillCardUseInferenceConfig(**config), points)


class RioCopyTests(unittest.TestCase):
    def copy_then_original(self, copy_probability):
        # A Rio copy of A is raised and used, the slot blanks, then the original A arrives.
        rows = [row(i, card(0, "A", copy=copy_probability)) for i in range(4)]
        rows += [row(4, card(0, "A", copy=copy_probability, raised=True)),
                 row(5, card(0, "A", copy=copy_probability, raised=True)),
                 row(6), row(7)]
        rows += [row(i, card(0, "A", copy=0.0)) for i in range(8, 13)]
        values = [8, 8, 8, 8, 8, 8, 5, 5, 5, 5, 5, 5, 5]
        return infer(rows, values)

    def test_used_copy_replaced_by_its_original_is_a_use(self):
        result = self.copy_then_original(1.0)
        self.assertEqual([(use.skill_card_id, use.video_time_ms) for use in result.uses], [("A", 1200)])
        transition = result.diagnostics[0]["transitions"][0]
        self.assertEqual((transition["outgoing_copy"], transition["incoming_copy"]), (True, False))

    def test_without_copy_signal_the_same_sequence_has_no_card_change(self):
        result = self.copy_then_original(0.0)
        self.assertEqual(result.uses, ())
        self.assertEqual(result.diagnostics[0]["transitions"], [])

    def test_uncertain_copy_probability_keeps_current_status(self):
        rows = [row(i, card(0, "A", copy=p)) for i, p in enumerate((1., 1., 1., .5, .7, .3, 1., 1.))]
        result = infer(rows)
        self.assertEqual(len(result.diagnostics[0]["occupancies"]), 3)  # slot 0 plus B and C
        self.assertEqual(result.diagnostics[0]["transitions"], [])

    def test_confident_copy_flip_is_a_card_change(self):
        rows = [row(i, card(0, "A", copy=1.0 if i < 4 else 0.0)) for i in range(8)]
        transitions = infer(rows).diagnostics[0]["transitions"]
        self.assertEqual(len(transitions), 1)


RIO = "Skill_Portrait_CH0158"


class RioCopyWindowTests(unittest.TestCase):
    """hlRVktpP7mc team 1: after a Rio use, the card that replaces hers in her slot is the copy."""

    def rio_then(self, after, values_after, *, rio_raised=(1, 2), rio_paid=True):
        # Rio raised and paid at 400 ms, stays greyed in her slot until 2400 ms, then turns into ``after``.
        rows = [row(i, card(0, RIO, raised=i in rio_raised)) for i in range(13)]
        rows += [row(13 + i, slot0) for i, slot0 in enumerate(after)]
        values = ([8, 8, 6] if rio_paid else [8, 8, 8]) + [6] * 10 + list(values_after)
        return infer(rows, values)

    def test_replacement_is_the_copy_whatever_its_probability_says(self):
        # 1:58.17: the greyed copy is scored 0.04-0.48 and flips; it is raised and played at 5400 ms.
        copy = [0.0] * 6 + [1.0] * 3 + [0.0] * 4
        after = ([card(0, "A", copy=p) for p in copy] + [card(0, "A", raised=True)] * 2
                 + [card(0, "D")] * 4)
        result = self.rio_then(after, [6] * 14 + [5] * 5)
        self.assertEqual([(use.skill_card_id, use.video_time_ms, use.copy) for use in result.uses],
                         [(RIO, 400, False), ("A", 5400, True)])
        team = result.diagnostics[0]
        self.assertEqual(team["copy_windows"], [{"x_slot": 0, "video_time_ms": 400, "frame_index": 24}])
        slot0 = [item for item in team["occupancies"] if item["x_slot"] == 0]
        self.assertEqual([(item["skill_card_id"], item["copy"]) for item in slot0], [(RIO, False), ("A", True), ("D", False)])

    def test_rio_card_turning_into_the_copy_is_not_a_rio_use(self):
        # 3:24.40: the transformation flash is read as a raise right before Rio's card "leaves".
        after = [card(0, "A", copy=0.0)] * 6
        result = self.rio_then(after, [6] * 6, rio_raised=(1, 2, 12))
        self.assertEqual([(use.skill_card_id, use.video_time_ms) for use in result.uses], [(RIO, 400)])
        transition = next(item for item in result.diagnostics[0]["transitions"] if not item.get("in_place"))
        self.assertEqual(transition["reason"], "rio_copy_transformation")
        self.assertIsNone(transition["use"])

    def test_raised_copy_may_be_followed_by_its_original(self):
        # 3:09.03: the copy is raised and played, the slot blanks, then the ally's original arrives.
        after = ([card(0, "A", copy=0.0)] * 4 + [card(0, "A", copy=0.0, raised=True)] * 2
                 + [None, None] + [card(0, "A", copy=0.0)] * 5)
        rows_values = [6] * 5 + [5] * 8
        result = self.rio_then(after, rows_values)
        uses = [(use.skill_card_id, use.video_time_ms, use.copy) for use in result.uses]
        self.assertEqual(uses, [(RIO, 400, False), ("A", 3600, True)])

    def test_without_a_rio_use_the_copy_probability_decides(self):
        after = [card(0, "A", copy=0.0)] * 6
        result = self.rio_then(after, [8] * 6, rio_raised=(), rio_paid=False)
        team = result.diagnostics[0]
        self.assertEqual(team["copy_windows"], [])
        self.assertFalse(next(item for item in team["occupancies"] if item["skill_card_id"] == "A")["copy"])


class WeakObservationTests(unittest.TestCase):
    def excursion(self, noise, **config):
        # A is confirmed and raised; its last raised sample is misread; D replaces it with a spend.
        rows = [row(i, card(0, "A")) for i in range(3)]
        rows += [row(3, card(0, "A", raised=True)), row(4, noise)]
        rows += [row(i, card(0, "D")) for i in range(5, 9)]
        return infer(rows, [5, 5, 5, 5, 5, 1, 1, 1, 1], **config)

    def test_flash_misread_cannot_take_the_outgoing_identity(self):
        result = self.excursion(card(0, "noise", raised=True, state="flash"), weak_native_states=("flash",))
        self.assertEqual([use.skill_card_id for use in result.uses], ["A"])
        slot0 = result.diagnostics[0]["occupancies"][0]
        self.assertEqual(slot0["gaps"][0]["reason"], "weak_state_flash")

    def test_normal_misread_still_replaces_the_identity(self):
        # Control: without a weak signal the excursion is indistinguishable from a real card.
        result = self.excursion(card(0, "noise", raised=True))
        self.assertNotEqual([use.skill_card_id for use in result.uses], ["A"])

    def test_low_similarity_is_a_gap_unless_disabled(self):
        rows = [row(i, card(0, "A")) for i in range(3)] + [row(3, card(0, "noise", similarity=.2))]
        rows += [row(i, card(0, "A")) for i in range(4, 7)]
        self.assertEqual(len(infer(rows, min_identity_similarity=None).diagnostics[0]["transitions"]), 2)
        gated = infer(rows).diagnostics[0]
        self.assertEqual(gated["transitions"], [])
        self.assertEqual(gated["occupancies"][0]["gaps"][0]["reason"], "weak_low_similarity")

    def test_low_similarity_crop_does_not_extend_the_current_card(self):
        # Exit animations are often reconciled onto the outgoing card itself.
        rows = [row(i, card(0, "A")) for i in range(3)] + [row(3, card(0, "A", similarity=.3))]
        slot0 = infer(rows).diagnostics[0]["occupancies"][0]
        self.assertEqual(len(slot0["observations"]), 3)
        self.assertEqual(slot0["gaps"][0]["reason"], "weak_low_similarity")

    def test_weak_state_of_the_current_card_still_counts(self):
        rows = [row(0, card(0, "A")), row(1, card(0, "A", state="flash")), row(2, card(0, "A"))]
        slot0 = infer(rows, weak_native_states=("flash",)).diagnostics[0]["occupancies"][0]
        self.assertEqual(len(slot0["observations"]), 3)
        self.assertIsNotNone(slot0["confirmation"])


if __name__ == "__main__":
    unittest.main()
