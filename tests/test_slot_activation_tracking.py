from dataclasses import replace
from unittest.mock import patch

import pytest

from kronos_analyzer import skill_card_use_inference as inference
from test_skill_replacement_cutoffs import observation


def infer(rows, **config):
    return inference._infer_team(rows, 1, 1, inference.SkillCardUseInferenceConfig(**config))


def test_incoming_raised_card_starts_its_own_activation():
    rows = [observation(0, 120000), observation(1, 119800, raised=True),
            observation(2, 119600, "D", raised=True),
            observation(3, 119400, "D", raised=True), observation(4, 119200, "E")]
    uses = infer(rows)
    assert [(use.skill_card_id, use.video_time_ms, use.evidence_end_video_time_ms)
            for use in uses] == [("A", 200, 400), ("D", 400, 800)]
    assert all(use.evidence_status == "confirmed" for use in uses)
    assert all(use.inferred_use_cost is None for use in uses)


@pytest.mark.parametrize("gauge", [[5, 5, 5], [5, 5.1, 5.2]])
def test_flat_or_rising_gauge_does_not_veto_activation(gauge):
    rows = [observation(0, 120000), observation(1, 119800, raised=True), observation(2, 119600, "D")]
    points = [inference.ResolvedCostPoint(row.frame_index, row.video_time_ms, row.video_time_ms,
                                        value, None, value, "gauge", "ok", True)
              for row, value in zip(rows, gauge)]
    uses = inference._infer_team(rows, 1, 1, inference.SkillCardUseInferenceConfig(), resolved_costs=points)
    assert len(uses) == 1
    assert uses[0].raised_evidence
    assert not uses[0].cost_evidence
    assert uses[0].inferred_use_cost is None  # No drop does not establish zero cost.
    assert uses[0].evidence_status == "confirmed"


def test_other_slot_recognition_change_does_not_veto_use():
    rows = [observation(0, 120000), observation(1, 119800, raised=True), observation(2, 119600, "D")]
    rows[-1].raid.skills[1].skill_card_id = "E"
    uses = infer(rows)
    assert [(use.skill_card_id, use.x_slot) for use in uses] == [("A", 0)]


def test_overlapping_slot_activations_survive_simultaneous_replacement():
    rows = [observation(0, 120000), observation(1, 119800, raised=True),
            observation(2, 119600), observation(3, 119400, "D")]
    rows[2].raid.skills[1].box_xyxy = (100, 70, 180, 170)
    rows[3].raid.skills[1].skill_card_id = "E"
    uses = infer(rows)
    assert [(use.skill_card_id, use.x_slot) for use in uses] == [("A", 0), ("B", 1)]


def test_unknown_raised_observation_does_not_extend_previous_cards_deadline():
    rows = [observation(0, 120000), observation(1, 119800, raised=True),
            observation(2, 119600, None, raised=True),
            observation(3, 119400, None, raised=True), observation(4, 119200, "D")]
    assert infer(rows) == []


def test_unknown_does_not_create_replacement_and_short_gap_is_allowed():
    rows = [observation(0, 120000), observation(1, 119800, raised=True),
            observation(2, 119600, None), observation(3, 119400, "D")]
    uses = infer(rows)
    assert len(uses) == 1
    assert uses[0].skill_card_id == "A"
    assert uses[0].evidence_end_video_time_ms == 600


@pytest.mark.parametrize("card,elapsed,accepted", [
    ("A", 400, True), ("A", 401, False),
    ("Skill_Portrait_rio", 4400, True), ("Skill_Portrait_rio", 4401, False),
    ("Skill_Portrait_CH0158", 4400, True), ("Skill_Portrait_CH0158", 4401, False),
])
def test_deadline_belongs_to_outgoing_card(card, elapsed, accepted):
    rows = [observation(0, 120200, card), observation(1, 120000, card, raised=True),
            observation(2, 120000 - elapsed, "D", raised=True)]
    assert bool(infer(rows)) == accepted


def test_late_raised_replacement_cannot_bypass_deadline_with_cost():
    rows = [observation(0, 120000), observation(1, 119800, raised=True),
            observation(2, 119600), observation(3, 119400), observation(4, 119200, "D")]
    points = [inference.ResolvedCostPoint(row.frame_index, row.video_time_ms, row.video_time_ms,
                                        value, None, value, "gauge", "ok", True)
              for row, value in zip(rows, [5, 5, 5, 1, 1])]
    assert inference._infer_team(rows, 1, 1, inference.SkillCardUseInferenceConfig(), resolved_costs=points) == []


def test_unraised_replacement_without_cost_is_not_a_use():
    assert infer([observation(0, 120000), observation(1, 119800, "D")]) == []


def test_optional_confirmation_uses_replacement_onset_not_confirmation_time():
    rows = [observation(i, 120000 - i * 200, raised=i == 3) for i in range(4)]
    rows.extend(observation(i, 120000 - i * 200, "D") for i in range(4, 9))
    with patch.object(inference, "_reconcile_identities", inference._reconcile_confirmed_identities):
        uses = infer(rows)
    assert len(uses) == 1
    assert uses[0].skill_card_id == "A"
    assert uses[0].video_time_ms == 600
