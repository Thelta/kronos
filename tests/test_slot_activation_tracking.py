import pytest

from kronos_analyzer import skill_card_use_inference as inference
from test_skill_replacement_cutoffs import observation


def infer(rows, values=None, **config):
    points = None if values is None else [
        inference.ResolvedCostPoint(row.frame_index, row.video_time_ms, row.video_time_ms,
                                    value, None, value, "gauge", "ok", value is not None)
        for row, value in zip(rows, values)
    ]
    return inference._infer_team_detailed(rows, 1, 1, inference.SkillCardUseInferenceConfig(**config), points)


def rows_for(cards, raised=()):
    return [observation(i, 120000 - i * 200, card, raised=i in raised) for i, card in enumerate(cards)]


def decisions(result):
    return result.diagnostics[0]["transitions"]


def test_rapid_incoming_raised_card_is_its_own_activation():
    rows = rows_for(["A", "A", "D", "D", "E", "E", "E"], (1, 2, 3))
    result = infer(rows, [8, 8, 5, 5, 2, 2, 2])
    assert [(use.skill_card_id, use.video_time_ms) for use in result.uses] == [("A", 400), ("D", 800)]
    assert [d["selection_start"]["video_time_ms"] for d in decisions(result)] == [200, 400]
    assert all(use.cost_before > use.cost_after for use in result.uses)


@pytest.mark.parametrize("values", [[5] * 6, [5, 5.1, 5.2, 5.3, 5.4, 5.5], None])
def test_flat_rising_or_missing_cost_allows_supported_position(values):
    result = infer(rows_for(["A"] * 3 + ["D"] * 3, (1, 2)), values)
    assert len(result.uses) == 1
    use = result.uses[0]
    assert use.video_time_ms == 400
    assert use.raised_evidence and not use.cost_evidence
    assert use.inferred_use_cost is None
    assert decisions(result)[0]["timing_method"] == "position_estimate"
    assert decisions(result)[0]["execution_interval"] == {
        "start": {"frame_index": 24, "video_time_ms": 400},
        "end": {"frame_index": 36, "video_time_ms": 600},
    }


def test_short_replacement_requires_both_position_and_cost():
    rows = rows_for(["A", "A", "D"], (1,))
    assert not infer(rows).uses
    assert not infer(rows_for(["A", "A", "D"]), [5, 5, 1]).uses
    assert len(infer(rows, [5, 5, 1]).uses) == 1
    assert decisions(infer(rows))[0]["reason"] == "replacement_unconfirmed"


def test_all_short_transitions_survive_without_becoming_uses():
    result = infer(rows_for(["A", "A", "noise", "A", "D", "E"]))
    assert [(d["outgoing_card_id"], d["incoming_card_id"]) for d in decisions(result)] == [
        ("A", "noise"), ("noise", "A"), ("A", "D"), ("D", "E"),
    ]
    assert not result.uses
    assert all(d["reason"] for d in decisions(result))


def test_unknown_and_empty_preserve_occupancy_and_do_not_extend_raising():
    rows = rows_for(["A", "A", None, "A", "D", "D", "D"], (1, 2, 3))
    rows[3].raid.skills[0].empty_flag = True
    result = infer(rows)
    assert len(result.uses) == 1
    assert result.uses[0].video_time_ms == 200
    assert len(decisions(result)) == 1
    occupancy = result.diagnostics[0]["occupancies"][0]
    assert [gap["reason"] for gap in occupancy["gaps"]] == ["unknown", "empty"]


def test_initial_population_and_missing_terminal_replacement_are_not_uses():
    result = infer(rows_for([None, "A", "A", "A"], (2, 3)), [8, 8, 4, 4])
    assert not result.uses and not decisions(result)
    assert result.diagnostics[0]["deductions"][0]["reason"] == "no_supported_transition"


def test_latest_selection_wins_over_canceled_burst():
    result = infer(rows_for(["A"] * 10 + ["D"] * 3, (1, 8, 9)), [8] * 9 + [4] * 4)
    assert len(result.uses) == 1
    assert result.uses[0].video_time_ms == 1800
    assert decisions(result)[0]["selection_start"]["video_time_ms"] == 1600
    assert len(result.diagnostics[0]["occupancies"][0]["raised_bursts"]) == 2


def test_expired_selection_does_not_block_newer_cost_only_use():
    result = infer(rows_for(["A"] * 12 + ["D"] * 3, (1,)), [5] * 10 + [1] * 5)
    assert len(result.uses) == 1
    assert result.uses[0].video_time_ms == 2000
    assert result.uses[0].cost_evidence and not result.uses[0].raised_evidence


def test_position_disambiguates_simultaneous_slot_changes():
    rows = rows_for(["A"] * 3 + ["D"] * 3, (2,))
    for row in rows[3:]:
        row.raid.skills[1].skill_card_id = "E"
    result = infer(rows, [5, 5, 5, 1, 1, 1])
    assert [(use.skill_card_id, use.x_slot) for use in result.uses] == [("A", 0)]
    assert result.diagnostics[0]["deductions"][0]["assigned_transition_id"] == 0


def test_simultaneous_changes_without_position_keep_deduction_ambiguous():
    rows = rows_for(["A"] * 3 + ["D"] * 3)
    for row in rows[3:]:
        row.raid.skills[1].skill_card_id = "E"
    result = infer(rows, [5, 5, 5, 1, 1, 1])
    assert not result.uses
    assert all(d["reason"] == "ambiguous_cost_ownership" for d in decisions(result))
    assert result.diagnostics[0]["deductions"][0]["assigned_transition_id"] is None


def test_consecutive_decreases_for_different_uses_are_not_merged():
    rows = rows_for(["A", "A", "D", "E", "E", "E"], (1, 2))
    result = infer(rows, [8, 8, 5, 1, 1, 1])
    assert [use.inferred_use_cost for use in result.uses] == [3, 4]
    assert [use.video_time_ms for use in result.uses] == [400, 600]


def test_consecutive_uniquely_owned_decreases_can_describe_one_use():
    result = infer(rows_for(["A"] * 4 + ["D"] * 3, (1, 2)), [8, 8, 5, 3, 3, 3, 3])
    assert len(result.uses) == 1
    assert (result.uses[0].cost_before, result.uses[0].cost_after) == (8, 3)
    assert decisions(result)[0]["deduction_ids"] == [0, 1]


def test_separate_deductions_in_one_occupancy_are_not_forced_into_one_use():
    result = infer(rows_for(["A"] * 5 + ["D"] * 3), [8, 8, 5, 6, 3, 3, 3, 3])
    assert not result.uses
    assert decisions(result)[0]["reason"] == "multiple_separate_deductions"
    assert all(d["assigned_transition_id"] is None for d in result.diagnostics[0]["deductions"])


def test_cost_discontinuity_is_not_a_deduction():
    result = infer(rows_for(["A"] * 3 + ["D"] * 3, (2,)), [5, None, 1, 1, 1, 1])
    assert len(result.uses) == 1 and not result.uses[0].cost_evidence
    assert not result.diagnostics[0]["deductions"]


def test_cost_before_is_sample_before_deduction_even_when_selection_started_earlier():
    result = infer(rows_for(["A"] * 4 + ["D"] * 3, (1, 2, 3)), [5, 5.2, 5.4, 1.4, 1.6, 1.8, 2])
    use = result.uses[0]
    assert (use.video_time_ms, use.cost_before, use.cost_after, use.inferred_use_cost) == (600, 5.4, 1.4, 4)


def test_form_change_is_not_vetoed():
    rows = rows_for(["Skill_Portrait_CH0187Mod"] * 3 + ["Skill_Portrait_CH0187"] * 3, (2,))
    for row in rows:
        row.raid.skills[0].character_id = "10062"
    assert len(infer(rows).uses) == 1


def test_character_metadata_change_is_not_card_change():
    rows = rows_for(["A"] * 5)
    rows[2].raid.skills[0].character_id = "distorted"
    assert not decisions(infer(rows))


def test_inference_does_not_sort_or_mutate_input():
    rows = rows_for(["A"] * 3 + ["D"] * 3, (2,))
    reversed_rows = list(reversed(rows))
    infer(reversed_rows)
    assert [row.frame_index for row in reversed_rows] == [row.frame_index for row in reversed(rows)]


def test_configuration_is_versioned_and_has_no_replacement_horizons():
    config = inference.SkillCardUseInferenceConfig().to_dict()
    assert config["algorithm_version"] == inference.SKILL_USE_ALGORITHM_VERSION
    assert not any("horizon" in key for key in config)
    with pytest.raises(ValueError):
        inference.SkillCardUseInferenceConfig(position_only_proximity_ms=0)


@pytest.mark.parametrize("raised_index,expected_cost", [(3, True), (4, False)])
def test_geometry_can_lag_deduction_by_one_recognition_sample(raised_index, expected_cost):
    rows = rows_for(["A"] * 5 + ["D"] * 3, (raised_index,))
    for row in rows[5:]:
        row.raid.skills[1].skill_card_id = "E"
    result = infer(rows, [5, 5, 1, 1, 1, 1, 1, 1])
    use = next(use for use in result.uses if use.skill_card_id == "A")
    assert use.cost_evidence == expected_cost
    if expected_cost:
        assert use.video_time_ms == 400
        assert use.cost_before == 5
        assert decisions(result)[0]["selection_start"]["video_time_ms"] == 600

def reliable_badge_rows():
    from dataclasses import replace
    rows = rows_for(["A"] * 3 + ["D"] * 6)
    # Remove outgoing slot 0 at the deduction; slot 1 changes much later.
    rows[2].raid.skills = [skill for skill in rows[2].raid.skills if skill.x_slot != 0]
    for row in rows[6:]:
        row.raid.skills[1].skill_card_id = "E"
    points = []
    for i, row in enumerate(rows):
        badge = 3 if i < 2 else 0
        row.raid.cost = badge
        rows[i] = replace(row, scene_diagnostics={"fields": [{"name": "cost", "selected_source": "classifier",
            "issue": None, "classifier": {"accepted": True, "issue": None, "magnitude_confidence": .99},
            "anchor": {"usable": True}}]})
        points.append(inference.ResolvedCostPoint(
            row.frame_index, row.video_time_ms, row.video_time_ms,
            3.1 if i < 2 else None, badge, 3.1 if i < 2 else 0,
            "gauge" if i < 2 else "badge_fallback",
            "gauge_accepted" if i < 2 else "reliable_badge_fallback;source_barrier" if i == 2 else "reliable_badge_fallback",
            i != 2,
        ))
    return rows, points


def test_reliable_badge_drop_is_independent_of_gauge_source_barrier():
    rows, points = reliable_badge_rows()
    result = inference._infer_team_detailed(rows, 1, 1, inference.SkillCardUseInferenceConfig(), points)
    assert [(use.skill_card_id, use.video_time_ms) for use in result.uses] == [("A", 400)]
    use = result.uses[0]
    assert (use.cost_before, use.cost_after, use.inferred_use_cost) == (3, 0, 3)
    assert not use.raised_evidence
    deduction = result.diagnostics[0]["deductions"][0]
    assert deduction["source"] == "reliable_badge"
    assert deduction["reason"] == "unique_disappearance_match"
    assert decisions(result)[0]["disappearance_evidence"]


@pytest.mark.parametrize("problem", ["unreliable_classifier", "unresolved", "other_barrier", "single_spike", "different_gauge_integer", "time_gap"])
def test_badge_evidence_cannot_bypass_other_uncertainties(problem):
    from dataclasses import replace
    rows, points = reliable_badge_rows()
    if problem == "unreliable_classifier":
        rows[2].scene_diagnostics["fields"][0]["classifier"]["accepted"] = False
    elif problem == "unresolved":
        points[2] = replace(points[2], value=None, source="unresolved", reason="gauge_missing")
    elif problem == "other_barrier":
        points[2] = replace(points[2], reason=points[2].reason + ";unexplained_jump")
    elif problem == "single_spike":
        rows[3].raid.cost = 3
    elif problem == "different_gauge_integer":
        points[1] = replace(points[1], value=4.1)
    elif problem == "time_gap":
        for i in range(2, len(rows)):
            rows[i] = replace(rows[i], video_time_ms=rows[i].video_time_ms + 1000)
            points[i] = replace(points[i], video_time_ms=rows[i].video_time_ms)
    result = inference._infer_team_detailed(rows, 1, 1, inference.SkillCardUseInferenceConfig(), points)
    assert not any(d["source"] == "reliable_badge" for d in result.diagnostics[0]["deductions"])


def test_overlapping_lowering_card_does_not_hide_newly_raised_slot():
    row = observation(0, 120000)
    row.raid.skills[0].box_xyxy = (0, 82, 80, 182)
    row.raid.skills[1].box_xyxy = (100, 70, 180, 170)
    assert inference._raised_slot(row) == 1


def test_short_animation_misread_cannot_claim_position_only_use():
    result = infer(rows_for(["A", "A", "A", "noise", "D", "D", "D"], (2, 3)), [5, 5, 5, 1, 1, 1, 1])
    assert [(use.skill_card_id, use.video_time_ms) for use in result.uses] == [("A", 600)]
    assert len(decisions(result)) == 2
    assert decisions(result)[1]["reason"] == "outgoing_identity_unconfirmed"
