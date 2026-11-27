from test_slot_activation_tracking import rows_for, infer
from kronos_analyzer import skill_card_use_inference as inference


def test_observed_lowering_splits_raises_even_within_group_gap():
    rows = rows_for(['A'] * 6 + ['D'] * 3, (1, 3, 4, 5))
    result = infer(rows, [8] * 5 + [4] * 4)
    old = result.diagnostics[0]['occupancies'][0]
    assert [[r['video_time_ms'] for r in b] for b in old['raised_bursts']] == [[200], [600, 800, 1000]]
    assert result.uses[0].video_time_ms == 1000
    assert result.diagnostics[0]['transitions'][0]['selection_start']['video_time_ms'] == 600


def test_missing_detection_does_not_prove_cancellation():
    rows = rows_for(['A'] * 6 + ['D'] * 3, (1, 3, 4, 5))
    rows[2].raid.skills = rows[2].raid.skills[1:]
    old = infer(rows).diagnostics[0]['occupancies'][0]
    assert len(old['raised_bursts']) == 1


def test_lowering_before_delayed_replacement_keeps_execution_evidence():
    rows = rows_for(['A'] * 9 + ['D'] * 3, (1, 2))
    result = infer(rows, [8] * 3 + [4] * 9)
    assert [(u.skill_card_id, u.video_time_ms, u.cost_evidence) for u in result.uses] == [('A', 600, True)]


def test_cancel_a_then_select_and_use_b_then_later_use_a():
    rows = rows_for(['A'] * 10 + ['D'] * 3, (1, 8, 9))
    for i, row in enumerate(rows):
        if i in (3, 4):
            row.raid.skills[1].box_xyxy = (100, 70, 180, 170)
        if i >= 5:
            row.raid.skills[1].skill_card_id = 'E'
    result = infer(rows, [10] * 5 + [7] * 4 + [3] * 4)
    assert [(u.skill_card_id, u.video_time_ms) for u in result.uses] == [('B', 1000), ('A', 1800)]


def test_later_cancelled_selection_cannot_steal_earlier_spend():
    rows = rows_for(['A'] * 4 + ['D'] * 10, (1, 2))
    for i, row in enumerate(rows):
        if i in (4, 5, 10, 11):
            row.raid.skills[1].box_xyxy = (100, 70, 180, 170)
        if i >= 12:
            row.raid.skills[1].skill_card_id = 'E'
    result = infer(rows, [10] * 3 + [7] * 9 + [3] * 2)
    assert [(u.skill_card_id, u.video_time_ms) for u in result.uses] == [('A', 600), ('B', 2400)]
    deduction = result.diagnostics[0]['deductions'][0]
    assert len(deduction['position_supported_transition_ids']) == 1

def test_raise_during_a_spend_claims_it_even_if_the_card_is_raised_again_later():
    # A is raised while the cost drops, lowered, raised again and then leaves.
    # A later raise does not prove the earlier one was put back: a used card can
    # be selected again (CH0187) or return as itself (Rio copy). The raise that
    # was in progress during the spend owns it; the card then pays only once.
    rows = rows_for(['A'] * 10 + ['D'] * 3, (1, 2, 8, 9))
    result = infer(rows, [10] * 2 + [7] * 7 + [3] * 4)
    assert [(u.skill_card_id, u.video_time_ms, u.cost_before) for u in result.uses] == [('A', 400, 10)]
    first, second = result.diagnostics[0]['deductions']
    assert first['assigned_transition_id'] == 0
    assert second['assigned_transition_id'] is None
    assert second['already_paid_transition_ids'] == [0]


def test_next_card_picked_right_after_a_play_cannot_steal_its_spend():
    # A is raised and played; B is picked one sample after the cost drops. B's
    # raise starts after the spend, so it is only a late candidate and loses to A.
    rows = rows_for(['A'] * 4 + ['D'] * 6, (1, 2))
    for i, row in enumerate(rows):
        if i in (3, 4, 5):
            row.raid.skills[1].box_xyxy = (100, 70, 180, 170)
        if i >= 6:
            row.raid.skills[1].skill_card_id = 'E'
    result = infer(rows, [10] * 3 + [6] * 7)
    assert [(u.skill_card_id, u.video_time_ms) for u in result.uses][0] == ('A', 600)
    deduction = result.diagnostics[0]['deductions'][0]
    assert deduction['reason'] == 'unique_position_match'
