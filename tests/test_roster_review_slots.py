"""Targeted tests for in-team slot ordering.

Each case is one where a wrong implementation still writes a plausible store:
an off-by-one base silently shifts every thumbnail-ordered team by one slot, a
signal-mixing fallback produces an order no signal ever asserted, and filling a
recogniser's gap with a hand-added student fabricates the one fact the reviewer
could not supply. None of these raises; all of them are only visible here.
"""

from __future__ import annotations

import json
from typing import Any

from kronos_analyzer.roster_review.slots import (
    STRIKER_SLOTS,
    UNSOURCED,
    assign_slots,
    assign_role_slots,
    order_discrepancy,
    resolve_slot_order,
    signal_positions,
)


def claim(sid: str, slot: int | None, **extra: Any) -> dict[str, Any]:
    evidence: dict[str, Any] = {"slot_index": slot}
    evidence.update(extra)
    return {"sid": sid, "evidence_json": json.dumps(evidence)}


def test_thumbnail_slots_are_zero_based_and_normalised() -> None:
    # L1 writes thumbnail slots 0-based. Reading them as 1-based would put the
    # whole team one slot to the left and nothing downstream would notice.
    positions = signal_positions("thumbnail", [claim("a", 0), claim("b", 5)])
    assert positions == {"a": 1, "b": 6}


def test_description_and_character_select_are_one_based() -> None:
    assert signal_positions("description", [claim("a", 1)]) == {"a": 1}
    assert signal_positions("character_select", [claim("a", 1)]) == {"a": 1}


def test_signal_outside_the_chain_offers_no_order() -> None:
    # l1_roster carries a slot_index too, but it is not in the precedence chain
    # and must never quietly supply an order.
    assert signal_positions("l1_roster", [claim("a", 1)]) == {}


def test_precedence_prefers_thumbnail_then_character_select() -> None:
    # Owner ruling: thumbnail >= character_select >> description. Description
    # last is the whole point of the chain -- it is the only one of the three
    # that is hand-typed, and the corpus shows it as the outlier against both
    # of the others.
    claims = {
        "thumbnail": [claim("a", 0), claim("b", 1)],
        "description": [claim("b", 1), claim("a", 2)],
        "character_select": [claim("a", 1), claim("b", 2)],
    }
    order = resolve_slot_order(claims)
    assert order is not None
    assert order.signal == "thumbnail"
    assert order.sequence() == ["a", "b"]

    del claims["thumbnail"]
    order = resolve_slot_order(claims)
    assert order is not None and order.signal == "character_select"

    del claims["character_select"]
    order = resolve_slot_order(claims)
    assert order is not None and order.signal == "description"


def test_signal_without_slot_data_falls_through() -> None:
    # A claim with no slot_index is not an opinion about order, so the chain
    # must continue rather than stopping on an empty thumbnail.
    claims = {
        "thumbnail": [claim("a", None)],
        "description": [claim("a", 1), claim("b", 2)],
    }
    order = resolve_slot_order(claims)
    assert order is not None and order.signal == "description"


def test_no_signal_has_an_opinion() -> None:
    assert resolve_slot_order({"cards": [claim("a", 1)]}) is None


def test_assign_slots_uses_signal_positions_not_submitted_order() -> None:
    order = resolve_slot_order({"thumbnail": [claim("a", 2), claim("b", 0)]})
    # Submitted b-last; the thumbnail says b sat first.
    assigned = assign_slots(["a", "b"], order)
    assert [(item.sid, item.slot_index, item.slot_source) for item in assigned] == [
        ("b", 1, "thumbnail"), ("a", 3, "thumbnail")]


def test_unnamed_member_goes_above_the_gap_not_into_it() -> None:
    # thumbnail recognised slots 1, 2 and 4; the reviewer added the student it
    # missed. Dropping them into slot 3 would invent the exact fact the
    # recogniser failed to produce.
    order = resolve_slot_order(
        {"thumbnail": [claim("a", 0), claim("b", 1), claim("c", 3)]})
    assigned = assign_slots(["a", "b", "c", "x"], order)
    assert [(item.sid, item.slot_index, item.slot_source) for item in assigned] == [
        ("a", 1, "thumbnail"), ("b", 2, "thumbnail"),
        ("c", 4, "thumbnail"), ("x", 5, UNSOURCED)]


def test_two_students_at_one_slot_do_not_share_a_position() -> None:
    # character_select emits both units behind an ambiguous display name at the
    # same slot. Positions are unique in a team, so the second is unplaced --
    # the signal genuinely does not know which of the pair sat there.
    order = resolve_slot_order(
        {"character_select": [claim("10098", 1), claim("10099", 1), claim("z", 2)]})
    assigned = assign_slots(["10098", "10099", "z"], order)
    assert [(item.sid, item.slot_index, item.slot_source) for item in assigned] == [
        ("10098", 1, "character_select"), ("z", 2, "character_select"),
        ("10099", 3, UNSOURCED)]


def test_no_order_falls_back_to_submitted_order_marked_as_such() -> None:
    assigned = assign_slots(["a", "b"], None)
    assert [(item.sid, item.slot_index, item.slot_source) for item in assigned] == [
        ("a", 1, UNSOURCED), ("b", 2, UNSOURCED)]


def test_discrepancy_is_reported_on_shared_students_only() -> None:
    claims = {
        # a, b agree; thumbnail also saw c, which description missed. A student
        # only one signal named is a recognition difference, not an ordering one.
        "thumbnail": [claim("a", 0), claim("b", 1), claim("c", 2)],
        "description": [claim("a", 1), claim("b", 2)],
    }
    assert order_discrepancy(claims) is None

    claims["description"] = [claim("b", 1), claim("a", 2)]
    clash = order_discrepancy(claims)
    assert clash is not None
    assert [(entry.signal, entry.order) for entry in clash.orders] == [
        ("thumbnail", ("a", "b")), ("description", ("b", "a"))]
    # Precedence order, so the first entry is the order a save would write.
    assert clash.disagree_with_winner() == ("description",)


def test_discrepancy_ignores_a_swap_confined_to_the_special_slots() -> None:
    # Owner ruling: "special slots position does not mean much, striker is much
    # more important". The last-two swap is the single commonest thumbnail /
    # character_select difference in the corpus; flagging it buried the striker
    # clashes that actually matter.
    claims = {
        "thumbnail": [claim("a", 0), claim("b", 1), claim("c", 2), claim("d", 3),
                      claim("s1", 4), claim("s2", 5)],
        "character_select": [claim("a", 1), claim("b", 2), claim("c", 3),
                             claim("d", 4), claim("s2", 5), claim("s1", 6)],
    }
    assert order_discrepancy(claims) is None

    # The same swap one slot lower -- inside the strikers -- is still reported.
    claims["character_select"] = [claim("a", 1), claim("b", 2), claim("d", 3),
                                  claim("c", 4), claim("s1", 5), claim("s2", 6)]
    clash = order_discrepancy(claims)
    assert clash is not None
    assert clash.orders[0].order == ("a", "b", "c", "d")
    assert clash.orders[1].order == ("a", "b", "d", "c")
    # Specials never enter the comparison at all, not even as context.
    assert "s1" not in clash.shared and "s2" not in clash.shared


def test_discrepancy_names_every_reporting_signal_not_just_the_dissenter() -> None:
    # "thumbnail and character_select agree, description does not" and
    # "thumbnail and description agree, character_select does not" are very
    # different findings under the owner's ruling, so the page has to be able to
    # tell them apart. Collapsing to a single pair would lose that.
    claims = {
        "thumbnail": [claim("a", 0), claim("b", 1), claim("c", 2)],
        "character_select": [claim("a", 1), claim("b", 2), claim("c", 3)],
        "description": [claim("a", 1), claim("c", 2), claim("b", 3)],
    }
    clash = order_discrepancy(claims)
    assert clash is not None
    assert clash.signals == ("thumbnail", "character_select", "description")
    assert clash.disagree_with_winner() == ("description",)


def test_striker_slots_is_the_boundary_the_data_shows() -> None:
    # Guards the constant itself: 1-4 striker / 5-6 special was measured
    # against SchaleDB SquadType over every segment-scoped claim in the store
    # (thumbnail: 749 Main in 1-4, 372 Support in 5-6, zero exceptions), not
    # assumed. A team fields six, so a different value here means the split
    # moved and the corpus measurement has to be redone.
    assert STRIKER_SLOTS == 4


def test_discrepancy_needs_two_shared_students() -> None:
    claims = {
        "thumbnail": [claim("a", 0)],
        "description": [claim("a", 3), claim("b", 1)],
    }
    assert order_discrepancy(claims) is None


def test_discrepancy_never_changes_the_resolved_order() -> None:
    # The whole point: surfacing a clash must not feed back into the write.
    claims = {
        "thumbnail": [claim("a", 0), claim("b", 1)],
        "description": [claim("b", 1), claim("a", 2)],
    }
    assert order_discrepancy(claims) is not None
    order = resolve_slot_order(claims)
    assert order is not None and order.signal == "thumbnail"
    assert order.sequence() == ["a", "b"]


def test_role_slots_move_units_to_their_fixed_slot_groups() -> None:
    assigned = assign_slots(["special", "striker"], None)
    result = assign_role_slots(assigned, {"striker": "striker", "special": "special"})
    assert result.issues == ()
    assert [(item.sid, item.slot_index, item.slot_source) for item in result.assignments] == [
        ("striker", 2, UNSOURCED), ("special", 5, UNSOURCED),
    ]


def test_unknown_role_and_role_overflow_block_publication() -> None:
    unknown = assign_role_slots(assign_slots(["mystery"], None), {"mystery": None})
    assert unknown.assignments == ()
    assert unknown.issues == ("unknown_role:mystery",)
    sids = [f"s{index}" for index in range(5)]
    overflow = assign_role_slots(assign_slots(sids, None), dict.fromkeys(sids, "striker"))
    assert overflow.assignments == ()
    assert overflow.issues == ("striker_overflow:5",)


def test_unreadable_evidence_falls_through_rather_than_raising() -> None:
    claims = {
        "thumbnail": [{"sid": "a", "evidence_json": "{not json"}],
        "description": [claim("a", 1)],
    }
    order = resolve_slot_order(claims)
    assert order is not None and order.signal == "description"
