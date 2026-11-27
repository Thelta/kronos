import copy

import pytest

from kronos_analyzer import skill_card_use_inference as inference
from kronos_analyzer.burst_sampling import DimSpan
from kronos_analyzer.stateful_cards import FamilyState, StatefulCardCatalog
from test_skill_replacement_cutoffs import observation

P = "Skill_Portrait_"


def infer(cards, values, raised=(), copies=(), dims=(), **config):
    """One row per 200 ms; slot 0 shows ``cards[i]``, slots 1-2 stay put. ``dims``: (start_ms, end_ms)."""
    rows = [observation(i, 120000 - i * 200, card, raised=i in raised) for i, card in enumerate(cards)]
    for i in copies:
        rows[i].raid.skills[0].copy_probability = 1.0
    points = [inference.ResolvedCostPoint(row.frame_index, row.video_time_ms, row.video_time_ms,
                                          value, None, value, "gauge", "ok", True)
              for row, value in zip(rows, values)]
    return inference._infer_team_detailed(rows, 1, 1, inference.SkillCardUseInferenceConfig(**config), points,
                                          dims=[DimSpan(start, end, 80., 40.) for start, end in dims])


def used(result):
    return [(use.skill_card_id.removeprefix(P), use.video_time_ms) for use in result.uses]


def test_sword_of_light_spend_while_card_stays_is_a_use_and_counts_the_level():
    # L0 raised and paid at 1000 ms, stays (sometimes misread as _01), then
    # raised again and paid at 3600 ms, and leaves: Sword of Light, then Supernova at L1.
    cards = [P + "CH0334"] * 3 + [P + "CH0334_01", P + "CH0334"] * 6 + [P + "CH0334"] * 4 + ["D"] * 6
    values = [8] * 5 + [4] * 13 + [0] * 7
    result = infer(cards, values, raised={3, 4, 16, 17})
    assert used(result) == [("CH0334", 1000), ("CH0334_01", 3600)]
    assert [d["reason"] for d in result.diagnostics[0]["transitions"] if d["use"]][-1] == "in_place_cost"


def test_without_stateful_families_the_same_spend_is_lost_or_mislabelled():
    cards = [P + "CH0334"] * 15 + [P + "CH0334"] * 4 + ["D"] * 6
    values = [8] * 5 + [4] * 13 + [0] * 7
    result = infer(cards, values, raised={3, 4, 16, 17}, stateful_families=())
    assert len(result.uses) < 2


def test_hina_notes_without_spends_are_found_from_the_next_version_arriving():
    base, n1, n2, final = (P + "CH0230" + suffix for suffix in ("", "_01", "_02", "_03"))
    cards = [base] * 5 + [n1] * 5 + [n2] * 5 + [final] * 5 + ["D"] * 5
    values = [8] * 4 + [2] * 21
    result = infer(cards, values, raised={2, 3, 7, 8, 12, 13, 17, 18})
    assert [card for card, _ in used(result)] == ["CH0230", "CH0230_01", "CH0230_02", "CH0230_03"]
    assert {h["conflict"] for h in result.diagnostics[0]["stateful_families"]["hina_dress"]} == {None}


HINA = tuple(P + "CH0230" + suffix for suffix in ("", "_01", "_02", "_03"))
# hlRVktpP7mc 4:44 song: opening paid in place at 600 ms; notes cast at the
# ends of short dims (2400, 3200 ms) while the card still shows the previous
# version: each next version arrives ~2.3 s after its cast, after the next raise.
SONG_CARDS = [HINA[0]] * 4 + [HINA[1]] * 16 + [HINA[2]] * 8
SONG_RAISED = {2, 3, 12, 13, 16, 17}
# Two casts, plus the tail of the first one (starts 50 ms after it ends).
SONG_DIMS = [(2350, 2400), (2450, 2600), (3150, 3200)]


def test_hina_notes_are_timed_by_their_cast_dims():
    cards = SONG_CARDS + [HINA[3]] * 6 + ["D"] * 6
    raised = SONG_RAISED | {32, 33}
    values = [8] * 3 + [2] * 37
    result = infer(cards, values, raised=raised, dims=SONG_DIMS)
    assert used(result) == [("CH0230", 600), ("CH0230_01", 2400), ("CH0230_02", 3200), ("CH0230_03", 6600)]
    notes = [d for d in result.diagnostics[0]["transitions"] if d["reason"] == "in_place_cast"]
    assert [d["timing_method"] for d in notes] == ["cast_dim", "cast_dim"]
    casts = result.diagnostics[0]["family_walk"]["casts"]
    assert [(c["start_ms"], c["tail"], c["occupancy_id"] is not None) for c in casts] == [
        (2350, False, True), (2450, True, False), (3150, False, True)]
    # Without dims the old rule stamps note 1 at the raise after the next version arrived.
    assert used(infer(cards, values, raised=raised))[1] == ("CH0230_01", 3400)


def test_hina_song_ends_when_her_card_leaves_without_a_use():
    # hlRVktpP7mc 7:48.4: the Final Song's card leaves 1.2 s after its raise
    # (no use found); the next Hina card is the opening, not a Final Song.
    cards = SONG_CARDS + [HINA[3]] * 6 + ["D"] * 7 + [HINA[0]] * 15 + ["E"] * 5
    raised = SONG_RAISED | {28, 43, 44}
    values = [8] * 3 + [2] * 40 + [8] + [2] * 17
    result = infer(cards, values, raised=raised, dims=SONG_DIMS)
    assert used(result) == [("CH0230", 600), ("CH0230_01", 2400), ("CH0230_02", 3200), ("CH0230", 8800)]
    history = result.diagnostics[0]["stateful_families"]["hina_dress"]
    # The second song's note card also leaves unplayed (to E): that ends it too.
    assert [(h["video_time_ms"], h["outcome"]) for h in history if not h["in_place"]] == [
        (6600, "left_without_use"), (11000, "left_without_use")]
    assert {h["conflict"] for h in history} == {None}


def test_hina_card_shuffled_out_by_her_timer_is_not_a_use():
    # 10.5 s after note 2 the stance ends and the Final Song leaves the hand,
    # even though it was raised just before.
    cards = SONG_CARDS + [HINA[3]] * 41 + ["D"] * 6
    raised = SONG_RAISED | {67, 68}
    result = infer(cards, [8] * 3 + [2] * 72, raised=raised, dims=SONG_DIMS)
    assert used(result) == [("CH0230", 600), ("CH0230_01", 2400), ("CH0230_02", 3200)]
    leave = next(d for d in result.diagnostics[0]["transitions"] if d["incoming_card_id"] == "D")
    assert (leave["reason"], leave["use"]) == ("state_expired", None)
    assert result.diagnostics[0]["stateful_families"]["hina_dress"][-1]["outcome"] == "state_expired"
    # Holding a card to target slows the battle: under a 3.5 s hold the same
    # departure is 6.9 s of game time after note 2, so it is the Final Song.
    held = infer(cards, [8] * 3 + [2] * 72, raised=raised, dims=SONG_DIMS + [(9000, 12500)])
    assert used(held)[-1] == ("CH0230_03", 13600)


def test_hina_note_cannot_claim_a_spend_in_place():
    # hlRVktpP7mc 7:41.27: a lone gauge misread drops the cost while note 1
    # is raised. Notes are free, so the spend is refused; the note still
    # comes from its cast dim.
    cards = SONG_CARDS + [HINA[3]] * 6 + ["D"] * 6
    values = [8] * 3 + [2] * 9 + [1] * 28
    result = infer(cards, values, raised=SONG_RAISED | {32, 33}, dims=SONG_DIMS)
    assert used(result) == [("CH0230", 600), ("CH0230_01", 2400), ("CH0230_02", 3200), ("CH0230_03", 6600)]
    guard = result.diagnostics[0]["family_walk"]["guard"]
    assert [(g["video_time_ms"], g["variant"], g["kind"]) for g in guard] == [(2400, "note1", "in_place_claim_rejected")]
    note = next(use for use in result.uses if use.skill_card_id.endswith("_01"))
    assert note.cost_evidence is False


def test_free_final_song_does_not_take_the_played_cards_spend():
    # hlRVktpP7mc 8:04.93: Hina's queued Final Song is raised at NY Fuuka's
    # spend; Fuuka's raise is seen one sample late. The free card cannot pay.
    rows = [observation(i, 120000 - i * 200, card, raised=i in SONG_RAISED | {36, 45}, second="B" if i < 38 else "E")
            for i, card in enumerate(SONG_CARDS + [HINA[3]] * 18 + ["D"] * 4)]
    rows[37].raid.skills[1].box_xyxy = (100, 70, 180, 170)  # B raised one sample late
    values = [8] * 3 + [2] * 34 + [0] * 13
    points = [inference.ResolvedCostPoint(row.frame_index, row.video_time_ms, row.video_time_ms,
                                          value, None, value, "gauge", "ok", True)
              for row, value in zip(rows, values)]
    result = inference._infer_team_detailed(
        rows, 1, 1, inference.SkillCardUseInferenceConfig(), points,
        dims=[DimSpan(start, end, 80., 40.) for start, end in SONG_DIMS])
    assert ("B", 7400) in used(result)
    assert ("CH0230_03", 9000) in used(result)
    spend = next(d for d in result.diagnostics[0]["deductions"] if d["after"]["video_time_ms"] == 7400)
    assert spend["free_only_transition_ids"] and spend["reason"] == "unique_late_position_match"


def test_rio_copy_of_toki_mod_uses_up_one_mod_use():
    rio, base, mod = P + "CH0158", P + "CH0187", P + "CH0187Mod"
    # Toki base, then three Mod uses: own, Rio's copy, own. The next Toki card is base again.
    cards = ([base] * 4 + [mod] * 4 + ["D"] * 4 + [rio] * 4 + [mod] * 4 + ["E"] * 4
             + [mod] * 4 + ["F"] * 4 + [base] * 4 + ["G"] * 4)
    raised = {2, 6, 14, 18, 26, 34}
    copies = range(16, 20)
    result = infer(cards, [None] * len(cards), raised=raised, copies=copies)
    labels = [card for card, _ in used(result)]
    assert labels == ["CH0187", "CH0187Mod", "CH0158", "CH0187Mod", "CH0187Mod", "CH0187"]
    history = result.diagnostics[0]["stateful_families"]["toki"]
    assert [h["copy"] for h in history] == [False, False, True, False, False]


def test_kisaki_stretches_follow_base_and_cost_nothing():
    base, stretch = P + "CH0356", P + "CH0356_01"
    # Base paid 2 and left; two stretches raised and left with the cost flat
    # (the second misread as base throughout); base again, paid.
    cards = ([base] * 5 + ["D"] * 4 + [stretch] * 5 + ["E"] * 4
             + [base] * 5 + ["F"] * 4 + [base] * 5 + ["G"] * 4)
    values = [8] * 5 + [6] * 27 + [4] * 4
    result = infer(cards, values, raised={3, 4, 12, 13, 21, 22, 30, 31})
    assert [card for card, _ in used(result)] == ["CH0356", "CH0356_01", "CH0356_01", "CH0356"]
    history = result.diagnostics[0]["stateful_families"]["kisaki_swimsuit"]
    assert {h["conflict"] for h in history} == {None}


def test_kisaki_missed_stretch_does_not_mislabel_the_next_base():
    base, stretch = P + "CH0356", P + "CH0356_01"
    # The first stretch leaves unraised (no use). The next base pays 2 while the
    # count still expects a stretch: the spend resynchronises it.
    cards = ([base] * 5 + ["D"] * 4 + [stretch] * 5 + ["E"] * 4
             + [stretch] * 5 + ["F"] * 4 + [base] * 5 + ["G"] * 4)
    values = [8] * 5 + [6] * 27 + [4] * 4
    result = infer(cards, values, raised={3, 4, 21, 22, 30, 31})
    assert [card for card, _ in used(result)] == ["CH0356", "CH0356_01", "CH0356"]
    history = result.diagnostics[0]["stateful_families"]["kisaki_swimsuit"]
    assert history[-1]["conflict"] == "cost_resync_from_stretch"


def test_ibuki_first_ex_redraws_as_shells_and_bloom_converts_in_hand():
    start, shells, bloom = (P + "CH0347" + suffix for suffix in ("", "_01", "_02"))
    # Start raised, redrawn in place as shells (0 cost); shells paid 3 and left.
    # Later shells turns into bloom in hand, unraised; then bloom, misread as
    # shells while held, pays 3 and leaves.
    cards = [start] * 5 + [shells] * 5 + ["D"] * 4 + [shells] * 4 + [bloom] * 3 + [shells] * 3 + ["E"] * 4
    values = [8] * 10 + [5] * 14 + [2] * 4
    result = infer(cards, values, raised={2, 3, 8, 9, 22, 23})
    assert [card for card, _ in used(result)] == ["CH0347", "CH0347_01", "CH0347_02"]
    history = result.diagnostics[0]["stateful_families"]["ibuki_swimsuit"]
    assert [h["outcome"] for h in history] == ["first_ex", "ex", "state_converted", "ex"]


@pytest.fixture(scope="module")
def catalog():
    return StatefulCardCatalog.load()


def test_bundled_catalog_maps_every_variant_card(catalog):
    family, variant = catalog.lookup("Skill_Portrait_CH0334_01")
    assert (family.name, variant) == ("aris_armed", "L1")
    assert catalog.lookup("Skill_Portrait_CH0187Mod")[1] == "mod"
    assert catalog.lookup("Skill_Portrait_CH0230_03")[1] == "final"
    assert catalog.lookup("Skill_Portrait_CH0173") is None


def test_restricted_catalog_only_knows_named_families(catalog):
    small = catalog.restricted(["toki"])
    assert small.lookup("Skill_Portrait_CH0187") is not None
    assert small.lookup("Skill_Portrait_CH0334") is None
    with pytest.raises(ValueError):
        catalog.restricted(["nobody"])


def _payload():
    from importlib.resources import files
    import json
    return json.loads(files("kronos_analyzer").joinpath("data/stateful_cards.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("break_it", [
    lambda p: p["families"]["toki"]["on_use"]["mod"][0].update(next="nowhere"),
    lambda p: p["families"]["toki"]["on_use"].pop("mod"),
    lambda p: p["families"]["toki"].update(initial="nowhere"),
    lambda p: p["families"]["rio"]["variants"]["base"].update(card_id="Skill_Portrait_CH0187"),
    lambda p: p["families"]["ibuki_swimsuit"]["enter_on"].update(state="nowhere"),
])
def test_invalid_config_fails_at_load(break_it):
    payload = copy.deepcopy(_payload())
    break_it(payload)
    with pytest.raises((ValueError, KeyError)):
        StatefulCardCatalog.from_dict(payload)


def test_aris_levels_come_from_counting_in_place_uses(catalog):
    state = FamilyState(catalog.families["aris_armed"])
    used = [state.apply(in_place=True, video_time_ms=1)[0], state.apply(in_place=True, video_time_ms=2)[0],
            state.apply(in_place=False, video_time_ms=3)[0]]
    assert used == ["L0", "L1", "L2"]
    assert state.variant == "L0"


def test_aris_cannot_redraw_at_full_battery(catalog):
    state = FamilyState(catalog.families["aris_armed"], variant="L2")
    used, conflict = state.apply(in_place=True, video_time_ms=1)
    assert (used, state.variant) == ("L2", "L2")
    assert conflict == "in_place_use_not_allowed_at_L2"


def test_hina_notes_advance_and_final_leaves(catalog):
    state = FamilyState(catalog.families["hina_dress"])
    used = [state.apply(in_place=True, video_time_ms=t)[0] for t in range(3)]
    used.append(state.apply(in_place=False, video_time_ms=3)[0])
    assert used == ["base", "note1", "note2", "final"]
    assert state.variant == "base"


def test_hina_leaving_mid_song_resynchronises_on_final(catalog):
    state = FamilyState(catalog.families["hina_dress"], variant="note1")
    used, conflict = state.apply(in_place=False, video_time_ms=1)
    assert (used, conflict, state.variant) == ("final", "resync_from_note1", "base")


def test_toki_mod_lasts_three_uses_including_copies(catalog):
    state = FamilyState(catalog.families["toki"])
    assert state.apply(in_place=True, video_time_ms=0)[0] == "base"  # gear redraw
    assert state.apply(in_place=False, video_time_ms=1)[0] == "mod"
    assert state.apply(in_place=False, video_time_ms=2, copy=True)[0] == "mod"
    assert state.apply(in_place=False, video_time_ms=3)[0] == "mod"
    assert state.variant == "base"


def test_kisaki_counts_two_stretches_including_copies(catalog):
    state = FamilyState(catalog.families["kisaki_swimsuit"])
    assert state.apply(in_place=False, video_time_ms=0, paid=True)[0] == "base"
    assert state.apply(in_place=False, video_time_ms=1, copy=True)[0] == "stretch"
    assert state.apply(in_place=False, video_time_ms=2, paid=False)[0] == "stretch"
    assert state.variant == "base"


def test_kisaki_free_use_at_base_means_the_base_use_was_missed(catalog):
    state = FamilyState(catalog.families["kisaki_swimsuit"])
    assert state.apply(in_place=False, video_time_ms=0, paid=False) == ("stretch", "cost_resync_from_base")
    assert state.apply(in_place=False, video_time_ms=1)[0] == "stretch"
    assert state.variant == "base"


def test_kisaki_spend_on_a_clearly_seen_stretch_is_flagged_not_resynced(catalog):
    state = FamilyState(catalog.families["kisaki_swimsuit"], variant="stretch")
    used, conflict = state.apply(in_place=False, video_time_ms=0, paid=True, votes={"stretch": 4})
    assert (used, conflict) == ("stretch", "cost_mismatch_at_stretch")


def test_cost_check_never_moves_families_without_a_free_alternative(catalog):
    state = FamilyState(catalog.families["toki"], variant="mod", remaining=3)
    assert state.apply(in_place=False, video_time_ms=0, paid=False) == ("mod", "cost_mismatch_at_mod")
    assert (state.variant, state.remaining) == ("mod", 2)


def test_ibuki_bloom_is_entered_by_conversion_and_is_permanent(catalog):
    state = FamilyState(catalog.families["ibuki_swimsuit"])
    assert state.apply(in_place=True, video_time_ms=0)[0] == "start"
    assert state.apply(in_place=False, video_time_ms=1)[0] == "shells"
    assert not state.convert("shells", 2)
    assert state.convert("bloom", 3)
    assert state.history[-1]["outcome"] == "state_converted"
    assert state.apply(in_place=False, video_time_ms=4)[0] == "bloom"
    assert not state.convert("bloom", 5)
    assert state.variant == "bloom"
