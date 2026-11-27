"""Targeted tests for the nine-state star field.

Each case is one where a wrong implementation still produces a plausible store:
an encoding that sorts out of progression order looks fine until someone orders
by it, a yellow-first collapse of ``l1_roster`` invents a one-directional colour
bias out of a signal that simply reports both halves of the badge, and a star
change recorded as ``confirmed`` hides the exact disagreement the field exists
to collect.
"""

from __future__ import annotations

import duckdb
import pytest

from kronos_analyzer.roster_review.schema import DDL, VIEWS
from kronos_analyzer.roster_review.stars import (
    STAR_STATES,
    decode,
    encode,
    from_description,
    from_l1_roster,
    from_thumbnail,
)
from kronos_analyzer.roster_review.truth import (
    TruthMember,
    current_truth,
    resolve_status,
    write_truth,
)
from kronos_analyzer.roster_review.web import (
    StarProposal,
    _star_pairs,
    _star_proposals,
    _star_select,
    _thumbnail_team,
)


def test_nine_states_in_progression_order():
    assert [state.label for state in STAR_STATES] == [
        "yellow 1", "yellow 2", "yellow 3", "yellow 4", "yellow 5",
        "blue 1", "blue 2", "blue 3", "blue 4",
    ]
    codes = [state.code for state in STAR_STATES]
    # The whole reason for the encoding: sorting the column sorts the
    # progression, so an ORDER BY needs no lookup table.
    assert codes == sorted(codes)


def test_codes_round_trip_and_never_collide_with_not_recorded():
    for state in STAR_STATES:
        assert decode(state.code) == state
    # NULL, blank and 0 all have to stay outside the value space, or "nobody
    # recorded a star" becomes indistinguishable from a real reading.
    assert decode(None) is None
    assert decode("") is None
    assert decode(0) is None
    assert 0 not in {state.code for state in STAR_STATES}


def test_encoding_rejects_states_the_game_does_not_have():
    # Blue stops at 4: the fifth advancement is what turns yellow five into
    # blue one. A blue 5 is a misread, and storing it would put a tenth state
    # in a nine-state column.
    assert encode("blue", 5) is None
    assert encode("yellow", 6) is None
    assert encode("green", 2) is None
    assert encode("blue", "3") == 23     # signals report strings


def test_l1_roster_collapse_prefers_blue():
    # l1_roster sets BOTH fields on an advanced student. Reading yellow first
    # reports every blue student as "yellow 5", which is where the corpus's
    # apparent one-directional disagreement with thumbnail came from.
    assert from_l1_roster({"star_yellow": "5", "star_blue": "2"}) == 22
    assert from_l1_roster({"star_yellow": "4"}) == 14
    assert from_l1_roster({"star_blue": "1"}) == 21
    assert from_l1_roster({}) is None


def test_thumbnail_collapse_is_direct():
    assert from_thumbnail({"star_value": 2, "star_color": "blue"}) == 22
    assert from_thumbnail({"star_value": 5, "star_color": "yellow"}) == 15
    assert from_thumbnail({"star_value": None, "star_color": "blue"}) is None


def test_description_collapse_reads_weapon_as_blue():
    # The weapon star is the blue count; it is what makes the description's
    # bare `star` colourable at all.
    assert from_description({"star": 5, "weapon_star": 2}) == (22, True)
    assert from_description({"weapon_star": 1}) == (21, True)
    assert from_description({"star": 3}) == (13, True)
    # Uploaders often omit the weapon, so a bare 5 may be any blue.
    assert from_description({"star": 5}) == (15, False)
    # The parser flags this combination; proposing either half picks a side.
    assert from_description({"star": 3, "weapon_star": 2}) == (None, False)
    assert from_description({"star": 5, "weapon_star": 5}) == (None, False)
    assert from_description({}) == (None, False)


def _rows(sid: str, evidence: str) -> list[dict]:
    return [{"sid": sid, "evidence_json": evidence}]


def test_description_star_prefills_last_and_only_when_certain():
    certain = _star_proposals(
        {"description": _rows("10053", '{"star":5,"weapon_star":3}')},
        verdict=None)["10053"]
    assert (certain.prefill, certain.prefill_source) == (23, "description")

    bare_five = _star_proposals(
        {"description": _rows("10053", '{"star":5}')}, verdict=None)["10053"]
    assert bare_five.prefill is None
    # Still offered, marked as unsure.
    assert [alt["x"] for alt in bare_five.alternatives()] == ["desc: yellow 5?"]

    footage_wins = _star_proposals(
        {"thumbnail": _rows("10053", '{"star_value":2,"star_color":"blue"}'),
         "description": _rows("10053", '{"star":5,"weapon_star":3}')},
        verdict=None)["10053"]
    assert (footage_wins.prefill, footage_wins.prefill_source) == (22, "thumbnail")
    assert [alt["v"] for alt in footage_wins.alternatives()] == [23]


def test_description_agreeing_with_l1_does_not_add_a_second_button():
    proposal = _star_proposals(
        {"thumbnail": _rows("10053", '{"star_value":4,"star_color":"yellow"}'),
         "l1_roster": _rows("10053", '{"star_yellow":"5","star_blue":"2"}'),
         "description": _rows("10053", '{"star":5,"weapon_star":2}')},
        verdict=None)["10053"]
    assert [alt["x"] for alt in proposal.alternatives()] == ["l1: blue 2"]


def test_video_scoped_description_supplies_stars_only_for_named_students():
    proposals = _star_proposals(
        {"thumbnail": _rows("10053", '{"star_value":null,"star_color":null}')},
        verdict=None,
        video_description=[
            {"sid": "10053", "evidence_json": '{"star":4}'},
            {"sid": "99999", "evidence_json": '{"star":4}'},
        ])
    assert proposals["10053"].prefill == 14
    assert "99999" not in proposals


def test_description_ingest_carries_weapon_star(tmp_path):
    import sqlite3

    from kronos_analyzer.roster_review.signals import _load_description_teams

    path = tmp_path / "desc.sqlite3"
    connection = sqlite3.connect(path)
    connection.executescript(
        "CREATE TABLE description_parses (id INTEGER, video_id TEXT, error TEXT);"
        "CREATE TABLE description_teams (id INTEGER, parse_id INTEGER, "
        "team_index INTEGER, header TEXT);"
        "CREATE TABLE description_team_members (team_id INTEGER, slot_index INTEGER, "
        "student_id INTEGER, student_en_name TEXT, student_jp_name TEXT, level INTEGER, "
        "star INTEGER, weapon_star INTEGER, explicit_slot INTEGER, raw_line TEXT);"
        "INSERT INTO description_parses VALUES (1, 'v', NULL);"
        "INSERT INTO description_teams VALUES (7, 1, 0, 'A');"
        "INSERT INTO description_team_members VALUES "
        "(7, 1, 10053, 'x', NULL, 90, 5, 3, 0, 'x UE50');")
    connection.commit()
    connection.close()

    member = _load_description_teams(path)["v"][0]["members"][0]
    assert (member["star"], member["weapon_star"]) == (5, 3)


def test_thumbnail_team_uses_team_index_not_row():
    # Two teams side by side share row 0. Joining on the row boxed the first
    # team for both segments.
    members = [{"evidence_json":
                '{"team_index":1,"row_index":0,"column_index":1}'}]
    assert _thumbnail_team(members) == 1


def test_star_pairs_drops_junk_without_losing_the_roster():
    # These arrive alongside a verdict. A malformed one must cost the reviewer
    # nothing, so it is dropped rather than raised on.
    assert _star_pairs(["10053:15", "10064:22"]) == {"10053": 15, "10064": 22}
    assert _star_pairs(["10053:99", "garbage", ":15", "10053:0"]) == {}


def test_l1_star_is_a_button_that_carries_its_selectable_value():
    rendered = _star_select(
        "10053",
        StarProposal(
            sid="10053", prefill=15, thumbnail=15, l1_roster=22,
            l1_raw="yellow=5 blue=2"),
    )

    assert '<button type="button" class="star-alt" data-star="22"' in rendered
    assert '>l1: blue 2</button>' in rendered
    assert 'Click to select this value.' in rendered


def test_l1_star_prefills_only_when_thumbnail_has_no_reading():
    l1_only = _star_proposals(
        {
            "thumbnail": [{"sid": "10053", "evidence_json":
                           '{"star_value":null,"star_color":null}'}],
            "l1_roster": [{"sid": "10053", "evidence_json":
                           '{"star_yellow":"5","star_blue":"2"}'}],
        },
        verdict=None,
    )
    assert l1_only["10053"].prefill == 22

    with_thumbnail = _star_proposals(
        {
            "thumbnail": [{"sid": "10053", "evidence_json":
                           '{"star_value":4,"star_color":"yellow"}'}],
            "l1_roster": [{"sid": "10053", "evidence_json":
                           '{"star_yellow":"5","star_blue":"2"}'}],
        },
        verdict=None,
    )
    assert with_thumbnail["10053"].prefill == 14


def test_star_only_change_is_corrected_and_an_accepted_prefill_is_not():
    sids = ["10000", "10001"]
    assert resolve_status(sids, sids, {"10000": 15}, {"10000": 15}) == "confirmed"
    assert resolve_status(sids, sids, {"10000": 15}, {"10000": 22}) == "corrected"
    # Clearing a proposed star is a decision too, not an omission.
    assert resolve_status(sids, sids, {"10000": 15}, {}) == "corrected"
    # A star left behind for a student who was removed is a dead entry, not a
    # correction -- comparison is over the roster actually saved.
    assert resolve_status(sids, sids, {"10009": 15}, {}) == "confirmed"
    # Callers that never pass stars keep the old behaviour exactly.
    assert resolve_status(sids, sids) == "confirmed"


@pytest.fixture()
def store():
    connection = duckdb.connect(":memory:")
    connection.execute(DDL)
    connection.execute(VIEWS)
    connection.execute(
        "INSERT INTO video VALUES ('v', 'a.duckdb', NULL, 'boss', NULL, 1)")
    connection.execute(
        "INSERT INTO segment (video_id, start_frame, end_frame, first_seen_run, "
        "last_seen_run) VALUES ('v', 0, 100, 1, 1)")
    yield connection
    connection.close()


def test_stars_round_trip_through_the_store(store):
    write_truth(
        store, video_id="v", start_frame=0, end_frame=100, status="confirmed",
        members=[TruthMember("10000", slot_index=1, star=21),
                 TruthMember("10001", slot_index=2, star=15),
                 # Not recorded stays NULL, distinct from every real state.
                 TruthMember("10002", slot_index=3, star=None)])
    verdict = current_truth(store, "v")[(0, 100)]
    assert [(m.sid, m.star) for m in verdict.members] == [
        ("10000", 21), ("10001", 15), ("10002", None)]
    assert [decode(m.star) and decode(m.star).label for m in verdict.members] == [
        "blue 1", "yellow 5", None]
    # truth_export is the L3 read path; the star has to survive it.
    assert store.execute(
        "SELECT sid, star FROM truth_export ORDER BY slot_index").fetchall() == [
        ("10000", 21), ("10001", 15), ("10002", None)]
