import importlib.util
from pathlib import Path

import duckdb

_spec = importlib.util.spec_from_file_location(
    "score_skill_uses", Path(__file__).resolve().parents[1] / "tools" / "score_skill_uses.py")
sc = importlib.util.module_from_spec(_spec)
import sys
sys.modules["score_skill_uses"] = sc
_spec.loader.exec_module(sc)


def make_db(path, teams, uses, current=False, flat=False):
    """``current``: v5 layout (integer team_id; unprefixed skill_card in one
    skill_card_uses/youtube/<video_id>.parquet per video beside the database, or the
    earlier flat skill_card_uses/<video_id>.parquet with ``flat``); else a table with
    prefixed skill_card_id + character_id."""
    con = duckdb.connect(str(path))
    key = "uinteger" if current else "varchar"
    con.execute(f"create table teams(team_id {key}, video_id varchar, start_frame bigint, end_frame bigint)")
    if not current:
        con.execute("create table skill_card_uses(team_id varchar, frame_index bigint, video_time_ms bigint, "
                    "skill_card_id varchar, character_id varchar)")
    for t in teams:
        con.execute("insert into teams values (?,?,?,?)", t)
    for tid, ms, card in uses:
        if not current:
            con.execute("insert into skill_card_uses values (?,?,?,?,?)",
                        [tid, ms // 33, ms, "Skill_Portrait_" + card, "Skill_Portrait_" + card])
    if current:
        folder = Path(path).parent / "skill_card_uses" / ("" if flat else "youtube")
        folder.mkdir(parents=True, exist_ok=True)
        con.execute("create temp table u(team_id uinteger, frame_index bigint, video_time_ms bigint, "
                    "sid integer, skill_card varchar)")
        for tid, ms, card in uses:
            con.execute("insert into u values (?,?,?,?,?)", [tid, ms // 33, ms, None, card])
        for (video,) in con.execute("select distinct video_id from teams").fetchall():
            target = (folder / f"{video}.parquet").as_posix()
            con.execute(f"copy (select u.* from u join teams t using (team_id) where t.video_id = '{video}') "
                        f"to '{target}' (format parquet)")
    con.close()


def U(ms, c="A"):
    return sc.Use(0, ms, c)


def test_team_matching_by_overlap_not_id_or_order():
    truth = [sc.Team("a", "v", 0, 1000, 0), sc.Team("b", "v", 2000, 3000, 1)]
    cand = [sc.Team("z1", "v", 2100, 3050, 0), sc.Team("z2", "v", 50, 950, 1), sc.Team("z3", "v", 5000, 6000, 2)]
    pairs, unt, unc = sc.match_teams(truth, cand)
    assert [(t.team_id, c.team_id) for t, c, _ in pairs] == [("a", "z2"), ("b", "z1")]
    assert unt == [] and [c.team_id for c in unc] == ["z3"]


def test_low_iou_not_matched():
    pairs, unt, unc = sc.match_teams([sc.Team("a", "v", 0, 1000)], [sc.Team("b", "v", 600, 1600)])
    assert not pairs and len(unt) == 1 and len(unc) == 1


def test_one_to_one_with_tolerance():
    pairs, missed, extra = sc.match_uses([U(1000), U(1300)], [U(1200), U(5000), U(1000, "B")], 400)
    assert len(pairs) == 1 and pairs[0][0].time_ms == 1300 and pairs[0][2] == 100
    assert [m.time_ms for m in missed] == [1000]
    assert {e.time_ms for e in extra} == {5000, 1000}


def test_near_miss_classification():
    pairs, missed, extra = sc.match_uses([U(1000), U(9000)], [U(2500), U(20000)], 400)
    assert not pairs
    nm = sc.near_misses(missed, extra)
    assert len(nm) == 1 and nm[0][2] == 1500


def test_family_regex_and_end_to_end(tmp_path):
    teams_t = [("t1", "v", 0, 1000), ("t2", "v", 2000, 3000)]
    uses_t = [("t1", 1000, "CH01"), ("t1", 5000, "CH02_01"), ("t2", 9000, "CH03")]
    teams_c = [("x9", "v", 100, 1100), ("x8", "v", 2000, 2900)]
    uses_c = [("x9", 1100, "CH01"), ("x9", 5100, "CH02"), ("x8", 9000, "CH03"), ("x8", 12000, "CH04")]
    tp, cp = tmp_path / "t.duckdb", tmp_path / "c.duckdb"
    make_db(tp, teams_t, uses_t)
    make_db(cp, teams_c, uses_c)
    res = sc.score_candidate(sc.load_export(tp), sc.load_export(cp), 400, 0.5, r"_0\d$", set())["v"]
    assert (res["truth"], res["candidate"], res["matched"]) == (3, 4, 2)
    assert res["missed"] == 1 and res["extra"] == 2
    assert res["family"]["matched"] == 3
    assert res["median_abs_dt_ms"] == 50


def test_scores_across_old_and_current_layouts(tmp_path):
    tp, cp = tmp_path / "t.duckdb", tmp_path / "c.duckdb"
    make_db(tp, [("t1", "v", 0, 1000)], [("t1", 1000, "CH01"), ("t1", 5000, "CH02_01")])
    make_db(cp, [(7, "v", 0, 1000)], [(7, 1000, "CH01"), (7, 5000, "CH02_01")], current=True)
    truth, candidate = sc.load_export(tp), sc.load_export(cp)
    assert [u.card for u in truth["v"][0].uses] == [u.card for u in candidate["v"][0].uses] == ["CH01", "CH02_01"]
    res = sc.score_candidate(truth, candidate, 400, 0.5, None, set())["v"]
    assert (res["truth"], res["candidate"], res["matched"]) == (2, 2, 2)


def test_current_layout_without_its_uses_folder_is_an_error(tmp_path):
    path = tmp_path / "c.duckdb"
    make_db(path, [(7, "v", 0, 1000)], [(7, 1000, "CH01")], current=True)
    import shutil
    shutil.rmtree(tmp_path / "skill_card_uses")
    import pytest
    with pytest.raises(FileNotFoundError):
        sc.load_export(path)


def test_current_layout_reads_uses_across_per_video_files(tmp_path):
    path = tmp_path / "c.duckdb"
    make_db(path, [(7, "v1", 0, 1000), (8, "v2", 0, 1000)], [(7, 1000, "CH01"), (8, 2000, "CH02")], current=True)
    assert sorted(p.name for p in (tmp_path / "skill_card_uses" / "youtube").iterdir()) == ["v1.parquet", "v2.parquet"]
    videos = sc.load_export(path)
    assert [u.card for u in videos["v1"][0].uses] == ["CH01"] and [u.card for u in videos["v2"][0].uses] == ["CH02"]


def test_flat_earlier_v5_baseline_scores_against_a_per_source_candidate(tmp_path):
    (tmp_path / "t").mkdir()
    (tmp_path / "c").mkdir()
    tp, cp = tmp_path / "t" / "season.duckdb", tmp_path / "c" / "season.duckdb"
    make_db(tp, [(1, "v", 0, 1000)], [(1, 1000, "CH01")], current=True, flat=True)
    make_db(cp, [(7, "v", 0, 1000)], [(7, 1000, "CH01")], current=True)
    assert (tmp_path / "t" / "skill_card_uses" / "v.parquet").is_file()
    assert (tmp_path / "c" / "skill_card_uses" / "youtube" / "v.parquet").is_file()
    res = sc.score_candidate(sc.load_export(tp), sc.load_export(cp), 400, 0.5, None, set())["v"]
    assert (res["truth"], res["candidate"], res["matched"]) == (1, 1, 1)
