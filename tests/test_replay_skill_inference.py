from pathlib import Path
import importlib.util
import json

import duckdb

SPEC = importlib.util.spec_from_file_location("replay_skill_inference", Path(__file__).parents[1] / "tools/replay_skill_inference.py")
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def make_database(path, uses):
    path.parent.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(str(path)) as db:
        db.execute("CREATE TABLE teams(team_id VARCHAR,video_id VARCHAR,start_frame BIGINT,end_frame BIGINT)")
        db.execute("INSERT INTO teams VALUES ('team','video',0,100)")
        db.execute("CREATE TABLE skill_card_uses(team_id VARCHAR,frame_index BIGINT,video_time_ms BIGINT,skill_card_id VARCHAR)")
        db.executemany("INSERT INTO skill_card_uses VALUES ('team',?,?,?)", uses)


def test_comparison_reports_shifts_identity_changes_and_unmatched_uses(tmp_path):
    baseline = tmp_path / "baseline/season.duckdb"
    output = tmp_path / "comparison/season.duckdb"
    make_database(baseline, [(1,1000,"A"),(2,2000,"B"),(3,3000,"C"),(4,4000,"D")])
    make_database(output, [(1,1200,"A"),(2,2200,"X"),(4,4200,"D"),(5,5000,"E")])
    # An equal-length unmatched pair bounded by matching identities is an
    # identity-change candidate; remaining unmatched events stay added/removed.
    before = baseline.read_bytes()
    MODULE.compare(baseline,output,{"video"})
    report = json.loads((output.parent / "comparison.json").read_text())
    assert report["summary"]["baseline_teams"] == report["summary"]["new_teams"] == 1
    assert report["summary"]["timing_shifts"] == 2
    assert report["summary"]["removed"] == 1
    assert report["summary"]["added"] == 1
    assert report["summary"]["identity_changes"] == 1
    assert baseline.read_bytes() == before
    assert (output.parent / "comparison.md").is_file()


def test_comparison_classifies_close_one_for_one_identity_change(tmp_path):
    baseline = tmp_path / "baseline/season.duckdb"
    output = tmp_path / "comparison/season.duckdb"
    make_database(baseline,[(1,1000,"A")])
    make_database(output,[(1,1200,"B")])
    MODULE.compare(baseline,output,{"video"})
    report = json.loads((output.parent / "comparison.json").read_text())
    assert report["summary"]["identity_changes"] == 1
    assert report["summary"]["added"] == report["summary"]["removed"] == 0


def test_time_proximity_disambiguates_repeated_card_cycles():
    old = [{"skill_card_id":card,"video_time_ms":time} for card,time in [("A",1000),("B",2000),("A",7000),("B",8000)]]
    new = [{"skill_card_id":card,"video_time_ms":time} for card,time in [("A",7200),("B",8200)]]
    alignment = MODULE.align_uses(old,new)
    assert [kind for kind,_,_ in alignment] == ["removed","removed","matched","matched"]
    assert alignment[2][1]["video_time_ms"] == 7000
