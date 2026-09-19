from types import SimpleNamespace as NS
import sqlite3
import duckdb
from kronos_analyzer.export_metadata import add_video_metadata, load_discovery_metadata


def run_metadata(title, description, main_score=39123123, showcase_score=40000000, channel_id="UC123", channel_name="Example channel"):
    db = duckdb.connect()
    db.execute("CREATE TABLE video_channels(youtube_video_id VARCHAR, channel_id VARCHAR NOT NULL, channel_name VARCHAR NOT NULL)")
    db.execute("CREATE TABLE video_descriptions(video VARCHAR, description VARCHAR NOT NULL)")
    db.execute("CREATE TABLE title_scores(video VARCHAR, score BIGINT NOT NULL)")
    db.execute("CREATE TABLE observed_scores(video VARCHAR, sequence VARCHAR, frame BIGINT, time BIGINT, score BIGINT NOT NULL)")
    db.execute("CREATE TABLE export_warnings(video VARCHAR, field VARCHAR, message VARCHAR)")
    loaded = NS(observations=[NS(frame_index=f, video_time_ms=f*100, result=NS(ranking_point=score))
                              for f, score in [(10, main_score), (20, showcase_score)]])
    groups = {kind: [({"resolved_sequence_kind": kind}, None, NS(result_frame_index=frame), None)]
              for kind, frame in [("main", 10), ("showcase", 20)]}
    add_video_metadata(db, "v", {"v": (title, description, channel_id, channel_name)}, loaded, groups)
    return db


def test_exact_score_agreement_and_showcase_is_separate():
    with run_metadata("Torment 39,123,123", "original\nDescription") as db:
        assert db.execute("SELECT score FROM title_scores").fetchall() == [(39123123,)]
        assert db.execute("SELECT description FROM video_descriptions").fetchone()[0] == "original\nDescription"
        assert db.execute("SELECT sequence,score FROM observed_scores ORDER BY sequence").fetchall() == [("main",39123123),("showcase",40000000)]
        assert db.execute("SELECT count(*) FROM export_warnings").fetchone()[0] == 0


def test_showcase_agreement_does_not_hide_main_mismatch():
    with run_metadata("40,000,000", "description") as db:
        assert db.execute("SELECT field FROM export_warnings").fetchall() == [("score_mismatch",)]


def test_missing_metadata_warns_without_null_score_or_description():
    with run_metadata("39.12m", "", main_score=None) as db:
        assert db.execute("SELECT field FROM export_warnings ORDER BY field").fetchall() == [("description",),("observed_score",),("title_score",)]
        assert db.execute("SELECT count(*) FROM title_scores").fetchone()[0] == 0
        assert db.execute("SELECT count(*) FROM video_descriptions").fetchone()[0] == 0


def test_local_discovery_database(tmp_path):
    path = tmp_path / "discovery.sqlite3"
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE videos(video_id,title,description,channel_id,channel_title)")
        db.execute("INSERT INTO videos VALUES ('v','39,123,123','text','UC123','Example channel')")
    assert load_discovery_metadata(path) == {"v": ("39,123,123", "text", "UC123", "Example channel")}


def test_channel_metadata_reaches_json_and_report():
    import json
    from kronos_analyzer.season_export_bundle import dataset_json, render_report
    with run_metadata("39,123,123", "description", channel_name="A < B & C") as db:
        row = db.execute("SELECT * FROM video_channels").fetchone()
        assert row == ("v", "UC123", "A < B & C")
        tables = {"videos": [{"youtube_video_id": "v"}], "video_channels": [
            dict(zip(("youtube_video_id", "channel_id", "channel_name"), row))]}
        video = json.loads(dataset_json(tables))["videos"][0]
        assert video["channel_id"] == "UC123"
        assert video["channel_name"] == "A < B & C"
        assert "A &lt; B &amp; C" in render_report(tables)


def test_missing_channel_metadata_warns_without_null_entries():
    for channel_id, channel_name, expected in [("", "Name", "channel_id"), ("UC123", "", "channel_name")]:
        with run_metadata("39,123,123", "description", channel_id=channel_id, channel_name=channel_name) as db:
            assert db.execute("SELECT field FROM export_warnings").fetchall() == [(expected,)]
            assert db.execute("SELECT count(*) FROM video_channels").fetchone()[0] == 0
