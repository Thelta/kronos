from pathlib import Path
import threading
import zipfile

import duckdb
import pytest

from kronos_analyzer.season_export_bundle import write_export_bundle, read_snapshot, render_report
from kronos_analyzer.roster_review.export import snapshot_review
from kronos_analyzer.roster_review.schema import connect
from kronos_analyzer.roster_review.join import load_join
from kronos_analyzer.roster_review.web import ReviewData, render_index


def test_bundle_uses_stable_team_keys_and_preserves_float_and_null(tmp_path):
    database = tmp_path / "season.duckdb"
    with duckdb.connect(str(database)) as c:
        c.execute("CREATE TABLE season_metadata AS SELECT 'S87' AS season, 3 AS schema_version")
        c.execute("CREATE TABLE teams (youtube_video_id VARCHAR, start_frame BIGINT, end_frame BIGINT, "
                  "sequence_id VARCHAR, source_team_index INTEGER, started_video_time_ms BIGINT, note VARCHAR)")
        c.execute("INSERT INTO teams VALUES ('video', 10, 20, 'main', 1, 2345, '<script>bad</script>'), "
                  "('video', 30, 40, 'showcase', 2, 4000, '')")
        c.execute("CREATE TABLE team_members (youtube_video_id VARCHAR,start_frame BIGINT,end_frame BIGINT, "
                  "sid VARCHAR,slot_index INTEGER,canonical_name VARCHAR,level INTEGER,star INTEGER,slot_source VARCHAR)")
        c.execute("INSERT INTO team_members VALUES ('video',10,20,'10001',1,'A',NULL,21,'thumbnail'),"
                  "('video',30,40,'20001',5,'B',90,NULL,'form')")
        c.execute("CREATE TABLE timeline_ticks AS SELECT 3.125::DOUBLE AS cost, NULL::DOUBLE AS groggy, NULL::JSON AS extras")
        c.execute("CREATE TABLE export_exclusions (reason VARCHAR)")
    archive = write_export_bundle(database, tmp_path / "out.zip")
    with zipfile.ZipFile(archive) as z:
        names = z.namelist()
        report = z.read("report.html").decode()
        assert "<script>bad</script>" not in report
        assert "&lt;script&gt;bad&lt;/script&gt;" in report
        assert 'watch?v=video&amp;t=2' in report
        # The database ships as-is; no table is converted to Parquet, JSON or CSV.
        assert "season.duckdb" in names
        assert not any(n.endswith((".parquet", ".json", ".csv")) for n in names)
        z.extractall(tmp_path / "unpacked")
    with duckdb.connect(str(tmp_path / "unpacked" / "season.duckdb"), read_only=True) as c:
        assert c.execute("SELECT sid FROM team_members ORDER BY sid").fetchall() == [("10001",), ("20001",)]
        assert c.execute("SELECT cost, groggy, extras FROM timeline_ticks").fetchall() == [(3.125, None, None)]
        assert c.execute("SELECT count(*) FROM export_exclusions").fetchone() == (0,)


def test_bundle_failure_preserves_previous_archive(tmp_path, monkeypatch):
    database = tmp_path / "season.duckdb"
    with duckdb.connect(str(database)) as c:
        c.execute("CREATE TABLE teams (x INTEGER)")
    output = tmp_path / "out.zip"
    output.write_bytes(b"previous")
    monkeypatch.setattr("kronos_analyzer.season_export_bundle.render_report",
                        lambda *_: (_ for _ in ()).throw(RuntimeError("failed")))
    with pytest.raises(RuntimeError):
        write_export_bundle(database, output)
    assert output.read_bytes() == b"previous"


def test_review_snapshot_is_independent_and_has_views(tmp_path):
    original, copied = tmp_path / "original.duckdb", tmp_path / "copy.duckdb"
    connection = connect(original)
    try:
        snapshot_review(connection, copied)
        with duckdb.connect(str(copied), read_only=True) as copy:
            assert copy.execute("SELECT count(*) FROM truth_export").fetchone() == (0,)
        connection.execute("INSERT INTO review_run VALUES (nextval('review_run_id_seq'),now(),'v','x','x','{}')")
        with duckdb.connect(str(copied), read_only=True) as copy:
            assert copy.execute("SELECT count(*) FROM review_run").fetchone() == (0,)
        data = ReviewData(original, load_join(), connection, threading.Lock())
        assert 'action="/export"' in render_index(data)
    finally:
        connection.close()


def test_review_snapshot_accepts_read_only_source(tmp_path):
    original, copied = tmp_path / "original.duckdb", tmp_path / "copy.duckdb"
    connect(original).close()
    with duckdb.connect(str(original), read_only=True) as source:
        snapshot_review(source, copied)
    with duckdb.connect(str(copied), read_only=True) as snapshot:
        assert snapshot.execute("SELECT count(*) FROM truth_export").fetchone() == (0,)


def test_student_name_lookup_has_timeout_and_packaged_fallback(monkeypatch):
    from kronos_analyzer import student_names
    monkeypatch.setattr(student_names, "_cached_student_names", None)
    def unavailable(request, *, timeout):
        assert timeout == 5
        raise TimeoutError("offline")
    monkeypatch.setattr(student_names.urllib.request, "urlopen", unavailable)
    assert student_names.load_student_names()


def test_export_progress_controls_are_rendered(tmp_path):
    database = tmp_path / "review.duckdb"
    connection = connect(database)
    try:
        page = render_index(ReviewData(database, load_join(), connection, threading.Lock()))
        assert 'id="export-progress"' in page
        assert "fetch('/export-status'" in page
        assert "Export failed:" in page
    finally:
        connection.close()
