from __future__ import annotations

import json
import importlib.util
from pathlib import Path
import sqlite3
import sys
import zipfile

import duckdb
import pyarrow.parquet as pq
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_season_database import make_artifact  # noqa: E402

from kronos_analyzer.analysis_reader import aggregate_video_attempts  # noqa: E402
from kronos_analyzer.roster_review.join import load_join  # noqa: E402
from kronos_analyzer.roster_review.schema import connect as connect_review  # noqa: E402
from kronos_analyzer.roster_review.truth import TruthMember, write_truth  # noqa: E402
from kronos_analyzer.season_database import SeasonVideoInput, build_season_database  # noqa: E402
from kronos_analyzer.season_export_bundle import write_export_bundle  # noqa: E402
GRAPH_SPEC = importlib.util.spec_from_file_location(
    "release_generate_raid_graph", Path(__file__).parents[1] / "tools" / "generate_raid_graph.py")
assert GRAPH_SPEC is not None and GRAPH_SPEC.loader is not None
GRAPH_MODULE = importlib.util.module_from_spec(GRAPH_SPEC)
GRAPH_SPEC.loader.exec_module(GRAPH_MODULE)
generate_graph = GRAPH_MODULE.generate_graph


def _season(label):
    """The plana calendar entry these tests build against (boss of make_artifact)."""
    from kronos_analyzer.season_calendar import CalendarSeason
    return CalendarSeason(region="JP", date="20000101", label=label, boss="Decagrammaton: Binah", internal="Binah")


def _reviewed_release(tmp_path: Path, *, title: str = "39,123,123",
                      later_result_rankings: tuple[int | None, ...] = (),
                      score_decision: tuple[str, int | None] | None = None) -> Path:
    artifact = make_artifact(str(tmp_path), "analysis.duckdb", 39_123_123)
    if later_result_rankings:
        with duckdb.connect(str(artifact)) as connection:
            for frame, ranking in enumerate(later_result_rankings, 3):
                connection.execute(
                    "INSERT INTO frame_events VALUES (?, ?, 'result', '', ?, NULL, NULL, false, false)",
                    [frame, frame * 100, json.dumps({"outcome": "victory", "ranking_point": ranking,
                                                     "battle_time_ms": 1000})])
    team = aggregate_video_attempts(artifact)[0].team_segments[0]
    review_path = tmp_path / "review.duckdb"
    review = connect_review(review_path)
    review.execute("INSERT INTO review_run VALUES (1,now(),'test','hash','corpus','{}')")
    review.execute("INSERT INTO video VALUES ('video', ?, NULL, 'Decagrammaton: Binah', NULL, 1)", [str(artifact)])
    review.execute(
        "INSERT INTO segment (video_id,start_frame,end_frame,start_ms,end_ms,first_seen_run,last_seen_run,attempt_seen,team_seen) "
        "VALUES ('video',?,?,?,?,1,1,1,1)",
        [team.started_at_frame_index, team.ended_at_frame_index, 100, 100],
    )
    write_truth(review, video_id="video", start_frame=team.started_at_frame_index,
                end_frame=team.ended_at_frame_index, status="confirmed",
                members=[TruthMember("10000", 1, 90, 15, "thumbnail")])
    if score_decision is not None:
        from kronos_analyzer.roster_review.score_decision import set_score_decision
        set_score_decision(review, video_id="video", source=score_decision[0], score=score_decision[1])
    review.close()

    discovery = tmp_path / "discovery.sqlite3"
    with sqlite3.connect(discovery) as connection:
        connection.execute("CREATE TABLE videos(video_id,title,description,channel_id,channel_title)")
        connection.execute("INSERT INTO videos VALUES ('video',?,'description','UC1','Channel')", [title])

    join_path = tmp_path / "join.json"
    join_path.write_text(json.dumps({
        "students": {"10000": {"jp": "ã‚¢ãƒ«", "en": "Aru", "dev": "Aru", "path": "aru", "role": "striker"}},
        "portraits": {},
    }), encoding="utf-8")
    output = tmp_path / "S89" / "season.duckdb"
    build_season_database(
        "S89", [SeasonVideoInput("video", artifact)], output_path=output,
        review_store=review_path, student_join=load_join(portraits_path=join_path),
        discovery_path=discovery, calendar_season=_season("S89"),
    )
    return output


def test_release_has_exact_tables_and_joinable_per_video_timeline(tmp_path: Path) -> None:
    output = _reviewed_release(tmp_path)
    with duckdb.connect(str(output), read_only=True) as connection:
        assert {row[0] for row in connection.execute("SHOW TABLES").fetchall()} == {
            "seasons", "videos", "teams", "team_members",
        }
        expected_columns = {
            "seasons": ["season_id", "season", "label", "boss", "schema_version", "created_at", "exported_at",
                                "battle_timer_max_ms", "review_schema_version",
],
            "videos": ["video_id", "source", "season_id", "channel_id", "channel_name", "description", "score", "title"],
            "teams": ["team_id", "video_id", "start_frame", "end_frame", "start_video_time_ms",
                      "end_video_time_ms", "sequence_id", "sequence_order", "attempt_type", "outcome",
                      "battle_time_ms", "entry_hp", "exit_hp", "total_hp", "damage"],
            "team_members": ["team_id", "slot", "sid", "level", "build", "assist", "mulligan"],
        }
        for table, columns in expected_columns.items():
            assert [row[0] for row in connection.execute(f"DESCRIBE {table}").fetchall()] == columns
        types = {(table, row[0]): row[1] for table in ("videos", "teams", "team_members")
                 for row in connection.execute(f"DESCRIBE {table}").fetchall()}
        assert types["teams", "team_id"] == types["team_members", "team_id"] == "UINTEGER"
        assert (types["team_members", "slot"], types["team_members", "sid"], types["team_members", "level"]) == (
            "UTINYINT", "INTEGER", "UTINYINT")
        assert types["team_members", "build"].startswith("ENUM")
        assert (types["team_members", "assist"], types["team_members", "mulligan"]) == ("BOOLEAN", "UTINYINT")
        assert types["videos", "source"] == "ENUM('youtube')"
        assert connection.execute("SELECT source::VARCHAR FROM videos").fetchall() == [("youtube",)]
        # The reviewed slot is 1-based inside kronos and 0-based in the release; star code 15 is yellow 5.
        # assist and mulligan have no source yet, so they are unknown rather than false/0.
        assert connection.execute("SELECT slot, sid, level, build::VARCHAR, assist, mulligan FROM team_members").fetchall() == [
            (0, 10000, 90, "five", None, None)]
    # One skill-use file per published video.
    assert sorted(p.name for p in (output.parent / "skill_card_uses" / "youtube").iterdir()) == ["video.parquet"]
    uses = pq.read_table(output.parent / "skill_card_uses" / "youtube" / "video.parquet")
    assert uses.column_names == ["team_id", "frame_index", "video_time_ms", "sid", "skill_card",
                                 "rio_copy", "auto", "dim_start_video_time_ms", "dim_end_video_time_ms",
                                 "cost_reduction"]
    assert (str(uses.schema.field("team_id").type), str(uses.schema.field("sid").type),
            str(uses.schema.field("skill_card").type)) == ("uint32", "int32", "string")
    with duckdb.connect(str(output), read_only=True) as connection:
        assert connection.execute("SELECT season_id, season, label, schema_version FROM seasons").fetchall() == [
            (1, "JP/20000101", "S89", 6)]
        assert connection.execute("SELECT season_id FROM videos").fetchall() == [(1,)]
        team_id = connection.execute("SELECT team_id FROM teams").fetchone()[0]
        assert connection.execute("SELECT score,title FROM videos").fetchone() == (39_123_123, "39,123,123")
    timeline = pq.read_table(output.parent / "timelines" / "youtube" / "video.parquet")
    assert timeline.column_names == [
        "team_id", "frame_index", "video_time_ms", "battle_timer_ms",
        "normalized_hp", "resolved_cost", "hp_evidence", "groggy", "extras",
    ]
    assert team_id == 1 and str(timeline.schema.field("team_id").type) == "uint32"
    assert timeline.column("team_id").to_pylist() == [team_id]
    assert timeline.column("groggy").to_pylist() == [None]
    assert timeline.column("extras").to_pylist() == [None]
    from kronos_analyzer.skill_card_use_inference import SKILL_USE_ALGORITHM_VERSION
    evidence = json.loads((output.parent / "skill-inference" / "youtube" / "video.json").read_text(encoding="utf-8"))
    assert evidence["algorithm_version"] == SKILL_USE_ALGORITHM_VERSION
    assert evidence["video_id"] == "video"
    assert {team["team_id"] for team in evidence["teams"]} == {team_id}
    assert all("transitions" in team and "deductions" in team for team in evidence["teams"])
    graph, video_id, row_count = generate_graph(output)
    assert graph.is_file()
    assert (video_id, row_count) == ("video", 1)


def test_score_uses_result_episode_vote_not_its_last_frame(tmp_path: Path) -> None:
    # The last result frame is a fade-out partial read; the episode vote is the full score.
    output = _reviewed_release(tmp_path, later_result_rankings=(39_123_123, 39_123_123, 39))
    with duckdb.connect(str(output), read_only=True) as connection:
        assert connection.execute("SELECT score FROM videos").fetchone() == (39_123_123,)
    validation = json.loads((output.parent / "validation.json").read_text(encoding="utf-8"))
    assert not any(row["code"] == "score_conflict" for row in validation["warnings"])
    assert validation["score_evidence"][0]["observed_results"] == [{
        "sequence_id": "attempt:1", "attempt_type": "main",
        "frame_index": 5, "video_time_ms": 500, "score": 39_123_123}]


def test_reviewer_score_decision_replaces_a_conflict(tmp_path: Path) -> None:
    output = _reviewed_release(tmp_path, title="40,000,000", score_decision=("result", 39_123_123))
    with duckdb.connect(str(output), read_only=True) as connection:
        assert connection.execute("SELECT score FROM videos").fetchone() == (39_123_123,)
    validation = json.loads((output.parent / "validation.json").read_text(encoding="utf-8"))
    codes = [row["code"] for row in validation["warnings"]]
    # The conflict stays on record next to the decision that settled it.
    assert "score_conflict" in codes and "score_decided" in codes
    evidence = validation["score_evidence"][0]
    assert evidence["published_score"] == 39_123_123
    assert evidence["decision"] == {"source": "result", "score": 39_123_123, "note": ""}


def test_no_score_decision_and_auto_undo(tmp_path: Path) -> None:
    (tmp_path / "none").mkdir()
    (tmp_path / "auto").mkdir()
    output = _reviewed_release(tmp_path / "none", score_decision=("none", None))
    with duckdb.connect(str(output), read_only=True) as connection:
        assert connection.execute("SELECT score FROM videos").fetchone() == (None,)
    output = _reviewed_release(tmp_path / "auto", score_decision=("auto", None))
    with duckdb.connect(str(output), read_only=True) as connection:
        assert connection.execute("SELECT score FROM videos").fetchone() == (39_123_123,)


def test_score_conflict_is_null_and_visible_outside_database(tmp_path: Path) -> None:
    output = _reviewed_release(tmp_path, title="40,000,000")
    with duckdb.connect(str(output), read_only=True) as connection:
        assert connection.execute("SELECT score FROM videos").fetchone() == (None,)
    validation = json.loads((output.parent / "validation.json").read_text(encoding="utf-8"))
    assert any(row["code"] == "score_conflict" for row in validation["warnings"])
    assert validation["score_evidence"] == [{
        "video_id": "video", "title": "40,000,000", "title_score": 40_000_000,
        "observed_results": [{"sequence_id": "attempt:1", "attempt_type": "main",
                              "frame_index": 2, "video_time_ms": 200, "score": 39_123_123}],
        "published_score": None,
        "decision": None,
        "comparison_policy": "full title score must agree with every observed main result; showcase results excluded; a reviewer score decision overrides",
    }]
    archive = write_export_bundle(output, tmp_path / "release.zip")
    with zipfile.ZipFile(archive) as bundle:
        assert "JP/20000101/skill_card_uses/youtube/video.parquet" in bundle.namelist()
        assert "JP/20000101/season.duckdb" in bundle.namelist()
        assert not any(n.startswith("JP/20000101/tables/") for n in bundle.namelist())
        assert "JP/20000101/timelines/youtube/video.parquet" in bundle.namelist()
        assert "JP/20000101/skill-inference/youtube/video.json" in bundle.namelist()
        assert "score_conflict" in bundle.read("JP/20000101/report.html").decode("utf-8")


def test_failed_republication_restores_existing_database_and_sidecars(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    output = _reviewed_release(tmp_path)
    before = {
        "database": output.read_bytes(),
        "validation": (output.parent / "validation.json").read_bytes(),
        "timeline": (output.parent / "timelines" / "youtube" / "video.parquet").read_bytes(),
        "skill": (output.parent / "skill-inference" / "youtube" / "video.json").read_bytes(),
        "uses": (output.parent / "skill_card_uses" / "youtube" / "video.parquet").read_bytes(),
    }
    from kronos_analyzer import reviewed_export
    real_replace = reviewed_export.os.replace

    def fail_database_publication(source, destination):
        if Path(destination) == output and Path(source).suffix == ".duckdb":
            raise OSError("publication failed")
        return real_replace(source, destination)

    monkeypatch.setattr(reviewed_export.os, "replace", fail_database_publication)
    with pytest.raises(OSError, match="publication failed"):
        build_season_database(
            "S89", [SeasonVideoInput("video", tmp_path / "analysis.duckdb")], output_path=output,
            review_store=tmp_path / "review.duckdb", calendar_season=_season("S89"),
            student_join=load_join(portraits_path=tmp_path / "join.json"),
            discovery_path=tmp_path / "discovery.sqlite3",
        )
    assert output.read_bytes() == before["database"]
    assert (output.parent / "validation.json").read_bytes() == before["validation"]
    assert (output.parent / "timelines" / "youtube" / "video.parquet").read_bytes() == before["timeline"]
    assert (output.parent / "skill-inference" / "youtube" / "video.json").read_bytes() == before["skill"]
    assert (output.parent / "skill_card_uses" / "youtube" / "video.parquet").read_bytes() == before["uses"]


@pytest.mark.parametrize("failure_target", ["skill-inference", "timelines", "validation.json",
                                            "skill_card_uses"])
def test_sidecar_publication_failure_restores_all_evidence(tmp_path, monkeypatch, failure_target):
    output = _reviewed_release(tmp_path)
    paths = [output, output.parent / "validation.json", output.parent / "skill_card_uses/youtube/video.parquet",
             output.parent / "timelines/youtube/video.parquet", output.parent / "skill-inference/youtube/video.json"]
    before = {path: path.read_bytes() for path in paths}
    from kronos_analyzer import reviewed_export
    real_replace = reviewed_export.os.replace
    failed = False

    def fail_once(source, destination):
        nonlocal failed
        if Path(destination).name == failure_target and not failed:
            failed = True
            raise OSError("sidecar publication failed")
        return real_replace(source, destination)

    monkeypatch.setattr(reviewed_export.os, "replace", fail_once)
    with pytest.raises(OSError, match="sidecar publication failed"):
        build_season_database(
            "S89", [SeasonVideoInput("video", tmp_path / "analysis.duckdb")], output_path=output,
            review_store=tmp_path / "review.duckdb", calendar_season=_season("S89"), student_join=load_join(portraits_path=tmp_path / "join.json"),
            discovery_path=tmp_path / "discovery.sqlite3",
        )
    assert all(path.read_bytes() == content for path, content in before.items())
    assert not list(output.parent.glob(".*backup"))
