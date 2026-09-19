import importlib.util
from pathlib import Path

import duckdb
import pytest

SCRIPT_PATH = Path(__file__).parents[1] / "tools" / "generate_raid_graph.py"
SPEC = importlib.util.spec_from_file_location("generate_raid_graph", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)
GraphGenerationError = MODULE.GraphGenerationError
generate_graph = MODULE.generate_graph


def _make_database(path: Path, video_ids: tuple[str, ...] = ("raid_01",)) -> None:
    connection = duckdb.connect(str(path))
    connection.execute(
        """CREATE TABLE season_metadata (
            season VARCHAR, schema_version INTEGER, raid_boss VARCHAR,
            raid_timer_max_ms BIGINT
        )"""
    )
    connection.execute(
        "INSERT INTO season_metadata VALUES ('S1', 2, 'Decagrammaton: Binah', 180000)"
    )
    connection.execute(
        """
        CREATE TABLE timeline_ticks (
            youtube_video_id VARCHAR,
            timer_ms BIGINT,
            frame_index BIGINT,
            attempt_index INTEGER,
            team_index INTEGER,
            normalized_remaining_hp BIGINT,
            cost INTEGER,
            hp_evidence_status VARCHAR,
            timer_text VARCHAR
        )
        """
    )
    for index, video_id in enumerate(video_ids):
        connection.execute(
            "INSERT INTO timeline_ticks VALUES (?, ?, ?, 1, 1, ?, ?, ?, ?)",
            [video_id, 120000 - index * 1000, index * 12, 50000000 - index, index, "accepted_primary", "02:00.000"],
        )
    connection.close()


def test_generate_graph_uses_only_video_and_writes_standalone_html(tmp_path: Path) -> None:
    database = tmp_path / "season.duckdb"
    output = tmp_path / "graph.html"
    _make_database(database, ("raid_01", "raid_02"))

    result_path, video_id, row_count = generate_graph(database, output, "raid_02")

    document = result_path.read_text(encoding="utf-8")
    assert video_id == "raid_02"
    assert row_count == 1
    assert document.startswith("<!doctype html>")
    assert "raid_02 — remaining HP and cost" in document
    assert "raid_01 — remaining HP and cost" not in document
    assert "__CHART_CONFIG__" not in document
    assert "__CHART_DATA__" not in document


def test_generate_graph_chooses_the_only_video_and_defaults_output(tmp_path: Path) -> None:
    database = tmp_path / "RAID_01.duckdb"
    _make_database(database)

    output, video_id, row_count = generate_graph(database)

    assert output == tmp_path / "RAID_01.hp-cost.html"
    assert output.is_file()
    assert video_id == "raid_01"
    assert row_count == 1


def test_generate_graph_requires_video_id_when_database_has_multiple(tmp_path: Path) -> None:
    database = tmp_path / "season.duckdb"
    _make_database(database, ("raid_01", "raid_02"))

    with pytest.raises(GraphGenerationError, match="--video-id.*raid_01, raid_02"):
        generate_graph(database)


def test_reviewed_v3_graph_keeps_float_cost_and_provenance(tmp_path: Path) -> None:
    database = tmp_path / "reviewed.duckdb"
    _make_database(database)
    with duckdb.connect(str(database)) as connection:
        connection.execute("UPDATE season_metadata SET schema_version=3")
        connection.execute("ALTER TABLE timeline_ticks RENAME attempt_index TO source_attempt_index")
        connection.execute("ALTER TABLE timeline_ticks RENAME team_index TO source_team_index")
        connection.execute("ALTER TABLE timeline_ticks RENAME cost TO resolved_cost")
        connection.execute("ALTER TABLE timeline_ticks ALTER resolved_cost TYPE DOUBLE")
        connection.execute("ALTER TABLE timeline_ticks ADD raw_gauge_cost DOUBLE")
        connection.execute("ALTER TABLE timeline_ticks ADD cost_source VARCHAR")
        connection.execute("ALTER TABLE timeline_ticks ADD cost_correction_reason VARCHAR")
        connection.execute("ALTER TABLE timeline_ticks ADD raw_badge_cost DOUBLE")
        connection.execute("ALTER TABLE timeline_ticks ADD sequence_id VARCHAR")
        connection.execute("UPDATE timeline_ticks SET resolved_cost=3.125,raw_gauge_cost=-4.4,"
                           "cost_source='temporal_repair',cost_correction_reason='flash',raw_badge_cost=3,"
                           "sequence_id='showcase'")
    output, _, count = generate_graph(database)
    document = output.read_text(encoding="utf-8")
    assert count == 1
    assert '3.125' in document and 'temporal_repair' in document and 'showcase' in document
