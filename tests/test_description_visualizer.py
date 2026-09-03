from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path

import pytest

from kronos_analyzer.cli import main
from kronos_analyzer.description_parser.visualizer import (
    load_visualization_data,
    write_season_visualization,
    write_trace_visualization,
)


def _database(path: Path) -> None:
    result = {
        "status": "present",
        "teams": [
            {
                "team_index": 1,
                "header": "Team <one>",
                "members": [
                    {
                        "sid": "10015",
                        "student": "Aris & Alice",
                        "slot_index": 1,
                        "level": 90,
                        "star": 5,
                        "weapon_star": 3,
                        "equipment_levels": [10, 10, 10],
                        "affection": ["50"],
                        "bonus_stats": ["ATK25"],
                        "skill_levels": "MMMM",
                        "explicit_slot": True,
                        "raw_line": "Aris <script>",
                        "issues": [],
                    }
                ],
                "penalties": [],
            }
        ],
        "warnings": ["review > source"],
    }
    trace = {
        "parser": "line_hybrid_v3",
        "model": "test-model",
        "line_count": 2,
        "request_count": 1,
        "line_classification": {
            "parsed": {
                "lines": [
                    {
                        "line_id": "L0001",
                        "label": "team_begin",
                        "team_hint": 1,
                        "reason": "header",
                    }
                ]
            },
            "raw_response": {
                "request_id": "request-1",
                "provider": "openai",
                "model": "test-model",
                "elapsed_ms": 12,
                "prompt_chars": 100,
                "prompt_lines": 4,
                "text": "{}",
                "response": {
                    "choices": [{"finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14},
                },
            },
        },
        "grouped_teams": [
            {
                "team_index": 1,
                "header": "Team one",
                "header_line_id": "L0001",
                "member_groups": [{"line_ids": ["L0002"]}],
            }
        ],
        "team_parse_calls": [],
    }
    with sqlite3.connect(path) as connection:
        connection.executescript(
            """
            CREATE TABLE description_parser_runs (
              id INTEGER PRIMARY KEY, raid_season TEXT NOT NULL, status TEXT NOT NULL
            );
            CREATE TABLE description_parses (
              id INTEGER PRIMARY KEY, created_at TEXT NOT NULL, video_id TEXT NOT NULL,
              title TEXT NOT NULL, description TEXT NOT NULL, video_url TEXT NOT NULL,
              parse_status TEXT NOT NULL, error TEXT, result_json TEXT NOT NULL,
              trace_json TEXT NOT NULL
            );
            CREATE TABLE description_run_items (
              id INTEGER PRIMARY KEY, run_id INTEGER NOT NULL, ordinal INTEGER NOT NULL,
              video_id TEXT NOT NULL, status TEXT NOT NULL, parse_id INTEGER, error TEXT
            );
            """
        )
        connection.execute(
            "INSERT INTO description_parser_runs VALUES (1, 'S87', 'completed')"
        )
        connection.execute(
            "INSERT INTO description_parser_runs VALUES (2, 'S87', 'partial_failure')"
        )
        connection.execute(
            "INSERT INTO description_parses VALUES (1, '2026-01-01T00:00:00Z', 'video-1', ?, ?, ?, 'present', NULL, ?, ?)",
            (
                "Title <unsafe>",
                "Full description\nsecond line",
                "https://youtube.test/watch?v=video-1",
                json.dumps(result),
                json.dumps(trace),
            ),
        )
        connection.execute(
            "INSERT INTO description_parses VALUES (2, '2026-01-01T00:00:01Z', 'video-2', 'Empty', '', 'https://youtube.test/watch?v=video-2', 'not_present', NULL, ?, '{}')",
            (json.dumps({"status": "not_present", "teams": [], "warnings": []}),),
        )
        connection.executemany(
            "INSERT INTO description_run_items VALUES (?, 1, ?, ?, ?, ?, NULL)",
            [
                (1, 1, "video-1", "completed", 1),
                (2, 2, "video-2", "completed", 2),
            ],
        )
        connection.execute(
            "INSERT INTO description_run_items VALUES (3, 2, 1, 'video-3', 'failed', NULL, 'network failed')"
        )


def test_sqlite_visualizers_render_summary_and_trace_without_mutating_source(tmp_path: Path) -> None:
    database = tmp_path / "S87.sqlite3"
    teams_html = tmp_path / "teams.html"
    trace_html = tmp_path / "trace.html"
    _database(database)
    before = hashlib.sha256(database.read_bytes()).hexdigest()

    season = write_season_visualization(database, teams_html, run_id=1)
    trace = write_trace_visualization(database, trace_html, run_id=1)

    assert (season.records, trace.records) == (2, 2)
    summary_text = teams_html.read_text(encoding="utf-8")
    trace_text = trace_html.read_text(encoding="utf-8")
    assert "Aris &amp; Alice" in summary_text
    assert "Title &lt;unsafe&gt;" in summary_text
    assert "Aris <script>" not in summary_text
    assert "Aris &lt;script&gt;" in summary_text
    assert "bonus ATK25" in summary_text
    assert "bond 50" in summary_text
    assert "Full description\nsecond line" in summary_text
    assert "Line classification (1)" in trace_text
    assert "prompt_tokens=10" in trace_text
    assert "Grouped teams (1)" in trace_text
    assert hashlib.sha256(database.read_bytes()).hexdigest() == before


def test_visualizer_selects_latest_run_and_can_exclude_not_present(tmp_path: Path) -> None:
    database = tmp_path / "S87.sqlite3"
    _database(database)

    latest = load_visualization_data(database)
    filtered = load_visualization_data(database, run_id=1, exclude_not_present=True)

    assert (latest.run_id, latest.run_status) == (2, "partial_failure")
    assert latest.records[0][0]["video_id"] == "video-3"
    assert latest.records[0][0]["parse"]["status"] == "failed"
    assert latest.records[0][0]["parse"]["warnings"] == ["network failed"]
    assert [record[0]["video_id"] for record in filtered.records] == ["video-1"]


def test_visualizer_cli_defaults_and_machine_summary(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    database = tmp_path / "custom.sqlite3"
    output = tmp_path / "summary.html"
    _database(database)

    assert main(
        [
            "visualize-youtube-descriptions",
            "--raid-season",
            "s087",
            "--db-path",
            str(database),
            "--output",
            str(output),
            "--run-id",
            "1",
            "--exclude-not-present",
        ]
    ) == 0

    payload = json.loads(capsys.readouterr().out)
    assert payload == {
        "output": str(output),
        "run_id": 1,
        "raid_season": "S87",
        "records": 1,
    }
    assert output.is_file()


def test_visualizer_rejects_missing_schema_and_unknown_run(tmp_path: Path) -> None:
    invalid = tmp_path / "invalid.sqlite3"
    sqlite3.connect(invalid).close()
    with pytest.raises(ValueError, match="required schema"):
        load_visualization_data(invalid)

    database = tmp_path / "S87.sqlite3"
    _database(database)
    with pytest.raises(ValueError, match="run 99"):
        load_visualization_data(database, run_id=99)
    with pytest.raises(ValueError, match="positive"):
        load_visualization_data(database, run_id=0)
