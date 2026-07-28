from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kronos_analyzer.season_database import SeasonVideoInput, build_season_database  # noqa: E402
from kronos_analyzer.cli import build_parser  # noqa: E402


def make_artifact(directory: str, name: str, ranking: int, *, raw_name: str | None = None) -> Path:
    import duckdb
    path = Path(directory) / name
    connection = duckdb.connect(str(path))
    try:
        connection.execute("CREATE TABLE analysis_run (schema_version INTEGER, source_video_path VARCHAR, analysis_fps INTEGER, raid_boss VARCHAR, raid_timer_max_ms BIGINT)")
        connection.execute("INSERT INTO analysis_run VALUES (9, 'sample.mp4', 5, 'Decagrammaton: Binah', 180000)")
        connection.execute("CREATE TABLE skill_detections (frame_index BIGINT, detection_index INTEGER, box_x1 FLOAT, box_y1 FLOAT, box_x2 FLOAT, box_y2 FLOAT, yolo_confidence FLOAT, class_id INTEGER, class_name VARCHAR, empty_probability FLOAT, empty_flag BOOLEAN, skill_card_id VARCHAR, character_id VARCHAR, similarity FLOAT, similarity_margin FLOAT, selected BOOLEAN, x_slot INTEGER, rejection_reason VARCHAR, raised_flag BOOLEAN, raised_offset_ratio FLOAT)")
        connection.execute("CREATE TABLE frame_events (frame_index BIGINT, video_time_ms BIGINT, scene VARCHAR, combined_text VARCHAR, scene_payload_json VARCHAR, frame_brightness FLOAT, brightness_state VARCHAR, brightness_darkened_triggered BOOLEAN, brightness_recovery_triggered BOOLEAN)")
        connection.execute("CREATE TABLE raid_timer_resolutions (frame_index BIGINT, resolved_timer_text VARCHAR, attempt_index INTEGER, team_index INTEGER, validation_status VARCHAR, resolution_method VARCHAR, reset_status VARCHAR)")
        connection.execute("CREATE TABLE raid_team_segments (attempt_index INTEGER, team_index INTEGER, transition_kind VARCHAR)")
        connection.execute("INSERT INTO raid_team_segments VALUES (1, 1, 'initial')")
        if raw_name is not None:
            connection.execute("INSERT INTO frame_events VALUES (0, 0, 'character_select', '', ?, NULL, NULL, false, false)", [json.dumps({"students": [{"slot_index": 1, "name": "Hoshino", "raw_name": raw_name, "level": "90", "star_yellow": "5", "star_blue": None}]})])
        connection.execute("INSERT INTO frame_events VALUES (1, 100, 'raid', '', ?, NULL, NULL, false, false)", [json.dumps({"boss_remaining_hp": 1000, "boss_total_hp": 1000, "timer": "00:50.000", "cost": 1})])
        connection.execute("INSERT INTO raid_timer_resolutions VALUES (1, '00:50.000', 1, 1, 'valid', 'observed_primary', 'none')")
        connection.execute("INSERT INTO frame_events VALUES (2, 200, 'result', '', ?, NULL, NULL, false, false)", [json.dumps({"outcome": "victory", "ranking_point": ranking, "battle_time_ms": 1000})])
    finally:
        connection.close()
    return path


class SeasonDatabaseTests(unittest.TestCase):
    def test_cli_uses_builder_default_output(self) -> None:
        args = build_parser().parse_args([
            "build-season-db", "--season", "S87", "--youtube-analysis", "video-id", "video.duckdb",
        ])
        self.assertIsNone(args.output)
        self.assertEqual(args.youtube_analysis, [["video-id", "video.duckdb"]])

    def test_create_multiple_videos_and_skip_existing_identity(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            first = make_artifact(directory, "one.duckdb", 1)
            second = make_artifact(directory, "two.duckdb", 2)
            output = Path(directory) / "S87.duckdb"
            result = build_season_database("S87", [SeasonVideoInput("one", first), SeasonVideoInput("two", second)], output_path=output)
            self.assertEqual(result.imported_video_ids, ("one", "two"))
            again = build_season_database("S87", [SeasonVideoInput("one", first)], output_path=output)
            self.assertEqual(again.skipped_video_ids, ("one",))
            import duckdb
            connection = duckdb.connect(str(output), read_only=True)
            self.assertEqual(connection.execute("SELECT count(*) FROM videos").fetchone()[0], 2)
            self.assertEqual(connection.execute("SELECT count(*) FROM attempts").fetchone()[0], 2)
            self.assertEqual(connection.execute("SELECT count(*) FROM skill_card_uses").fetchone()[0], 0)
            connection.close()

    def test_preserves_raw_and_canonical_student_names(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            artifact = make_artifact(directory, "roster.duckdb", 1, raw_name="Hoshimo")
            output = Path(directory) / "S87.duckdb"
            build_season_database("S87", [SeasonVideoInput("roster", artifact)], output_path=output)
            import duckdb
            connection = duckdb.connect(str(output), read_only=True)
            self.assertEqual(connection.execute("SELECT raw_name, canonical_name FROM team_members").fetchone(), ("Hoshimo", "Hoshino"))
            connection.close()

    def test_invalid_new_input_rolls_back_batch(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            first = make_artifact(directory, "one.duckdb", 1)
            output = Path(directory) / "S87.duckdb"
            with self.assertRaises(FileNotFoundError):
                build_season_database("S87", [SeasonVideoInput("one", first), SeasonVideoInput("bad", Path(directory) / "missing.duckdb")], output_path=output)
            self.assertFalse(output.exists())

    def test_existing_database_rolls_back_an_invalid_batch(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            first = make_artifact(directory, "one.duckdb", 1)
            second = make_artifact(directory, "two.duckdb", 2)
            output = Path(directory) / "S87.duckdb"
            build_season_database("S87", [SeasonVideoInput("one", first)], output_path=output)
            with self.assertRaises(FileNotFoundError):
                build_season_database("S87", [SeasonVideoInput("two", second), SeasonVideoInput("bad", Path(directory) / "missing.duckdb")], output_path=output)
            import duckdb
            connection = duckdb.connect(str(output), read_only=True)
            self.assertEqual(connection.execute("SELECT youtube_video_id FROM videos ORDER BY youtube_video_id").fetchall(), [("one",)])
            connection.close()

    def test_rejects_existing_season_and_schema_mismatches(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            artifact = make_artifact(directory, "one.duckdb", 1)
            output = Path(directory) / "S87.duckdb"
            build_season_database("S87", [SeasonVideoInput("one", artifact)], output_path=output)
            with self.assertRaisesRegex(ValueError, "not 'S88'"):
                build_season_database("S88", [], output_path=output)
            import duckdb
            connection = duckdb.connect(str(output))
            connection.execute("UPDATE season_metadata SET schema_version=999")
            connection.close()
            with self.assertRaisesRegex(ValueError, "unsupported schema version"):
                build_season_database("S87", [], output_path=output)

    def test_persists_direct_youtube_event_positions(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            artifact = make_artifact(directory, "timed.duckdb", 7)
            output = Path(directory) / "S87.duckdb"
            build_season_database("S87", [SeasonVideoInput("timed", artifact)], output_path=output)
            import duckdb
            connection = duckdb.connect(str(output), read_only=True)
            for table in (
                "videos", "attempts", "teams", "team_members", "raid_phases",
                "timeline_ticks", "skill_card_uses",
            ):
                columns = {row[1] for row in connection.execute(f"PRAGMA table_info('{table}')").fetchall()}
                self.assertIn("youtube_video_id", columns)
                self.assertNotIn("platform", columns)
            video_columns = {row[1] for row in connection.execute("PRAGMA table_info('videos')").fetchall()}
            self.assertNotIn("source_time_offset_ms", video_columns)
            self.assertEqual(
                connection.execute(
                    """
                    SELECT started_frame_index, ended_frame_index, started_video_time_ms, ended_video_time_ms,
                           result_frame_index, result_video_time_ms
                    FROM attempts
                    """
                ).fetchone(),
                (1, 2, 100, 200, 2, 200),
            )
            self.assertEqual(
                connection.execute(
                    """
                    SELECT started_frame_index, ended_frame_index, started_video_time_ms, ended_video_time_ms,
                           result_frame_index, result_video_time_ms
                    FROM teams
                    """
                ).fetchone(),
                (1, 1, 100, 100, 2, 200),
            )
            self.assertEqual(
                connection.execute(
                    """
                    SELECT started_frame_index, ended_frame_index, started_video_time_ms, ended_video_time_ms
                    FROM raid_phases
                    """
                ).fetchone(),
                (1, 1, 100, 100),
            )
            self.assertEqual(
                connection.execute(
                    "SELECT frame_index, video_time_ms, normalized_remaining_hp, hp_evidence_status FROM timeline_ticks"
                ).fetchone(),
                (1, 100, 1000, "accepted_primary"),
            )
            connection.close()

    def test_skill_use_schema_is_empty_and_lean(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            artifact = make_artifact(directory, "zero.duckdb", 1)
            output = Path(directory) / "S87.duckdb"
            build_season_database("S87", [SeasonVideoInput("zero", artifact)], output_path=output)
            import duckdb
            connection = duckdb.connect(str(output), read_only=True)
            self.assertEqual(connection.execute("SELECT video_time_ms FROM timeline_ticks").fetchone(), (100,))
            columns = {row[1] for row in connection.execute("PRAGMA table_info('skill_card_uses')").fetchall()}
            self.assertTrue({
                "frame_index", "video_time_ms", "raid_timer_text", "raid_timer_ms", "x_slot",
                "skill_card_id", "character_id", "cost_before", "cost_after", "inferred_use_cost",
                "evidence_start_frame_index", "evidence_start_video_time_ms",
                "evidence_end_frame_index", "evidence_end_video_time_ms", "evidence_status",
            }.issubset(columns))
            self.assertNotIn("evidence_flags_json", columns)
            self.assertNotIn("platform", columns)
            self.assertEqual(connection.execute("SELECT count(*) FROM skill_card_uses").fetchone(), (0,))
            connection.close()

    def test_rejects_negative_persisted_time(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            artifact = make_artifact(directory, "timed.duckdb", 1)
            import duckdb
            connection = duckdb.connect(str(artifact))
            connection.execute("UPDATE frame_events SET video_time_ms = -1 WHERE frame_index = 1")
            connection.close()
            with self.assertRaisesRegex(ValueError, "Persisted video_time_ms must not be negative"):
                build_season_database(
                    "S87", [SeasonVideoInput("timed", artifact)], output_path=Path(directory) / "negative-time.duckdb",
                )

    def test_rejects_early_v1_layout_missing_timing_columns(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            artifact = make_artifact(directory, "one.duckdb", 1)
            output = Path(directory) / "S87.duckdb"
            build_season_database("S87", [SeasonVideoInput("one", artifact)], output_path=output)
            import duckdb
            connection = duckdb.connect(str(output))
            connection.execute("ALTER TABLE attempts DROP COLUMN result_video_time_ms")
            connection.close()
            with self.assertRaisesRegex(ValueError, "declares schema v2 but is missing required v2 columns: attempts.result_video_time_ms"):
                build_season_database("S87", [], output_path=output)


if __name__ == "__main__":
    unittest.main()
