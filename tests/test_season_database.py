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
from kronos_analyzer.roster_review.join import load_join  # noqa: E402
from kronos_analyzer.roster_review.schema import connect as connect_review  # noqa: E402
from kronos_analyzer.roster_review.truth import TruthMember, write_truth  # noqa: E402
from kronos_analyzer.roster_review.sequences import set_sequence_override  # noqa: E402
from kronos_analyzer.analysis_reader import aggregate_video_attempts  # noqa: E402
from kronos_analyzer.roster_review.video_status import set_video_status  # noqa: E402


def make_artifact(directory: str, name: str, ranking: int, *, raw_name: str | None = None) -> Path:
    import duckdb
    path = Path(directory) / name
    connection = duckdb.connect(str(path))
    try:
        connection.execute("CREATE TABLE analysis_run (schema_version INTEGER, source_video_path VARCHAR, analysis_fps INTEGER, raid_boss VARCHAR, raid_timer_max_ms BIGINT)")
        connection.execute("INSERT INTO analysis_run VALUES (12, 'sample.mp4', 5, 'Decagrammaton: Binah', 180000)")
        connection.execute("CREATE TABLE skill_detections (frame_index BIGINT, detection_index INTEGER, box_x1 FLOAT, box_y1 FLOAT, box_x2 FLOAT, box_y2 FLOAT, yolo_confidence FLOAT, class_id INTEGER, class_name VARCHAR, empty_probability FLOAT, empty_flag BOOLEAN, skill_card_id VARCHAR, character_id VARCHAR, similarity FLOAT, similarity_margin FLOAT, selected BOOLEAN, x_slot INTEGER, rejection_reason VARCHAR, raised_flag BOOLEAN, raised_offset_ratio FLOAT, native_state VARCHAR, state_probabilities FLOAT[], copy_probability FLOAT, copy_flag BOOLEAN)")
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


def make_three_team_artifact(directory: str) -> Path:
    path = make_artifact(directory, "three.duckdb", 1)
    import duckdb
    connection = duckdb.connect(str(path))
    try:
        connection.execute("DELETE FROM frame_events")
        connection.execute("DELETE FROM raid_timer_resolutions")
        connection.execute("DELETE FROM raid_team_segments")
        for team_index, (entry, exit_hp) in enumerate(((1000, 900), (900, 700), (900, 600)), start=1):
            start = team_index * 10
            connection.execute("INSERT INTO raid_team_segments VALUES (1, ?, ?)", [team_index, "initial" if team_index == 1 else "confirmed_timer_reset"])
            for offset, hp in enumerate((entry, exit_hp)):
                frame = start + offset
                timer = f"00:{50 - offset:02d}.000"
                connection.execute(
                    "INSERT INTO frame_events VALUES (?, ?, 'raid', '', ?, NULL, NULL, false, false)",
                    [frame, frame * 100, json.dumps({"boss_remaining_hp": hp, "boss_total_hp": 1000, "timer": timer, "cost": 1})],
                )
                connection.execute(
                    "INSERT INTO raid_timer_resolutions VALUES (?, ?, 1, ?, 'valid', 'observed_primary', ?)",
                    [frame, timer, team_index, "confirmed_start" if offset == 0 and team_index > 1 else "none"],
                )
            result_frame = start + 2
            connection.execute(
                "INSERT INTO frame_events VALUES (?, ?, 'result', '', ?, NULL, NULL, false, false)",
                [result_frame, result_frame * 100, json.dumps({"outcome": "defeat", "ranking_point": None, "battle_time_ms": 1000})],
            )
    finally:
        connection.close()
    return path



def _season(label):
    """The plana calendar entry these tests build against (boss of make_artifact)."""
    from kronos_analyzer.season_calendar import CalendarSeason
    return CalendarSeason(region="JP", date="20000101", label=label, boss="Decagrammaton: Binah", internal="Binah")

class SeasonDatabaseTests(unittest.TestCase):
    def test_reviewed_export_excludes_disabled_video_from_videos_table(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            artifact = make_artifact(directory, "disabled.duckdb", 1)
            team = aggregate_video_attempts(artifact)[0].team_segments[0]
            store_path = Path(directory) / "review.duckdb"
            store = connect_review(store_path)
            store.execute("INSERT INTO review_run VALUES (1,now(),'test','hash','corpus','{}')")
            store.execute("INSERT INTO video VALUES ('disabled', ?, NULL, 'Decagrammaton: Binah', NULL, 1)", [str(artifact)])
            store.execute(
                "INSERT INTO segment (video_id,start_frame,end_frame,first_seen_run,last_seen_run,attempt_seen,team_seen) VALUES ('disabled',?,?,?,?,1,1)",
                [team.started_at_frame_index, team.ended_at_frame_index, 1, 1],
            )
            write_truth(store, video_id="disabled", start_frame=team.started_at_frame_index,
                        end_frame=team.ended_at_frame_index, status="confirmed",
                        members=[TruthMember("10000")])
            set_video_status(store, video_id="disabled", status="disabled",
                             reason="wrong_raid")
            store.close()
            output = Path(directory) / "season.duckdb"
            result = build_season_database(
                "S87", [SeasonVideoInput("disabled", artifact)], output_path=output,
                calendar_season=_season("S87"), review_store=store_path, student_join=load_join(),
            )
            self.assertEqual(result.imported_video_ids, ())
            import duckdb
            connection = duckdb.connect(str(output), read_only=True)
            self.assertEqual(connection.execute("SELECT count(*) FROM videos").fetchone(), (0,))
            connection.close()
            validation = json.loads((output.parent / "validation.json").read_text(encoding="utf-8"))
            self.assertIn("video_disabled", {row["code"] for row in validation["warnings"]})

    def test_reviewed_sequence_keeps_showcase_damage_out_of_resumed_main(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            artifact = make_three_team_artifact(directory)
            summary = aggregate_video_attempts(artifact)[0]
            self.assertEqual(len(summary.team_segments), 3)
            store_path = Path(directory) / "review.duckdb"
            store = connect_review(store_path)
            store.execute("INSERT INTO review_run VALUES (1,now(),'test','hash','corpus','{}')")
            store.execute("INSERT INTO video VALUES ('v', ?, NULL, 'Decagrammaton: Binah', NULL, 1)", [str(artifact)])
            for team in summary.team_segments:
                store.execute(
                    "INSERT INTO segment (video_id,start_frame,end_frame,first_seen_run,last_seen_run,attempt_seen,team_seen) VALUES ('v',?,?,?,?,1,?)",
                    [team.started_at_frame_index, team.ended_at_frame_index, 1, 1, team.segment_index],
                )
                write_truth(store, video_id="v", start_frame=team.started_at_frame_index,
                            end_frame=team.ended_at_frame_index, status="corrected",
                            members=[TruthMember(str(10000 + team.segment_index), 1)])
            first, showcase, resumed = summary.team_segments
            for team in (first, resumed):
                set_sequence_override(store, video_id="v", start_frame=team.started_at_frame_index,
                                      end_frame=team.ended_at_frame_index, sequence_id="main")
            set_sequence_override(store, video_id="v", start_frame=showcase.started_at_frame_index,
                                  end_frame=showcase.ended_at_frame_index,
                                  sequence_id="showcase", sequence_kind="showcase")
            store.close()
            join_path = Path(directory) / "join.json"
            join_path.write_text(json.dumps({
                "students": {str(10000 + index): {"jp": str(index), "en": str(index), "dev": str(index), "path": str(index), "role": "striker"} for index in range(1, 4)},
                "portraits": {},
            }), encoding="utf-8")
            output = Path(directory) / "season.duckdb"
            build_season_database(
                "S87", [SeasonVideoInput("v", artifact)], output_path=output,
                calendar_season=_season("S87"), review_store=store_path, student_join=load_join(portraits_path=join_path),
            )
            import duckdb
            connection = duckdb.connect(str(output), read_only=True)
            totals = connection.execute(
                "SELECT sequence_id,sum(damage),sum(battle_time_ms),count(*) FROM teams GROUP BY sequence_id ORDER BY sequence_id"
            ).fetchall()
            self.assertEqual(totals, [("main", 400, 2000, 2), ("showcase", 200, 1000, 1)])
            self.assertEqual(connection.execute(
                "SELECT sequence_order FROM teams WHERE sequence_id='main' ORDER BY sequence_order"
            ).fetchall(), [(1,), (2,)])
            connection.close()

    def test_reviewed_partial_attempt_nulls_totals_and_reports_exclusions(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            artifact = make_three_team_artifact(directory)
            summary = aggregate_video_attempts(artifact)[0]
            store_path = Path(directory) / "review.duckdb"
            store = connect_review(store_path)
            store.execute("INSERT INTO review_run VALUES (1,now(),'test','hash','corpus','{}')")
            store.execute("INSERT INTO video VALUES ('v', ?, NULL, 'Decagrammaton: Binah', NULL, 1)", [str(artifact)])
            for team in summary.team_segments:
                store.execute(
                    "INSERT INTO segment (video_id,start_frame,end_frame,first_seen_run,last_seen_run,attempt_seen,team_seen) VALUES ('v',?,?,?,?,1,?)",
                    [team.started_at_frame_index, team.ended_at_frame_index, 1, 1, team.segment_index],
                )
            first, second, third = summary.team_segments
            write_truth(store, video_id="v", start_frame=first.started_at_frame_index,
                        end_frame=first.ended_at_frame_index, status="confirmed",
                        members=[TruthMember("10001")])
            write_truth(store, video_id="v", start_frame=second.started_at_frame_index,
                        end_frame=second.ended_at_frame_index, status="not_a_team", members=[])
            write_truth(store, video_id="v", start_frame=third.started_at_frame_index,
                        end_frame=third.ended_at_frame_index, status="confirmed",
                        members=[TruthMember("10003")])
            store.execute(
                "UPDATE segment SET needs_rereview=TRUE WHERE video_id='v' AND start_frame=?",
                [third.started_at_frame_index],
            )
            store.execute(
                "INSERT INTO segment (video_id,start_frame,end_frame,first_seen_run,last_seen_run,attempt_seen,team_seen) VALUES ('v',90,91,1,1,2,1)"
            )
            write_truth(store, video_id="v", start_frame=90, end_frame=91,
                        status="unverifiable", members=[])
            store.execute(
                "INSERT INTO segment (video_id,start_frame,end_frame,first_seen_run,last_seen_run,attempt_seen,team_seen) VALUES ('v',92,93,1,0,3,1)"
            )
            write_truth(store, video_id="v", start_frame=92, end_frame=93,
                        status="confirmed", members=[TruthMember("10001")])
            store.close()
            output = Path(directory) / "season.duckdb"
            build_season_database(
                "S87", [SeasonVideoInput("v", artifact)], output_path=output,
                calendar_season=_season("S87"), review_store=store_path, student_join=load_join(),
            )
            import duckdb
            connection = duckdb.connect(str(output), read_only=True)
            self.assertEqual(connection.execute("SELECT count(*) FROM teams").fetchone(), (1,))
            connection.close()
            validation = json.loads((output.parent / "validation.json").read_text(encoding="utf-8"))
            reasons = {row["code"] for row in validation["warnings"]}
            self.assertTrue({"not_a_team", "needs_rereview", "unverifiable", "retired_segment"} <= reasons)

    def test_reviewed_export_refuses_to_overwrite_any_input_database(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            artifact = make_artifact(directory, "source.duckdb", 1)
            join = load_join()
            with self.assertRaisesRegex(ValueError, "must not overwrite"):
                build_season_database(
                    "S87", [SeasonVideoInput("source", artifact)],
                    output_path=artifact, calendar_season=_season("S87"), review_store=Path(directory) / "review.duckdb",
                    student_join=join,
                )
            self.assertTrue(artifact.is_file())

    def test_reviewed_export_is_fresh_v5_and_uses_reviewed_roster(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            artifact = make_artifact(directory, "reviewed.duckdb", 1)
            store_path = Path(directory) / "review.duckdb"
            store = connect_review(store_path)
            store.execute("INSERT INTO review_run VALUES (1,now(),'test','hash','corpus','{}')")
            store.execute("INSERT INTO video VALUES ('reviewed', ?, NULL, 'Decagrammaton: Binah', NULL, 1)", [str(artifact)])
            store.execute(
                "INSERT INTO segment (video_id,start_frame,end_frame,first_seen_run,last_seen_run,attempt_seen,team_seen) "
                "VALUES ('reviewed',1,1,1,1,1,1)"
            )
            write_truth(store, video_id="reviewed", start_frame=1, end_frame=1,
                        status="corrected", members=[TruthMember("10000", 5, 90, 15, "thumbnail")])
            # Verdicts written before slot provenance existed legitimately have
            # nullable positions; export must role-place them without crashing.
            store.execute("UPDATE truth_member SET slot_index=NULL, slot_source=NULL")
            store.close()
            join_path = Path(directory) / "join.json"
            join_path.write_text(json.dumps({
                "students": {"10000": {"jp": "アル", "en": "Aru", "dev": "Aru", "path": "aru", "role": "striker"}},
                "portraits": {},
            }), encoding="utf-8")
            output = Path(directory) / "season.duckdb"
            result = build_season_database(
                "S87", [SeasonVideoInput("reviewed", artifact)], output_path=output,
                calendar_season=_season("S87"), review_store=store_path, student_join=load_join(portraits_path=join_path),
            )
            self.assertEqual(result.attempt_count, 1)
            import duckdb
            connection = duckdb.connect(str(output), read_only=True)
            self.assertEqual(connection.execute("SELECT season, schema_version FROM seasons").fetchone(), ("JP/20000101", 6))
            self.assertEqual(
                # A NULL slot_index is role-placed: the striker lands in slot 0.
                connection.execute("SELECT sid,slot,build::VARCHAR FROM team_members").fetchone(),
                (10000, 0, "five"),
            )
            connection.close()
            import pyarrow.parquet as pq
            timeline = pq.read_table(output.parent / "timelines" / "youtube" / "reviewed.parquet")
            self.assertEqual(
                (timeline["resolved_cost"][0].as_py(), timeline["groggy"][0].as_py(), timeline["extras"][0].as_py()),
                (None, None, None),
            )
            store = connect_review(store_path)
            write_truth(store, video_id="reviewed", start_frame=1, end_frame=1,
                        status="corrected", members=[TruthMember("10000", 1, 91, 15, "thumbnail")])
            store.close()
            build_season_database(
                "S87", [SeasonVideoInput("reviewed", artifact)], output_path=output,
                calendar_season=_season("S87"), review_store=store_path, student_join=load_join(portraits_path=join_path),
            )
            connection = duckdb.connect(str(output), read_only=True)
            self.assertEqual(connection.execute("SELECT level FROM team_members").fetchone(), (91,))
            connection.close()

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
