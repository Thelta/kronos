from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kronos_analyzer.analysis_reader import (  # noqa: E402
    aggregate_video_attempts,
    load_video_analysis,
)


def _artifact(
    directory: str,
    *,
    version: int,
    events: list[dict],
    detections: list[dict] | None = None,
    metadata_rows: int = 1,
) -> Path:
    import duckdb

    path = Path(directory) / "video.analysis.duckdb"
    connection = duckdb.connect(str(path))
    try:
        connection.execute(
            "CREATE TABLE analysis_run (schema_version INTEGER, source_video_path VARCHAR, analysis_fps INTEGER)"
        )
        connection.execute(
            """
            CREATE TABLE frame_events (
                frame_index BIGINT, video_time_ms BIGINT, scene VARCHAR,
                combined_text VARCHAR, scene_payload_json VARCHAR,
                scene_diagnostics_json VARCHAR,
                frame_brightness FLOAT, brightness_state VARCHAR,
                brightness_darkened_triggered BOOLEAN,
                brightness_recovery_triggered BOOLEAN
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE skill_detections (
                frame_index BIGINT, detection_index INTEGER,
                box_x1 FLOAT, box_y1 FLOAT, box_x2 FLOAT, box_y2 FLOAT,
                yolo_confidence FLOAT, class_id INTEGER, class_name VARCHAR,
                empty_probability FLOAT, empty_flag BOOLEAN,
                skill_card_id VARCHAR, character_id VARCHAR, similarity FLOAT,
                similarity_margin FLOAT, selected BOOLEAN, x_slot INTEGER,
                rejection_reason VARCHAR, raised_flag BOOLEAN,
                raised_offset_ratio FLOAT, native_state VARCHAR, state_probabilities FLOAT[5],
                copy_probability FLOAT, copy_flag BOOLEAN
            )
            """
        )
        for _ in range(metadata_rows):
            connection.execute(
                "INSERT INTO analysis_run VALUES (?, ?, ?)",
                [version, "video.mp4", 5],
            )
        for event in events:
            payload = event.get("payload", {})
            payload_json = payload if isinstance(payload, str) else json.dumps(payload)
            connection.execute(
                "INSERT INTO frame_events VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    event["frame_index"], event["video_time_ms"], event.get("scene"),
                    event.get("combined_text", ""), payload_json,
                    json.dumps(event["diagnostics"]) if "diagnostics" in event else None,
                    event.get("frame_brightness"), event.get("brightness_state"),
                    event.get("brightness_darkened_triggered", False),
                    event.get("brightness_recovery_triggered", False),
                ],
            )
        for detection in detections or []:
            connection.execute(
                "INSERT INTO skill_detections VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    detection["frame_index"], detection.get("detection_index", 0),
                    10.0, 20.0, 30.0, 40.0, 0.95, 0, "card",
                    0.1, False, detection.get("skill_card_id", "skill"),
                    detection.get("character_id", "student"), 0.9, 0.1,
                    detection.get("selected", True), detection.get("x_slot", 0),
                    None, detection.get("raised_flag", False),
                    0.25 if detection.get("raised_flag", False) else None,
                    "normal", [0.6, 0.1, 0.1, 0.1, 0.1], 0.8, True,
                ],
            )
    finally:
        connection.close()
    return path


def _character(frame_index: int, video_time_ms: int) -> dict:
    return {
        "frame_index": frame_index,
        "video_time_ms": video_time_ms,
        "scene": "character_select",
        "payload": {
            "students": [
                {
                    "slot_index": 1,
                    "name": "Hoshino",
                    "level": "90",
                    "star_yellow": "5",
                    "star_blue": None,
                }
            ]
        },
    }


def _raid(frame_index: int, video_time_ms: int, *, timer: str = "03:00.000") -> dict:
    return {
        "frame_index": frame_index,
        "video_time_ms": video_time_ms,
        "scene": "raid",
        "frame_brightness": 80.0,
        "brightness_state": "dark",
        "brightness_darkened_triggered": True,
        "payload": {
            "boss_remaining_hp": 900,
            "boss_total_hp": 1000,
            "timer": timer,
            "cost": 4,
        },
    }


def _v5_result(
    frame_index: int,
    video_time_ms: int,
    *,
    outcome: str,
    ranking_point: int | None = None,
    battle_time_ms: int | None = None,
) -> dict:
    return {
        "frame_index": frame_index,
        "video_time_ms": video_time_ms,
        "scene": "result",
        "payload": {
            "outcome": outcome,
            "ranking_point": ranking_point,
            "battle_time_ms": battle_time_ms,
        },
    }


def _v7_raid_diagnostics() -> dict:
    fields = []
    for name, value in (
        ("boss_hp", [900, 1000]),
        ("timer", "03:00.000"),
        ("cost", 4),
    ):
        fields.append(
            {
                "name": name,
                "value": value,
                "selected_source": "primary",
                "primary": {
                    "value": value,
                    "confidence": 0.91,
                    "issue": None,
                    "lines": [],
                },
                "fallback": None,
            }
        )
    return {"fields": fields}


class AnalysisReaderTests(unittest.TestCase):
    def test_v7_reconstructs_typed_raid_field_evidence(self) -> None:
        event = _raid(20, 2000)
        event["diagnostics"] = _v7_raid_diagnostics()
        with tempfile.TemporaryDirectory() as directory:
            path = _artifact(directory, version=12, events=[event])
            loaded = load_video_analysis(path)

        observation = loaded.observations[0]
        self.assertIsNotNone(observation.raid_field_evidence)
        assert observation.raid_field_evidence is not None
        hp = observation.raid_field_evidence["boss_hp"]
        self.assertEqual(hp.primary.value, [900, 1000])
        self.assertEqual(hp.primary.confidence, 0.91)
        self.assertEqual(hp.selected_source, "primary")
        self.assertIsNone(hp.fallback)

    def test_v8_accepts_classifier_cost_evidence(self) -> None:
        event = _raid(20, 2000)
        diagnostics = _v7_raid_diagnostics()
        cost = next(field for field in diagnostics["fields"] if field["name"] == "cost")
        cost["selected_source"] = "classifier"
        event["diagnostics"] = diagnostics
        with tempfile.TemporaryDirectory() as directory:
            path = _artifact(directory, version=12, events=[event])
            loaded = load_video_analysis(path)
        assert loaded.observations[0].raid_field_evidence is not None
        self.assertEqual(
            loaded.observations[0].raid_field_evidence["cost"].selected_source,
            "classifier",
        )

    def test_v6_reconstructs_roster_raid_and_selected_skills(self) -> None:
        events = [
            _character(10, 1000),
            _raid(20, 2000),
            {"frame_index": 21, "video_time_ms": 2200, "scene": "raid_pause", "payload": {"paused": True}},
            {
                "frame_index": 22,
                "video_time_ms": 2400,
                "scene": "raid_notification",
                "payload": {"notification": True},
            },
            _v5_result(30, 3000, outcome="victory", ranking_point=123456, battle_time_ms=42_000),
        ]
        detections = [
            {"frame_index": 20, "detection_index": index, "x_slot": index, "skill_card_id": f"skill-{index}", "raised_flag": index == 1}
            for index in range(3)
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = _artifact(directory, version=12, events=events, detections=detections)
            loaded = load_video_analysis(path)
            raid = next(observation.raid for observation in loaded.observations if observation.scene == "raid")
            self.assertEqual(loaded.schema_version, 12)
            self.assertEqual(loaded.source_video_path, "video.mp4")
            self.assertEqual(len(loaded.observations), 5)
            self.assertEqual(
                loaded.observations[3].scene,
                "raid_notification",
            )
            self.assertEqual(raid.cost, 4)
            self.assertEqual(raid.brightness_state, "dark")
            self.assertEqual([skill.x_slot for skill in raid.skills], [0, 1, 2])
            self.assertTrue(raid.skills[1].raised_flag)

            with patch("kronos_analyzer.session_aggregator._load_student_names", return_value=[]):
                summaries = aggregate_video_attempts(path)
            self.assertEqual(len(summaries), 1)
            self.assertEqual(summaries[0].attempt_index, 1)
            self.assertEqual(summaries[0].result_outcome, "victory")
            self.assertEqual(summaries[0].ranking_point, 123456)
            self.assertEqual(summaries[0].result_battle_time_ms, 42_000)

    def test_card_luma_is_loaded_when_stored_and_none_in_older_analyses(self) -> None:
        import duckdb

        detections = [{"frame_index": 20, "detection_index": index, "x_slot": index} for index in range(3)]
        with tempfile.TemporaryDirectory() as directory:
            path = _artifact(directory, version=12, events=[_raid(20, 2000)], detections=detections)
            older = next(o.raid for o in load_video_analysis(path).observations if o.scene == "raid")
            connection = duckdb.connect(str(path))
            try:
                connection.execute("ALTER TABLE skill_detections ADD COLUMN card_luma FLOAT")
                connection.execute("UPDATE skill_detections SET card_luma = 100 + 50 * detection_index")
            finally:
                connection.close()
            current = next(o.raid for o in load_video_analysis(path).observations if o.scene == "raid")
        self.assertEqual([skill.card_luma for skill in older.skills], [None, None, None])
        self.assertEqual([skill.card_luma for skill in current.skills], [100.0, 150.0, 200.0])

    def test_v4_is_rejected_as_unsupported_with_artifact_context(self) -> None:
        events = [
            _raid(10, 1000),
            {
                "frame_index": 20,
                "video_time_ms": 2000,
                "scene": "result",
                "combined_text": "DEFEAT 戦闘時間",
                "payload": {"ranking_point": None, "timer": "00:42.400"},
            },
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = _artifact(directory, version=4, events=events)
            with self.assertRaisesRegex(ValueError, r"video\.analysis\.duckdb uses unsupported schema version 4; supported versions are \[12]"):
                load_video_analysis(path)

    def test_splits_restarts_and_retains_incomplete_tail(self) -> None:
        events = [
            _character(10, 1000),
            _raid(20, 2000),
            _v5_result(30, 3000, outcome="unknown"),
            _v5_result(31, 3200, outcome="defeat", battle_time_ms=42_400),
            _character(40, 4000),
            _raid(50, 5000),
            _v5_result(60, 6000, outcome="victory", ranking_point=53129913, battle_time_ms=121866),
            _raid(70, 7000),
            _v5_result(80, 8000, outcome="victory", ranking_point=53074617, battle_time_ms=141066),
            _raid(90, 9000),
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = _artifact(directory, version=12, events=events)
            with patch("kronos_analyzer.session_aggregator._load_student_names", return_value=[]):
                summaries = aggregate_video_attempts(path)
            # Defeat completes only its team; the following victory closes the
            # first raid attempt.
            self.assertEqual([summary.attempt_index for summary in summaries], [1, 2, 3])
            self.assertEqual([summary.result_outcome for summary in summaries], ["victory", "victory", None])
            self.assertEqual(summaries[0].total_known_team_battle_time_ms, 42_400 + 121866)
            self.assertEqual(summaries[0].ranking_point, 53129913)
            self.assertEqual(summaries[1].ranking_point, 53074617)
            self.assertIn("missing_character_select", summaries[1].warnings)
            self.assertIn("missing_result_scene", summaries[2].warnings)

    def test_strict_result_consolidation_warns_on_conflicting_evidence(self) -> None:
        events = [
            _raid(10, 1000),
            _v5_result(20, 2000, outcome="victory", ranking_point=10, battle_time_ms=100),
            _v5_result(21, 2200, outcome="defeat", ranking_point=20, battle_time_ms=200),
            _v5_result(22, 2400, outcome="victory", ranking_point=20, battle_time_ms=200),
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = _artifact(directory, version=12, events=events)
            summary = aggregate_video_attempts(path)[0]
            self.assertEqual(summary.result_outcome, "unknown")
            self.assertEqual(summary.ranking_point, 20)
            self.assertEqual(summary.result_battle_time_ms, 200)
            self.assertEqual((summary.result_frame_index, summary.result_video_time_ms), (22, 2400))
            self.assertEqual(
                (summary.teams[-1].result_frame_index, summary.teams[-1].result_video_time_ms),
                (22, 2400),
            )
            self.assertIn("conflicting_result_outcome", summary.warnings)
            self.assertIn("conflicting_ranking_point", summary.warnings)
            self.assertIn("conflicting_result_battle_time", summary.warnings)

    def test_result_consolidation_ignores_unknown_and_accepts_repeated_values(self) -> None:
        events = [
            _raid(10, 1000),
            _v5_result(20, 2000, outcome="unknown"),
            _v5_result(21, 2200, outcome="victory", ranking_point=53129913, battle_time_ms=121866),
            _v5_result(22, 2400, outcome="victory", ranking_point=53129913, battle_time_ms=121866),
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = _artifact(directory, version=12, events=events)
            summary = aggregate_video_attempts(path)[0]
            self.assertEqual(summary.result_outcome, "victory")
            self.assertEqual(summary.ranking_point, 53129913)
            self.assertEqual(summary.result_battle_time_ms, 121866)
            self.assertNotIn("conflicting_result_outcome", summary.warnings)
            self.assertNotIn("conflicting_ranking_point", summary.warnings)
            self.assertNotIn("conflicting_result_battle_time", summary.warnings)

    def test_rejects_invalid_artifacts_with_context(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            unsupported = _artifact(directory, version=3, events=[])
            with self.assertRaisesRegex(ValueError, "unsupported schema version"):
                load_video_analysis(unsupported)

        with tempfile.TemporaryDirectory() as directory:
            missing_metadata = _artifact(directory, version=12, events=[], metadata_rows=0)
            with self.assertRaisesRegex(ValueError, "exactly one analysis_run"):
                load_video_analysis(missing_metadata)

        with tempfile.TemporaryDirectory() as directory:
            malformed = _artifact(
                directory,
                version=12,
                events=[{"frame_index": 1, "video_time_ms": 0, "scene": "raid", "payload": "{"}],
            )
            with self.assertRaisesRegex(ValueError, "invalid JSON payload"):
                load_video_analysis(malformed)

        with tempfile.TemporaryDirectory() as directory:
            invalid_outcome = _artifact(
                directory,
                version=12,
                events=[
                    _raid(1, 0),
                    _v5_result(2, 200, outcome="celebration"),
                ],
            )
            with self.assertRaisesRegex(ValueError, "invalid result outcome"):
                load_video_analysis(invalid_outcome)


if __name__ == "__main__":
    unittest.main()
