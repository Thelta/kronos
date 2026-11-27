from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kronos_analyzer.raid import RaidResult, RaidSkillResult  # noqa: E402
from kronos_analyzer.analysis_reader import load_video_analysis  # noqa: E402
from kronos_analyzer.phase_normalization import aggregate_observations  # noqa: E402
from kronos_analyzer.session_aggregator import SceneObservation  # noqa: E402
from kronos_analyzer.season_database import SeasonVideoInput, build_season_database  # noqa: E402
from kronos_analyzer.skill_card_use_inference import (  # noqa: E402
    SkillCardUseInferenceConfig,
    _reconcile_costs,
    infer_video_skill_card_uses,
)
from kronos_analyzer.cost_correction import ResolvedCostPoint  # noqa: E402


def _observation(time_ms: int, cost: int | None) -> SceneObservation:
    return SceneObservation(
        frame_index=time_ms // 10, video_time_ms=time_ms, scene="raid",
        raid=RaidResult(None, None, "02:00.000", cost=cost),
    )


def _artifact(
    directory: str,
    rows: list[tuple[int, int | None, tuple[str, str, str], int | None, bool]],
) -> Path:
    import duckdb

    path = Path(directory) / "uses.analysis.duckdb"
    connection = duckdb.connect(str(path))
    connection.execute("CREATE TABLE analysis_run (schema_version INTEGER, source_video_path VARCHAR, analysis_fps INTEGER, raid_boss VARCHAR, raid_timer_max_ms BIGINT)")
    connection.execute("INSERT INTO analysis_run VALUES (12, 'video.mp4', 5, 'Decagrammaton: Binah', 180000)")
    connection.execute("""
        CREATE TABLE frame_events (
          frame_index BIGINT, video_time_ms BIGINT, scene VARCHAR, combined_text VARCHAR,
          scene_payload_json VARCHAR, frame_brightness FLOAT, brightness_state VARCHAR,
          brightness_darkened_triggered BOOLEAN, brightness_recovery_triggered BOOLEAN
        )
    """)
    connection.execute("CREATE TABLE raid_timer_resolutions (frame_index BIGINT, resolved_timer_text VARCHAR, attempt_index INTEGER, team_index INTEGER, validation_status VARCHAR, resolution_method VARCHAR, reset_status VARCHAR)")
    connection.execute("CREATE TABLE raid_team_segments (attempt_index INTEGER, team_index INTEGER, transition_kind VARCHAR)")
    connection.execute("INSERT INTO raid_team_segments VALUES (1, 1, 'initial')")
    connection.execute("""
        CREATE TABLE skill_detections (
          frame_index BIGINT, detection_index INTEGER, box_x1 FLOAT, box_y1 FLOAT,
          box_x2 FLOAT, box_y2 FLOAT, yolo_confidence FLOAT, class_id INTEGER,
          class_name VARCHAR, empty_probability FLOAT, empty_flag BOOLEAN,
          skill_card_id VARCHAR, character_id VARCHAR, similarity FLOAT,
          similarity_margin FLOAT, selected BOOLEAN, x_slot INTEGER,
          rejection_reason VARCHAR, raised_flag BOOLEAN, raised_offset_ratio FLOAT,
          native_state VARCHAR, state_probabilities FLOAT[], copy_probability FLOAT, copy_flag BOOLEAN
        )
    """)
    for frame, (time_ms, cost, identities, raised_slot, darkened) in enumerate(rows, 1):
        connection.execute(
            "INSERT INTO frame_events VALUES (?, ?, 'raid', '', ?, 80, ?, ?, false)",
            [frame, time_ms, json.dumps({"timer": "02:00.000", "cost": cost}),
             "dark" if darkened else "normal", darkened],
        )
        connection.execute(
            "INSERT INTO raid_timer_resolutions VALUES (?, '02:00.000', 1, 1, 'valid', 'observed_primary', 'none')",
            [frame],
        )
        for slot, identity in enumerate(identities):
            top = 70.0 if slot == raised_slot else 100.0
            connection.execute(
                "INSERT INTO skill_detections VALUES (?, ?, ?, ?, ?, ?, .9, 0, 'card', 0, false, ?, ?, .9, .2, true, ?, NULL, false, NULL, 'normal', [1,0,0,0,0], 0, false)",
                [frame, slot, slot * 100.0, top, slot * 100.0 + 80.0, top + 100.0,
                 identity, identity, slot],
            )
    connection.close()
    return path


class CostReconciliationTests(unittest.TestCase):
    def test_accepts_boundaries_and_negative_positive_transitions(self) -> None:
        points = _reconcile_costs(
            [_observation(0, -5), _observation(200, -5), _observation(400, 0),
             _observation(600, 0), _observation(800, 11), _observation(1000, 11)],
            SkillCardUseInferenceConfig(), use_legacy_badge=True,
        )
        self.assertEqual([point.value for point in points], [-5, 0, 11])

    def test_rejects_out_of_range_and_honors_window_override(self) -> None:
        self.assertEqual(
            _reconcile_costs(
                [_observation(0, -6), _observation(200, -6), _observation(400, 12), _observation(600, 12)],
                SkillCardUseInferenceConfig(), use_legacy_badge=True,
            ),
            [],
        )
        observations = [_observation(0, 4), _observation(900, 4)]
        self.assertEqual(_reconcile_costs(
            observations, SkillCardUseInferenceConfig(), use_legacy_badge=True,
        ), [])
        self.assertEqual(
            [point.value for point in _reconcile_costs(
                observations, SkillCardUseInferenceConfig(cost_confirmation_window_ms=1_000),
                use_legacy_badge=True,
            )],
            [4],
        )

    def test_prefers_unrounded_gauge_and_drops_unsafe_discontinuities(self) -> None:
        observations = [_observation(0, 9), _observation(200, 9), _observation(400, 9)]
        observations[0].raid.cost_gauge_raw = 4.2
        observations[1].raid.cost_gauge_raw = 1.1
        observations[2].raid.cost_gauge_raw = 1.2
        points = _reconcile_costs(observations, SkillCardUseInferenceConfig())
        self.assertEqual([point.value for point in points], [4.2, 1.2])
        self.assertNotEqual(points[0].continuity_run, points[1].continuity_run)

    def test_explicit_unresolved_costs_do_not_fall_back_to_legacy_badges(self) -> None:
        observations = [_observation(0, 5), _observation(200, 5)]
        unresolved = [
            ResolvedCostPoint(0, 0, None, None, 5, None, "unresolved", "gauge_missing", False),
            ResolvedCostPoint(20, 200, None, None, 5, None, "unresolved", "gauge_missing", False),
        ]
        self.assertEqual(
            _reconcile_costs(
                observations, SkillCardUseInferenceConfig(), resolved_costs=unresolved,
            ),
            [],
        )

    def test_unsafe_point_splits_cost_continuity(self) -> None:
        observations = [_observation(0, None), _observation(200, None), _observation(400, None)]
        resolved = [
            ResolvedCostPoint(0, 0, None, 5, None, 5, "gauge", "ok", True),
            ResolvedCostPoint(20, 200, None, None, None, None, "unresolved", "gap", False),
            ResolvedCostPoint(40, 400, None, 1, None, 1, "gauge", "ok;after_gap", True),
        ]
        points = _reconcile_costs(
            observations, SkillCardUseInferenceConfig(), resolved_costs=resolved,
        )
        self.assertNotEqual(points[0].continuity_run, points[1].continuity_run)


class SkillCardUseInferenceTests(unittest.TestCase):
    def test_preloaded_analysis_skips_duplicate_load_and_aggregation(self) -> None:
        rows = [
            (0, None, ("A", "B", "C"), None, False),
            (200, None, ("A", "B", "C"), None, False),
            (400, None, ("A", "B", "C"), None, False),
            (600, None, ("wrong", "B", "C"), 0, False),
            (800, None, ("wrong", "B", "C"), 0, False),
            (1000, None, ("A", "B", "C"), None, False),
            (1200, None, ("D", "B", "C"), None, False),
            (1400, None, ("D", "B", "C"), None, False),
            (1600, None, ("D", "B", "C"), None, False),
        ]
        with tempfile.TemporaryDirectory() as directory:
            artifact = _artifact(directory, rows)
            loaded = load_video_analysis(artifact)
            summaries = aggregate_observations(loaded.observations)
            expected = infer_video_skill_card_uses(
                artifact, cost_policy="legacy_badge",
            )
            with (
                patch(
                    "kronos_analyzer.skill_card_use_inference.load_video_analysis",
                    side_effect=AssertionError("unexpected reload"),
                ),
                patch(
                    "kronos_analyzer.skill_card_use_inference.aggregate_observations",
                    side_effect=AssertionError("unexpected aggregation"),
                ),
            ):
                actual = infer_video_skill_card_uses(
                    artifact,
                    cost_policy="legacy_badge",
                    observations=loaded.observations,
                    summaries=summaries,
                )
        self.assertEqual(actual, expected)

    def test_preloaded_analysis_requires_observations_and_summaries_together(self) -> None:
        with self.assertRaisesRegex(ValueError, "must be supplied together"):
            infer_video_skill_card_uses("unused.duckdb", observations=[])

    def test_raised_replacement_uses_pre_state_and_infers_cost_above_five(self) -> None:
        rows = [
            (0, 2, ("A", "B", "C"), None, False),
            (200, 2, ("A", "B", "C"), None, False),
            (400, None, ("A", "B", "C"), None, False),
            (600, None, ("A", "B", "C"), 0, False),
            (800, -4, ("A", "B", "C"), 0, False),
            (1000, -4, ("A", "B", "C"), None, False),
            (1200, None, ("D", "B", "C"), None, False),
            (1400, None, ("D", "B", "C"), None, False),
            (1600, None, ("D", "B", "C"), None, False),
        ]
        with tempfile.TemporaryDirectory() as directory:
            use = infer_video_skill_card_uses(_artifact(directory, rows), cost_policy="legacy_badge")[0]
        self.assertEqual((use.video_time_ms, use.skill_card_id, use.inferred_use_cost), (800, "A", 6))
        self.assertTrue(use.raised_evidence)
        self.assertFalse(use.brightness_evidence)

    def test_raised_replacement_is_confirmed_without_resolved_cost(self) -> None:
        rows = [
            (0, None, ("A", "B", "C"), None, False),
            (200, None, ("A", "B", "C"), None, False),
            (400, None, ("A", "B", "C"), None, False),
            (600, None, ("A", "B", "C"), 0, True),
            (800, None, ("D", "B", "C"), None, False),
            (1000, None, ("D", "B", "C"), None, False),
            (1200, None, ("D", "B", "C"), None, False),
            (1400, None, ("D", "B", "C"), None, False),
        ]
        with tempfile.TemporaryDirectory() as directory:
            use = infer_video_skill_card_uses(_artifact(directory, rows), cost_policy="legacy_badge")[0]
        self.assertTrue(use.brightness_evidence)
        self.assertIsNone(use.inferred_use_cost)
        self.assertEqual(use.evidence_status, "confirmed")

    def test_cost_only_fallback_is_anchored_to_deduction_start(self) -> None:
        rows = [
            (0, 5, ("A", "B", "C"), None, False),
            (200, 5, ("A", "B", "C"), None, False),
            (400, None, ("A", "B", "C"), None, False),
            (600, 0, ("A", "B", "C"), None, False),
            (800, 0, ("A", "B", "C"), None, False),
            (1000, None, ("D", "B", "C"), None, False),
            (1200, None, ("D", "B", "C"), None, False),
            (1400, None, ("D", "B", "C"), None, False),
            (1600, None, ("D", "B", "C"), None, False),
        ]
        with tempfile.TemporaryDirectory() as directory:
            use = infer_video_skill_card_uses(_artifact(directory, rows), cost_policy="legacy_badge")[0]
        self.assertEqual((use.video_time_ms, use.inferred_use_cost), (600, 5))
        self.assertFalse(use.raised_evidence)
        self.assertTrue(use.cost_evidence)

    def test_ambiguous_cost_episode_does_not_create_fallback(self) -> None:
        rows = [
            (0, 5, ("A", "B", "C"), None, False),
            (200, 5, ("A", "B", "C"), None, False),
            (400, None, ("A", "B", "C"), None, False),
            (600, 1, ("A", "B", "C"), None, False),
            (800, 1, ("A", "B", "C"), None, False),
            (1000, None, ("D", "E", "C"), None, False),
            (1200, None, ("D", "E", "C"), None, False),
            (1400, None, ("D", "E", "C"), None, False),
            (1600, None, ("D", "E", "C"), None, False),
        ]
        with tempfile.TemporaryDirectory() as directory:
            self.assertEqual(infer_video_skill_card_uses(
                _artifact(directory, rows), cost_policy="legacy_badge",
            ), ())

    def test_raised_use_does_not_attach_cost_across_continuity_barrier(self) -> None:
        rows = [
            (0, None, ("A", "B", "C"), None, False),
            (200, None, ("A", "B", "C"), None, False),
            (400, None, ("A", "B", "C"), None, False),
            (600, None, ("A", "B", "C"), 0, False),
            (800, None, ("A", "B", "C"), 0, False),
            (1000, None, ("A", "B", "C"), None, False),
            (1200, None, ("D", "B", "C"), None, False),
            (1400, None, ("D", "B", "C"), None, False),
            (1600, None, ("D", "B", "C"), None, False),
        ]
        resolved = [
            ResolvedCostPoint(1, 0, 0, 5, None, 5, "gauge", "ok", True),
            ResolvedCostPoint(2, 200, 200, 5.1, None, 5.1, "gauge", "ok", True),
            ResolvedCostPoint(3, 400, 400, None, None, None, "unresolved", "gap", False),
            ResolvedCostPoint(4, 600, 600, None, None, None, "unresolved", "gap", False),
            ResolvedCostPoint(5, 800, 800, None, None, None, "unresolved", "gap", False),
            ResolvedCostPoint(6, 1000, 1000, 1, None, 1, "gauge", "ok", True),
        ]
        with tempfile.TemporaryDirectory() as directory:
            use = infer_video_skill_card_uses(
                _artifact(directory, rows),
                resolved_costs_by_team={(1, 1): resolved},
            )[0]
        self.assertTrue(use.raised_evidence)
        self.assertFalse(use.cost_evidence)
        self.assertIsNone(use.inferred_use_cost)

    def test_season_build_inserts_evidence_config_and_skips_idempotently(self) -> None:
        rows = [
            (0, 5, ("A", "B", "C"), None, False),
            (200, 5, ("A", "B", "C"), None, False),
            (400, None, ("A", "B", "C"), None, False),
            (600, 1, ("A", "B", "C"), 0, False),
            (800, 1, ("A", "B", "C"), 0, False),
            (1000, None, ("D", "B", "C"), None, False),
            (1200, None, ("D", "B", "C"), None, False),
            (1400, None, ("D", "B", "C"), None, False),
            (1600, None, ("D", "B", "C"), None, False),
        ]
        with tempfile.TemporaryDirectory() as directory:
            artifact = _artifact(directory, rows)
            output = Path(directory) / "season.duckdb"
            config = SkillCardUseInferenceConfig(cost_confirmation_window_ms=900)
            result = build_season_database(
                "S1", [SeasonVideoInput("video", artifact)],
                output_path=output, skill_use_config=config,
            )
            again = build_season_database(
                "S1", [SeasonVideoInput("video", artifact)],
                output_path=output, skill_use_config=config,
            )
            import duckdb
            connection = duckdb.connect(str(output), read_only=True)
            row = connection.execute(
                "SELECT video_time_ms, raised_evidence, brightness_evidence, cost_evidence, evidence_status FROM skill_card_uses"
            ).fetchone()
            stored_config = json.loads(connection.execute(
                "SELECT skill_use_inference_config_json FROM season_metadata"
            ).fetchone()[0])
            connection.close()
        self.assertEqual(result.skill_card_use_count, 1)
        self.assertEqual(again.skill_card_use_count, 0)
        self.assertEqual(row, (600, True, False, True, "confirmed"))
        self.assertEqual(stored_config["cost_confirmation_window_ms"], 900)


if __name__ == "__main__":
    unittest.main()
