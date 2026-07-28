from __future__ import annotations

import unittest

from kronos_analyzer.phase_normalization import RaidNormalizationConfig, aggregate_observations
from kronos_analyzer.raid import RaidResult
from kronos_analyzer.raid_timer_normalization import resolve_raid_timers
from kronos_analyzer.result import ResultSceneResult
from kronos_analyzer.schemas import OCRLine
from kronos_analyzer.session_aggregator import SceneObservation


def raid(frame: int, timer: str, *, time_ms: int | None = None) -> SceneObservation:
    return SceneObservation(
        frame_index=frame,
        video_time_ms=frame * 1000 // 60 if time_ms is None else time_ms,
        scene="raid",
        raid=RaidResult(1000, 1000, timer, 1),
    )


class RaidTimerNormalizationTests(unittest.TestCase):
    def normalize(self, observations):
        return resolve_raid_timers(observations, timer_max_ms=180_000)

    def test_raid_03_dark_prefix_regressions_are_repaired_without_team_boundaries(self) -> None:
        result = self.normalize([
            raid(7464, "01:01.200", time_ms=124_400),
            raid(7476, "91:01.003", time_ms=124_600),
            raid(7488, "91:01.000", time_ms=124_800),
            raid(7500, "01:00.800", time_ms=125_000),
            raid(7992, "00:53.366", time_ms=133_200),
            raid(8004, "0:53.166", time_ms=133_400),
            raid(8016, "30:52.966", time_ms=133_600),
            raid(8028, "00:52.766", time_ms=133_800),
        ])
        by_frame = {record.frame_index: record for record in result.records}
        self.assertEqual(by_frame[7476].resolved_timer_text, "01:01.003")
        self.assertEqual(by_frame[7488].resolved_timer_text, "01:01.000")
        self.assertEqual(by_frame[8004].resolved_timer_text, "00:53.166")
        self.assertEqual(by_frame[8016].resolved_timer_text, "00:52.966")
        self.assertTrue(all(by_frame[frame].resolution_method == "repaired_ocr" for frame in (7476, 7488, 8004, 8016)))
        summaries = aggregate_observations(
            result.observations,
            normalization_config=RaidNormalizationConfig(timer_max_ms=180_000),
        )
        self.assertEqual(sum(len(summary.teams) for summary in summaries), 1)

    def test_raid_02_isolated_increase_is_repaired(self) -> None:
        result = self.normalize([
            raid(7140, "01:13.333", time_ms=119_000),
            raid(7164, "01:18.200", time_ms=119_400),
            raid(7188, "01:13.100", time_ms=119_800),
        ])
        middle = next(record for record in result.records if record.frame_index == 7164)
        self.assertEqual(middle.validation_status, "increased")
        self.assertEqual(middle.resolved_timer_text, "01:13.200")
        self.assertEqual(middle.reset_status, "rejected")

    def test_current_frame_ocr_confidence_is_preserved_but_tracker_hold_is_not_observed(self) -> None:
        observed = raid(1, "91:01.003", time_ms=100)
        observed = SceneObservation(
            **{
                **observed.__dict__,
                "ocr_lines": (OCRLine(text="91:01.003", score=0.89, box=[]),),
                "ocr_evidence_available": True,
            }
        )
        held = raid(2, "00:44.400", time_ms=300)
        held = SceneObservation(
            **{**held.__dict__, "ocr_evidence_available": True}
        )
        result = self.normalize([observed, held])
        by_frame = {record.frame_index: record for record in result.records}
        self.assertEqual(by_frame[1].raw_ocr_confidence, 0.89)
        self.assertIsNone(by_frame[2].raw_ocr_text)
        self.assertIsNone(by_frame[2].raw_ocr_confidence)
        self.assertEqual(by_frame[2].candidate_source, "missing")

    def test_reset_requires_near_maximum_countdown_confirmation(self) -> None:
        result = self.normalize([
            raid(1, "00:20.000", time_ms=0),
            raid(2, "02:59.800", time_ms=200),
            raid(3, "02:59.600", time_ms=400),
            raid(4, "02:59.400", time_ms=600),
        ])
        self.assertEqual(result.confirmed_reset_frames, frozenset({2}))
        summaries = aggregate_observations(
            result.observations,
            normalization_config=RaidNormalizationConfig(timer_max_ms=180_000),
        )
        self.assertEqual(len(summaries[0].teams), 2)
        self.assertEqual(summaries[0].teams[1].transition_from_previous, "confirmed_timer_reset")

    def test_scene_boundary_does_not_hold_previous_team_timer(self) -> None:
        observations = [
            raid(1, "00:44.400", time_ms=100),
            SceneObservation(
                frame_index=2,
                video_time_ms=200,
                scene="result",
                result=ResultSceneResult(outcome="defeat", ranking_point=None, battle_time_ms=None),
            ),
            raid(3, "", time_ms=300),
            raid(4, "02:58.333", time_ms=500),
        ]
        result = self.normalize(observations)
        by_frame = {record.frame_index: record for record in result.records}
        self.assertIsNone(by_frame[3].resolved_timer_ms)
        self.assertEqual(by_frame[3].resolution_method, "pre_start_unresolved")
        summaries = aggregate_observations(
            result.observations,
            normalization_config=RaidNormalizationConfig(timer_max_ms=180_000),
        )
        self.assertEqual(sum(len(summary.teams) for summary in summaries), 2)

    def test_raid_02_frozen_post_result_timer_belongs_to_new_team_pre_start(self) -> None:
        observations = [
            raid(1, "00:44.400", time_ms=100),
            SceneObservation(
                frame_index=2,
                video_time_ms=200,
                scene="result",
                result=ResultSceneResult(outcome="defeat", ranking_point=None, battle_time_ms=None),
            ),
            raid(3, "00:44.400", time_ms=300),
            raid(4, "00:44.400", time_ms=500),
            raid(5, "02:58.333", time_ms=700),
            raid(6, "02:58.000", time_ms=900),
            raid(7, "02:57.666", time_ms=1100),
        ]
        result = self.normalize(observations)
        by_frame = {record.frame_index: record for record in result.records}
        self.assertEqual(by_frame[3].resolution_method, "pre_start_unresolved")
        self.assertEqual(by_frame[5].reset_status, "scene_start")
        summaries = aggregate_observations(
            result.observations,
            normalization_config=RaidNormalizationConfig(timer_max_ms=180_000),
        )
        self.assertEqual(sum(len(summary.teams) for summary in summaries), 2)
        self.assertEqual(summaries[0].teams[1].started_at_frame_index, 3)
        self.assertEqual(summaries[0].teams[1].raid_timeline[-1].raid_timer_text, "02:57.666")


if __name__ == "__main__":
    unittest.main()
