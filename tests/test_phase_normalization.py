from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kronos_analyzer.phase_normalization import aggregate_observations  # noqa: E402
from kronos_analyzer.raid import RaidResult  # noqa: E402
from kronos_analyzer.result import ResultSceneResult  # noqa: E402
from kronos_analyzer.session_aggregator import (  # noqa: E402
    RaidFieldCandidateEvidence,
    RaidFieldEvidence,
    SceneObservation,
)


def raid(frame: int, timer: str, hp: int | None, total: int | None = 1000, cost: int | None = None):
    return SceneObservation(frame, frame * 100, "raid", raid=RaidResult(hp, total, timer, cost))


def evidenced_raid(
    frame: int,
    timer: str,
    *,
    emitted_hp: int,
    primary_hp: int,
    total: int,
    selected_source: str,
    primary_issue: str | None = None,
    primary_total: int | None = None,
) -> SceneObservation:
    return SceneObservation(
        frame,
        frame * 100,
        "raid",
        raid=RaidResult(emitted_hp, total, timer),
        raid_field_evidence={
            "boss_hp": RaidFieldEvidence(
                primary=RaidFieldCandidateEvidence(
                    value=[primary_hp, total if primary_total is None else primary_total],
                    confidence=0.95,
                    issue=primary_issue,
                ),
                fallback=None,
                selected_source=selected_source,  # type: ignore[arg-type]
                final_value=[emitted_hp, total],
            )
        },
    )


def result(frame: int, outcome: str, time: int | None = None):
    return SceneObservation(frame, frame * 100, "result", result=ResultSceneResult(outcome, 10 if outcome == "victory" else None, time))


class PhaseNormalizationTests(unittest.TestCase):
    def setUp(self) -> None:
        patcher = patch("kronos_analyzer.session_aggregator._load_student_names", return_value=[])
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_defeat_then_timer_reset_then_victory_is_one_attempt(self) -> None:
        summaries = aggregate_observations([
            raid(1, "00:50.000", 1000), raid(2, "00:49.000", 700), result(3, "defeat", 42_400),
            raid(4, "00:55.000", 700), raid(5, "00:54.000", 200), result(6, "victory", 121_866),
        ])
        self.assertEqual(len(summaries), 1)
        summary = summaries[0]
        self.assertEqual([team.result_outcome for team in summary.teams], ["defeat", "victory"])
        self.assertEqual(summary.total_known_team_battle_time_ms, 164_266)
        self.assertTrue(summary.completion_inferred)
        self.assertEqual(summary.session_final_damage, 1000)

    def test_duplicate_timer_cost_and_isolated_digit_drop_are_normalized(self) -> None:
        summary = aggregate_observations([
            raid(1, "00:50.000", 1000), raid(2, "00:50.000", 1000, 1000, 3),
            raid(3, "00:49.000", 6), raid(4, "00:48.000", 1000), result(5, "victory", 1),
        ])[0]
        ticks = summary.teams[0].raid_timeline
        self.assertEqual(ticks[1].cost, 3)
        self.assertEqual(ticks[2].boss_remaining_hp, 1000)
        # The recovery confirms that the 6 was a digit-drop outlier.
        self.assertEqual(summary.teams[0].exit_hp, 0)

    def test_repeated_digit_loss_then_recovery_never_zig_zags(self) -> None:
        observations = [
            evidenced_raid(1, "00:50.000", emitted_hp=30_933_709, primary_hp=30_933_709, total=50_000_000, selected_source="primary"),
            evidenced_raid(2, "00:49.000", emitted_hp=309_061, primary_hp=309_061, total=50_000_000, selected_source="primary"),
            evidenced_raid(3, "00:48.000", emitted_hp=309_000, primary_hp=309_000, total=50_000_000, selected_source="primary"),
            evidenced_raid(4, "00:47.000", emitted_hp=309_000, primary_hp=30_800_000, total=50_000_000, selected_source="held_last_valid", primary_issue="remaining_hp_increased"),
            evidenced_raid(5, "00:46.000", emitted_hp=309_000, primary_hp=30_700_000, total=50_000_000, selected_source="held_last_valid", primary_issue="remaining_hp_increased"),
            evidenced_raid(6, "00:45.000", emitted_hp=309_000, primary_hp=30_600_000, total=50_000_000, selected_source="held_last_valid", primary_issue="remaining_hp_increased"),
        ]

        ticks = aggregate_observations(observations)[0].teams[0].raid_timeline

        values = [tick.boss_remaining_hp for tick in ticks]
        self.assertEqual(
            values,
            [30_933_709, 30_933_709, 30_933_709, 30_800_000, 30_700_000, 30_600_000],
        )
        self.assertEqual(
            [tick.hp_evidence_status for tick in ticks[1:3]],
            ["rejected_non_monotonic", "rejected_non_monotonic"],
        )
        self.assertTrue(
            all(current <= previous for previous, current in zip(values, values[1:]))
        )

    def test_every_frame_is_preserved_even_for_equivalent_timer_texts(self) -> None:
        summary = aggregate_observations([
            raid(1, "0:50.100", 1000), raid(2, "00:50.100", 999, 1000, 3),
            result(3, "victory", 1),
        ])[0]
        self.assertEqual(len(summary.teams[0].raid_timeline), 2)
        self.assertEqual(summary.teams[0].raid_timeline[1].cost, 3)

    def test_eof_drop_is_kept_when_it_is_monotonic(self) -> None:
        summary = aggregate_observations([
            raid(1, "00:50.000", 1000), raid(2, "00:49.000", 500),
        ])[0]
        tick = summary.teams[0].raid_timeline[-1]
        self.assertEqual(tick.boss_remaining_hp, 500)
        self.assertEqual(tick.hp_evidence_status, "accepted_primary")

    def test_invalid_total_evidence_cannot_create_a_false_terminal_drop(self) -> None:
        observations = [
            evidenced_raid(
                1,
                "02:42.000",
                emitted_hp=102_192_706,
                primary_hp=102_192_706,
                total=240_000_000,
                selected_source="primary",
            ),
            evidenced_raid(
                2,
                "02:41.300",
                emitted_hp=102_192_706,
                primary_hp=4_188_886,
                primary_total=6_000_000,
                total=240_000_000,
                selected_source="held_last_valid",
                primary_issue="total_hp_changed",
            ),
            evidenced_raid(
                3,
                "02:34.266",
                emitted_hp=32_428,
                primary_hp=32_428,
                primary_total=2_400_000_001,
                total=240_000_000,
                selected_source="primary",
            ),
        ]

        team = aggregate_observations(observations)[0].teams[0]

        self.assertEqual(
            [tick.boss_remaining_hp for tick in team.raid_timeline],
            [102_192_706, 102_192_706, 102_192_706],
        )
        self.assertEqual(
            [tick.hp_evidence_status for tick in team.raid_timeline[1:]],
            ["rejected_invalid_evidence", "rejected_invalid_evidence"],
        )
        self.assertEqual(team.damage, 0)

    def test_large_matching_total_drop_is_preserved(self) -> None:
        observations = [
            evidenced_raid(
                1,
                "02:42.000",
                emitted_hp=110_000_000,
                primary_hp=110_000_000,
                total=240_000_000,
                selected_source="primary",
            ),
            evidenced_raid(
                2,
                "02:41.800",
                emitted_hp=20_000_000,
                primary_hp=20_000_000,
                total=240_000_000,
                selected_source="primary",
            ),
            evidenced_raid(
                3,
                "02:41.600",
                emitted_hp=19_900_000,
                primary_hp=19_900_000,
                total=240_000_000,
                selected_source="primary",
            ),
            evidenced_raid(
                4,
                "02:41.400",
                emitted_hp=19_800_000,
                primary_hp=19_800_000,
                total=240_000_000,
                selected_source="primary",
            ),
        ]

        team = aggregate_observations(observations)[0].teams[0]

        self.assertEqual(team.exit_hp, 19_800_000)
        self.assertEqual(team.damage, 90_200_000)

    def test_increase_inside_team_does_not_create_phase(self) -> None:
        summary = aggregate_observations([
            raid(1, "00:50.000", 1000), raid(2, "00:49.000", 10),
            raid(3, "00:48.000", 900, 900), raid(4, "00:47.000", 890, 900), raid(5, "00:46.000", 880, 900),
            result(6, "victory", 1),
        ])[0]
        self.assertEqual(len(summary.raid_phases), 1)
        normalized = [tick.boss_remaining_hp for tick in summary.teams[0].raid_timeline]
        self.assertEqual(normalized, [None, None, 900, 890, 880])

    def test_lone_full_hp_frame_at_team_start_is_not_entry_hp(self) -> None:
        summary = aggregate_observations([
            raid(1, "00:50.000", 1000), raid(2, "00:49.000", 600), result(3, "defeat", 10_000),
            raid(4, "00:55.000", 1000), raid(5, "00:55.000", 600), raid(6, "00:55.000", 600),
            raid(7, "00:55.000", 600), raid(8, "00:54.000", 500), result(9, "defeat", 10_000),
        ])[0]
        second = summary.teams[1]
        self.assertEqual(second.entry_hp, 600)
        self.assertEqual(second.damage, 100)
        self.assertEqual(second.raid_timeline[0].hp_evidence_status, "rejected_unconfirmed_entry")

    def test_full_hp_entry_repeated_by_following_frames_is_kept(self) -> None:
        summary = aggregate_observations([
            raid(1, "00:50.000", 1000), raid(2, "00:50.000", 1000), raid(3, "00:49.000", 600),
            raid(4, "00:48.000", 600), raid(5, "00:47.000", 600), result(6, "defeat", 10_000),
        ])[0]
        self.assertEqual(summary.teams[0].entry_hp, 1000)

    def test_eof_is_retained_as_incomplete(self) -> None:
        summary = aggregate_observations([raid(1, "00:50.000", 1000)])[0]
        self.assertEqual(summary.attempt_status, "incomplete")
        self.assertIn("missing_result_scene", summary.warnings)


if __name__ == "__main__":
    unittest.main()
