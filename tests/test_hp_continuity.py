from types import SimpleNamespace

from kronos_analyzer.hp_continuity import (
    HPContinuityConfig,
    assess_team_continuity,
)


def team(start: int, end: int, entry: int | None, exit_hp: int | None,
         *, total: int | None = 200_000_000, phase: int | None = 1):
    return SimpleNamespace(
        started_at_frame_index=start,
        ended_at_frame_index=end,
        entry_hp=entry,
        exit_hp=exit_hp,
        total_hp=total,
        raid_timeline=[SimpleNamespace(phase_index=phase)],
    )


def test_small_boundary_difference_matches_with_combined_tolerance() -> None:
    assessment = assess_team_continuity(
        team(1, 9, 200_000_000, 100_000_000),
        team(20, 29, 99_850_000, 50_000_000),
    )

    assert assessment.status == "match"
    assert assessment.delta_hp == -150_000
    assert assessment.tolerance_hp == 200_000
    assert assessment.warning is None


def test_mismatch_reports_delta_and_frames_without_rewriting() -> None:
    previous = team(1, 9, 200_000_000, 100_000_000)
    following = team(20, 29, 91_000_000, 50_000_000)

    assessment = assess_team_continuity(previous, following)

    assert assessment.status == "mismatch"
    assert assessment.delta_hp == -9_000_000
    assert assessment.previous_frame_index == 9
    assert assessment.next_frame_index == 20
    assert "edited/showcase" in assessment.warning
    assert previous.exit_hp == 100_000_000
    assert following.entry_hp == 91_000_000


def test_incompatible_total_or_phase_is_not_compared() -> None:
    assert assess_team_continuity(
        team(1, 9, 100, 50, total=100),
        team(20, 29, 200, 150, total=200),
    ).reason == "incompatible_total_hp"
    assert assess_team_continuity(
        team(1, 9, 100, 50, total=100, phase=1),
        team(20, 29, 100, 90, total=100, phase=2),
    ).reason == "phase_transition"


def test_showcase_is_kept_out_of_main_sequence_comparisons() -> None:
    main_1 = team(1, 9, 200, 150, total=200)
    showcase = team(10, 19, 180, 100, total=200)
    main_2 = team(20, 29, 150, 90, total=200)
    reviewed_sequences = {"main": [main_1, main_2], "showcase": [showcase]}

    assessments = [
        assess_team_continuity(previous, following,
                               config=HPContinuityConfig(tolerance_absolute=0))
        for teams in reviewed_sequences.values()
        for previous, following in zip(teams, teams[1:])
    ]

    assert len(assessments) == 1
    assert assessments[0].status == "match"
