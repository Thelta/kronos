"""Formation frames showing a 参加不可 slot must not feed a team's roster."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import duckdb

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kronos_analyzer.character_select import StudentResult  # noqa: E402
from kronos_analyzer.formation_frames import (  # noqa: E402
    is_deployable_formation_frame,
    select_deployed_run,
)
from kronos_analyzer.phase_normalization import aggregate_observations  # noqa: E402
from kronos_analyzer.raid import RaidResult  # noqa: E402
from kronos_analyzer.roster_review.evidence import read_video  # noqa: E402
from kronos_analyzer.session_aggregator import (  # noqa: E402
    SceneObservation,
    _aggregate_students,
    aggregate_session,
)


def student(name: str, slot: int, eligible: bool | None) -> StudentResult:
    return StudentResult(slot_index=slot, name=name, level="90", star_yellow="5",
                         star_blue=None, raw_name=name, eligible=eligible)


def select(frame: int, *students: StudentResult) -> SceneObservation:
    return SceneObservation(frame_index=frame, video_time_ms=frame * 100,
                            scene="character_select", students=list(students))


def raid(frame: int, timer: str, hp: int) -> SceneObservation:
    return SceneObservation(frame_index=frame, video_time_ms=frame * 100, scene="raid",
                            raid=RaidResult(boss_remaining_hp=hp, boss_total_hp=1000,
                                            timer=timer, cost=None, skills=[]))


# The player browses a used squad (every slot flagged, or only one) before
# settling on the squad they deploy.
USED_SQUAD = select(1, student("Izuna", 1, False), student("Rio", 2, False))
PARTLY_USED = select(2, student("Izuna", 1, True), student("Rio", 2, False))
DEPLOYED = [select(3, student("Hoshino", 1, True), student("Shiroko", 2, True)),
            select(4, student("Hoshino", 1, None), student("Shiroko", 2, True))]


class PredicateTests(unittest.TestCase):
    def test_student_results(self) -> None:
        self.assertFalse(is_deployable_formation_frame(USED_SQUAD.students))
        self.assertFalse(is_deployable_formation_frame(PARTLY_USED.students))
        self.assertTrue(is_deployable_formation_frame(DEPLOYED[1].students))

    def test_payload_dicts_and_legacy_payloads(self) -> None:
        self.assertFalse(is_deployable_formation_frame([{"eligible": True}, {"eligible": False}]))
        self.assertTrue(is_deployable_formation_frame([{"raw_name": "A"}, {"eligible": None}]))
        self.assertTrue(is_deployable_formation_frame([]))
        self.assertTrue(is_deployable_formation_frame(None))


class SessionAggregatorTests(unittest.TestCase):
    def setUp(self) -> None:
        names = patch("kronos_analyzer.session_aggregator._load_student_names",
                      return_value=["Hoshino", "Shiroko", "Izuna", "Rio"])
        names.start()
        self.addCleanup(names.stop)

    def test_ineligible_frames_are_dropped_whole_before_the_vote(self) -> None:
        # Without the filter Izuna would win slot 1 (2 of 4 frames) on a tie.
        result = _aggregate_students([USED_SQUAD, PARTLY_USED, *DEPLOYED])
        self.assertEqual([s.name for s in result], ["Hoshino", "Shiroko"])

    def test_all_ineligible_episode_yields_no_roster_and_a_warning(self) -> None:
        summary = aggregate_session([USED_SQUAD, PARTLY_USED, raid(10, "03:00.000", 1000)])
        assert summary is not None
        self.assertIsNone(summary.team_segments[0].students)
        self.assertIn("character_select_all_ineligible", summary.warnings)

    def test_mixed_episode_keeps_deployed_roster_without_warning(self) -> None:
        summary = aggregate_session([USED_SQUAD, *DEPLOYED, raid(10, "03:00.000", 1000)])
        assert summary is not None
        self.assertEqual([s.name for s in summary.team_segments[0].students],
                         ["Hoshino", "Shiroko"])
        self.assertNotIn("character_select_all_ineligible", summary.warnings)

    def test_phase_normalizer_warns_per_team(self) -> None:
        (attempt,) = aggregate_observations(
            [USED_SQUAD, raid(10, "03:00.000", 1000), raid(11, "02:59.000", 990)])
        team = attempt.team_segments[0]
        self.assertIsNone(team.students)
        self.assertIn("character_select_all_ineligible", team.warnings)
        self.assertNotIn("missing_character_select", team.warnings)


def _payload(*students: tuple[str, int, bool | None]) -> str:
    rows = []
    for name, slot, eligible in students:
        row = {"slot_index": slot, "name": name, "raw_name": name, "level": "90",
               "star_yellow": "5", "star_blue": None}
        if eligible is not None:
            row["eligible"] = eligible
        rows.append(row)
    return json.dumps({"students": rows}, ensure_ascii=False)


class EvidenceReaderTests(unittest.TestCase):
    def _artifact(self, frames: list[tuple[int, str]]) -> str:
        directory = tempfile.mkdtemp()
        path = str(Path(directory) / "vid.analysis.duckdb")
        connection = duckdb.connect(path)
        connection.execute(
            "create table frame_events (frame_index integer, video_time_ms integer, "
            "scene varchar, scene_payload_json varchar)")
        connection.execute(
            "create table raid_team_segments (attempt_index integer, team_index integer, "
            "started_frame_index integer, ended_frame_index integer, "
            "started_video_time_ms integer, ended_video_time_ms integer, "
            "result_outcome varchar, transition_kind varchar, roster_json varchar)")
        for frame, payload in frames:
            connection.execute("insert into frame_events values (?, ?, 'character_select', ?)",
                               [frame, frame * 100, payload])
        connection.execute("insert into raid_team_segments values "
                           "(1, 1, 10, 20, 1000, 2000, null, 'initial', null)")
        connection.close()
        return path

    def test_ineligible_frames_are_excluded_and_counted(self) -> None:
        path = self._artifact([
            (1, _payload(("Izuna", 1, False), ("Rio", 2, False))),
            (2, _payload(("Izuna", 1, True), ("Rio", 2, False))),
            (3, _payload(("Hoshino", 1, True), ("Shiroko", 2, True))),
            (4, _payload(("Hoshino", 1, None), ("Shiroko", 2, None))),  # legacy
        ])
        (segment,) = read_video(path).segments
        self.assertEqual(segment.ineligible_select_frames, 2)
        self.assertEqual(segment.select_frame_count, 2)
        self.assertEqual(dict(segment.slot_readings[1]), {"Hoshino": 2})
        self.assertEqual(dict(segment.slot_readings[2]), {"Shiroko": 2})

    def test_all_ineligible_episode_leaves_no_readings(self) -> None:
        path = self._artifact([(1, _payload(("Izuna", 1, False))),
                               (2, _payload(("Rio", 1, False)))])
        (segment,) = read_video(path).segments
        self.assertEqual(segment.slot_readings, {})
        self.assertEqual(segment.select_frame_count, 0)
        self.assertEqual(segment.ineligible_select_frames, 2)



def frame(t_ms: int, squad: int | None, *names: str, badge: bool = False) -> dict:
    """One select frame; the scenarios below sample every 200 ms."""
    return {
        "video_time_ms": t_ms,
        "selected_squad": squad,
        "students": [{"slot_index": slot, "raw_name": name,
                      "eligible": False if badge else True}
                     for slot, name in enumerate(names, 1)],
        "id": t_ms,
    }


def ids(frames) -> list[int]:
    return [item["id"] for item in frames]


class DeployedRunTests(unittest.TestCase):
    def test_different_known_tab_breaks_the_run(self) -> None:
        frames = [frame(0, 4, "Rio"), frame(200, 4, "Rio"),
                  frame(400, 1, "Toki"), frame(600, 1, "Toki")]
        selection = select_deployed_run(frames, editing_gap_ms=1000)
        self.assertEqual(ids(selection.frames), [400, 600])
        self.assertEqual(selection.deployed_squad, 1)
        self.assertEqual(selection.outside_run_count, 2)
        self.assertEqual(selection.used_count, 2)

    def test_editing_gap_breaks_a_run_of_the_same_tab(self) -> None:
        # 6wAdicaJYZs 1215.6-1224.0 s: squad 1 with badges, preset editor
        # (tab unknown) for 3 s, then the edited squad 1 that was deployed.
        frames = ([frame(t, 1, "Used", badge=True) for t in (0, 200, 400)]
                  + [frame(t, None) for t in range(600, 3400, 200)]
                  + [frame(t, 1, "Toki") for t in (3400, 3600, 3800)])
        selection = select_deployed_run(frames, editing_gap_ms=1000)
        self.assertEqual(ids(selection.frames), [3400, 3600, 3800])
        self.assertEqual(selection.outside_run_count, 3)
        self.assertEqual(selection.badge_dropped_count, 0)
        self.assertFalse(selection.badge_in_deployed_run)

    def test_time_without_select_frames_is_not_an_editing_gap(self) -> None:
        # 6wAdicaJYZs 8.4-9.2 s: the ticket confirmation dialog is classified
        # raid_notification, so no select frame exists; the squad is the same.
        frames = [frame(0, 1, "A"), frame(200, 1, "A"), frame(1400, 1, "A")]
        selection = select_deployed_run(frames, editing_gap_ms=1000)
        self.assertEqual(ids(selection.frames), [0, 200, 1400])

    def test_short_unknown_stretches_stay_in_the_run(self) -> None:
        frames = [frame(0, 2, "A"), frame(200, None, "A"), frame(400, 2, "A"),
                  frame(600, None, "A"), frame(800, None, "A"), frame(1000, None, "A"),
                  frame(1200, 2, "A"), frame(1400, None, "A")]
        selection = select_deployed_run(frames, editing_gap_ms=1000)
        self.assertEqual(ids(selection.frames), [0, 200, 400, 600, 800, 1000, 1200, 1400])
        self.assertEqual(selection.outside_run_count, 0)

    def test_long_unknown_tail_and_broken_run_head_are_excluded(self) -> None:
        frames = ([frame(0, 3, "B"), frame(200, None, "?"),
                   frame(400, 2, "A"), frame(600, 2, "A")]
                  + [frame(t, None, "?") for t in range(800, 2000, 200)])
        selection = select_deployed_run(frames, editing_gap_ms=1000)
        # 200 ms sits between two different tabs -> outside.  Of the six
        # trailing unknown frames the first four (800 ms) stay; the fifth
        # reaches 1000 ms unseen -> it and the rest are outside.
        self.assertEqual(ids(selection.frames), [400, 600, 800, 1000, 1200, 1400])
        self.assertEqual(selection.outside_run_count, 4)

    def test_gap_threshold_counts_unknown_frames(self) -> None:
        # 4 unknown frames: 800 ms, the run continues.  5: 1000 ms, break.
        four = ([frame(0, 4, "A"), frame(200, 4, "A")]
                + [frame(t, None) for t in range(400, 1200, 200)]
                + [frame(1200, 4, "A")])
        self.assertEqual(ids(select_deployed_run(four, editing_gap_ms=1000).frames),
                         [0, 200, 400, 600, 800, 1000, 1200])
        five = ([frame(0, 4, "A"), frame(200, 4, "A")]
                + [frame(t, None) for t in range(400, 1400, 200)]
                + [frame(1400, 4, "A")])
        self.assertEqual(ids(select_deployed_run(five, editing_gap_ms=1000).frames), [1400])

    def test_unbroken_run_keeps_a_short_fade_in(self) -> None:
        frames = [frame(0, None, "A"), frame(200, 2, "A"), frame(400, 2, "A")]
        selection = select_deployed_run(frames, editing_gap_ms=1000)
        self.assertEqual(ids(selection.frames), [0, 200, 400])

    def test_no_known_tab_falls_back_to_all_frames_then_badges(self) -> None:
        frames = [frame(0, None, "Used", badge=True), frame(200, None, "A"),
                  {"video_time_ms": 400, "students": [{"raw_name": "A"}], "id": 400}]
        selection = select_deployed_run(frames, editing_gap_ms=1000)
        self.assertFalse(selection.tab_known)
        self.assertIsNone(selection.deployed_squad)
        self.assertEqual(ids(selection.frames), [200, 400])
        self.assertEqual(selection.badge_dropped_count, 1)
        self.assertEqual(selection.outside_run_count, 0)
        self.assertFalse(selection.badge_in_deployed_run)

    def test_badges_inside_the_deployed_run_are_dropped_and_flagged(self) -> None:
        frames = [frame(0, 1, "Used", badge=True), frame(200, 1, "A"), frame(400, 1, "A")]
        selection = select_deployed_run(frames, editing_gap_ms=1000)
        self.assertEqual(ids(selection.frames), [200, 400])
        self.assertEqual(selection.badge_dropped_count, 1)
        self.assertTrue(selection.badge_in_deployed_run)
        self.assertFalse(selection.all_ineligible)

    def test_frames_without_students_still_mark_squad_switches(self) -> None:
        frames = [frame(0, 2, "B"), frame(200, 3), frame(400, 2, "A")]
        selection = select_deployed_run(frames, editing_gap_ms=1000)
        self.assertEqual(ids(selection.frames), [400])
        self.assertEqual(selection.outside_run_count, 1)  # the empty frame is not counted

    def test_aggregators_use_the_deployed_run(self) -> None:
        observations = [
            SceneObservation(frame_index=1, video_time_ms=100, scene="character_select",
                             students=[student("Izuna", 1, True)], selected_squad=4),
            SceneObservation(frame_index=2, video_time_ms=300, scene="character_select",
                             students=[student("Izuna", 1, True)], selected_squad=4),
            SceneObservation(frame_index=3, video_time_ms=500, scene="character_select",
                             students=[student("Hoshino", 1, True)], selected_squad=1),
            raid(10, "03:00.000", 1000),
        ]
        with patch("kronos_analyzer.session_aggregator._load_student_names",
                   return_value=["Hoshino", "Shiroko", "Izuna", "Rio"]):
            summary = aggregate_session(observations)
            (attempt,) = aggregate_observations([*observations, raid(11, "02:59.000", 990)])
        assert summary is not None
        self.assertEqual([s.name for s in summary.team_segments[0].students], ["Hoshino"])
        self.assertEqual(summary.team_segments[0].roster_frames["frames_outside_deployed_run"], 2)
        team = attempt.team_segments[0]
        self.assertEqual([s.name for s in team.students], ["Hoshino"])
        self.assertEqual(team.roster_frames["deployed_squad"], 1)
        self.assertNotIn("character_select_badge_in_deployed_run", team.warnings)

    def test_badge_in_deployed_run_warns(self) -> None:
        observations = [
            SceneObservation(frame_index=1, video_time_ms=100, scene="character_select",
                             students=[student("Izuna", 1, False)], selected_squad=1),
            SceneObservation(frame_index=2, video_time_ms=300, scene="character_select",
                             students=[student("Hoshino", 1, True)], selected_squad=1),
            raid(10, "03:00.000", 1000), raid(11, "02:59.000", 990),
        ]
        with patch("kronos_analyzer.session_aggregator._load_student_names",
                   return_value=["Hoshino", "Izuna"]):
            (attempt,) = aggregate_observations(observations)
        self.assertIn("character_select_badge_in_deployed_run", attempt.team_segments[0].warnings)


class EvidenceDeployedRunTests(unittest.TestCase):
    _artifact = EvidenceReaderTests._artifact

    def test_evidence_pools_only_the_deployed_run(self) -> None:
        def payload(squad, *students):
            data = json.loads(_payload(*students))
            data["selected_squad"] = squad
            return json.dumps(data, ensure_ascii=False)

        # video_time_ms = frame * 100: frames 1-2 squad 4, frame 3 squad 1
        # with a badge, 4-5 tab unknown (short), 6-7 squad 1 deployed.
        path = self._artifact([
            (1, payload(4, ("Rio", 1, True))),
            (2, payload(4, ("Rio", 1, True))),
            (3, payload(1, ("Izuna", 1, False))),
            (4, payload(None)),
            (5, payload(None)),
            (6, payload(1, ("Hoshino", 1, True))),
            (7, payload(1, ("Hoshino", 1, True))),
        ])
        (segment,) = read_video(path).segments
        self.assertEqual(dict(segment.slot_readings[1]), {"Hoshino": 2})
        self.assertEqual(segment.deployed_squad, 1)
        self.assertEqual(segment.outside_run_select_frames, 2)
        # Frame 3 is in the run (tab unseen only 300 ms): dropped by its badge.
        self.assertEqual(segment.ineligible_select_frames, 1)
        self.assertEqual(segment.select_frame_count, 2)


if __name__ == "__main__":
    unittest.main()
