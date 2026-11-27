from __future__ import annotations

import unittest

from kronos_analyzer.config import RosterAssociationConfig
from kronos_analyzer.roster_matching import match_teams_to_segments


def roster(*sids: str) -> frozenset[str]:
    return frozenset(sids)


# Real rosters from kNQFLbnrI_I: printed teams 1-3 run down the left column and
# 4-5 down the right, so the row-first thumbnail order is printed 1, 2, 4, 3, 5.
PRINTED = {
    1: roster("16020", "10139", "10134", "10137", "20055", "20048"),
    2: roster("10136", "10129", "10140", "10134", "20056", "20050"),
    3: roster("10096", "10138", "10007", "10001", "20057", "20059"),
    4: roster("10123", "10014", "10141", "10045", "20058", "20020"),
    5: roster("16019", "10050", "10100", "10062", "20039", "20041"),
}


class MatchThumbnailTeamsTests(unittest.TestCase):
    def test_two_column_layout_matches_by_roster_and_flags_the_order(self) -> None:
        row_first = [1, 2, 4, 3, 5]
        teams = {index: PRINTED[printed] for index, printed in enumerate(row_first)}
        # Video plays printed teams 1..5 in order. Team 1 and 2 share 10134 on
        # the thumbnail (a misrecognition), which must not confuse anything.
        segments = [PRINTED[printed] for printed in range(1, 6)]
        result = match_teams_to_segments(teams, segments)
        self.assertEqual(
            {segment + 1: row_first[team] for segment, team in result.assigned.items()},
            {1: 1, 2: 2, 3: 3, 4: 4, 5: 5},
        )
        self.assertTrue(all(decision.overlap == 6 for decision in result.segments))
        # Thumbnail lists printed 4 third but it was played fourth, and vice versa.
        self.assertTrue(result.order_mismatch)
        self.assertEqual([decision.order_mismatch for decision in result.segments],
                         [False, False, True, True, False])
        self.assertEqual((result.segments[2].reading_rank, result.segments[2].play_rank), (3, 2))

    def test_matching_order_is_not_flagged(self) -> None:
        teams = {0: PRINTED[1], 1: PRINTED[2]}
        result = match_teams_to_segments(teams, [PRINTED[1], PRINTED[2]])
        self.assertFalse(result.order_mismatch)

    def test_explicit_reading_order_drives_the_flag(self) -> None:
        teams = {0: PRINTED[1], 1: PRINTED[2]}
        result = match_teams_to_segments(teams, [PRINTED[1], PRINTED[2]], reading_order=[1, 0])
        self.assertTrue(result.order_mismatch)

    def test_unplaced_team_does_not_shift_later_order(self) -> None:
        # Team 1 never matched anything; teams 0 and 2 are still in order.
        teams = {0: PRINTED[1], 1: PRINTED[2], 2: PRINTED[3]}
        result = match_teams_to_segments(teams, [PRINTED[1], PRINTED[3]])
        self.assertEqual(result.assigned, {0: 0, 1: 2})
        self.assertFalse(result.order_mismatch)

    def test_partial_observation_still_assigns(self) -> None:
        # Cards are high-precision, low-recall: four seen students are enough.
        teams = {0: PRINTED[1], 1: PRINTED[2]}
        segments = [roster(*sorted(PRINTED[2])[:4]), roster(*sorted(PRINTED[1])[:3])]
        self.assertEqual(match_teams_to_segments(teams, segments).assigned, {0: 1, 1: 0})

    def test_more_teams_than_segments_assigns_what_matches(self) -> None:
        teams = {0: PRINTED[1], 1: PRINTED[2], 2: PRINTED[3]}
        result = match_teams_to_segments(teams, [PRINTED[3], PRINTED[1]])
        self.assertEqual(result.assigned, {0: 2, 1: 0})

    def test_one_team_covers_a_restart(self) -> None:
        # The same team fielded twice: both segments take it.
        teams = {0: PRINTED[1], 1: PRINTED[2]}
        result = match_teams_to_segments(teams, [PRINTED[1], PRINTED[1], PRINTED[2]])
        self.assertEqual(result.assigned, {0: 0, 1: 0, 2: 1})
        self.assertFalse(result.order_mismatch)

    def test_segment_without_evidence_abstains(self) -> None:
        teams = {0: PRINTED[1], 1: PRINTED[2]}
        result = match_teams_to_segments(teams, [PRINTED[1], frozenset()])
        self.assertEqual(result.assigned, {0: 0})
        self.assertEqual(result.segments[1].reason, "no_roster_evidence")

    def test_merged_segment_with_two_teams_abstains(self) -> None:
        teams = {0: PRINTED[3], 1: PRINTED[4]}
        result = match_teams_to_segments(teams, [PRINTED[3] | PRINTED[4]])
        self.assertEqual(result.assigned, {})
        decision = result.segments[0]
        self.assertEqual((decision.reason, decision.margin), ("multiple_teams", 0))
        self.assertEqual(decision.candidates, ((0, 6), (1, 6)))

    def test_narrow_margin_abstains_and_threshold_comes_from_config(self) -> None:
        # Team 1 shares five students with the segment: a near tie.
        teams = {0: PRINTED[3], 1: roster(*sorted(PRINTED[3])[:5], "99999")}
        segments = [PRINTED[3]]
        self.assertEqual(match_teams_to_segments(teams, segments).segments[0].reason, "multiple_teams")
        loose = RosterAssociationConfig(min_margin=1)
        self.assertEqual(match_teams_to_segments(teams, segments, loose).assigned, {0: 0})

    def test_weak_overlap_abstains(self) -> None:
        teams = {0: PRINTED[1]}
        segments = [roster("16020", "10139", "99999")]
        self.assertEqual(match_teams_to_segments(teams, segments).assigned, {0: 0})
        strict = RosterAssociationConfig(min_overlap=3)
        self.assertEqual(match_teams_to_segments(teams, segments, strict).segments[0].reason, "below_min_overlap")

    def test_team_without_recognized_students_cannot_be_chosen(self) -> None:
        result = match_teams_to_segments({0: frozenset()}, [PRINTED[1]])
        self.assertEqual(result.segments[0].reason, "below_min_overlap")
        self.assertEqual(result.assigned, {})


if __name__ == "__main__":
    unittest.main()
