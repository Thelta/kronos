from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import unittest

from kronos_analyzer.roster_review.evidence import SegmentEvidence, VideoEvidence
from kronos_analyzer.roster_review.join import load_join
from kronos_analyzer.roster_review.signals import ExternalSources, SignalContext, description_signal
from kronos_analyzer.roster_review.web import _order_pills

JOIN = load_join()
# (portrait label, sid) for two disjoint real teams.
TEAM_A = [("Aru", "10000"), ("Mutsuki", "13006"), ("Kayoko", "13005"), ("Haruka", "16000"),
          ("Hina", "10004"), ("Iori", "10006")]
TEAM_B = [("Shiroko", "10010"), ("Hoshino", "10005"), ("Nonomi", "13004"), ("Serika", "13008"),
          ("Ayane", "23005"), ("Ako", "20008")]


def segment(start: int, team: list[tuple[str, str]] | None) -> SegmentEvidence:
    cards = Counter({f"Skill_Portrait_{label}": 10 for label, _ in team or ()})
    return SegmentEvidence(
        video_id="v", start_frame=start, end_frame=start + 9, attempt_seen=1, team_seen=start, start_ms=0,
        end_ms=0, result_outcome=None, transition_kind=None, roster_json=None, card_counts=cards,
        card_confidence={}, card_detection_total=sum(cards.values()), select_episode=None,
        select_episode_ms=None, select_frame_count=0)


def description(*teams: list[tuple[str, str]]) -> list[dict]:
    return [{"team_index": index, "header": f"Team {index + 1}",
             "members": [{"student_id": int(sid), "slot_index": slot + 1} for slot, (_, sid) in enumerate(team)]}
            for index, team in enumerate(teams)]


def claims_for(segments: list[SegmentEvidence], teams: list[dict]):
    video = VideoEvidence("v", "", None, None, None, tuple(segments))
    sources = ExternalSources(description_db=Path("prefilled"))
    sources._description_cache = {"v": teams}
    per_segment = [description_signal(SignalContext(JOIN, video, item, sources)) for item in segments]
    return per_segment, description_signal(SignalContext(JOIN, video, None, sources))


def sids(claim) -> set[str]:
    return {member.sid for member in claim.members}


class DescriptionMatchTests(unittest.TestCase):
    def test_listed_out_of_play_order_matches_by_roster_and_flags(self) -> None:
        # The author lists B first, but A was played first.
        (first, second), pool = claims_for([segment(0, TEAM_A), segment(10, TEAM_B)],
                                           description(TEAM_B, TEAM_A))
        self.assertEqual(sids(first), {sid for _, sid in TEAM_A})
        self.assertEqual(sids(second), {sid for _, sid in TEAM_B})
        self.assertEqual(first.evidence["alignment"], "roster_overlap")
        self.assertEqual((first.evidence["description_team_index"], first.evidence["alignment_overlap"]), (1, 6))
        self.assertTrue(first.evidence["order_mismatch"])
        # The whole parse stays available for the video as a candidate pool.
        self.assertEqual(pool.evidence["alignment"], "video")
        self.assertEqual(len(pool.members), 12)
        self.assertTrue(pool.evidence["order_mismatch"])

    def test_count_mismatch_and_restart_still_match(self) -> None:
        # One listed team, fielded twice; a third segment shows nothing.
        claims, pool = claims_for([segment(0, TEAM_A), segment(10, TEAM_A), segment(20, None)],
                                  description(TEAM_A))
        self.assertEqual(sids(claims[0]), sids(claims[1]))
        self.assertIsNone(claims[2])
        self.assertEqual(pool.evidence["segments_assigned"], 2)
        self.assertEqual(pool.evidence["segment_reasons"], ["assigned", "assigned", "no_roster_evidence"])

    def test_team_absent_from_description_abstains(self) -> None:
        claims, _ = claims_for([segment(0, TEAM_B)], description(TEAM_A))
        self.assertIsNone(claims[0])

    def test_order_pill_names_the_description(self) -> None:
        scans = {"description": [{"evidence_json": json.dumps(
            {"order_mismatch": True, "reading_rank": 1, "play_rank": 0})}]}
        self.assertIn("description order differs: listed 2, played 1", _order_pills(scans))


if __name__ == "__main__":
    unittest.main()
