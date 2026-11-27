from __future__ import annotations

from collections import Counter
import json
import unittest

from kronos_analyzer.roster_review.evidence import SegmentEvidence, VideoEvidence
from kronos_analyzer.roster_review.join import load_join
from kronos_analyzer.roster_review.signals import (
    ExternalSources,
    SignalContext,
    ThumbnailReading,
    thumbnail_signal,
)
from kronos_analyzer.roster_review.web import (
    _render_source_choice,
    _sources_disagree,
    _order_pills,
)
from kronos_analyzer.thumbnail_analysis import ThumbnailAnalysisSlot, ThumbnailAnalysisTeam

JOIN = load_join()
TEAM = ["10000", "13006", "13005", "16000", "10004", "10006"]


def claims(**by_signal: list[str]) -> dict[str, list[dict]]:
    return {signal: [{"sid": sid, "rank": rank} for rank, sid in enumerate(sids, start=1)]
            for signal, sids in by_signal.items()}


class SourceChoiceTests(unittest.TestCase):
    def test_agreeing_sources_show_nothing(self) -> None:
        self.assertEqual(_render_source_choice(JOIN, claims(thumbnail=TEAM, character_select=TEAM)), "")

    def test_cards_missing_students_is_not_disagreement(self) -> None:
        # Cards are positive-only: seeing four of six is expected.
        self.assertEqual(_render_source_choice(JOIN, claims(thumbnail=TEAM, cards=TEAM[:4])), "")

    def test_cards_naming_an_outsider_is_disagreement(self) -> None:
        self.assertTrue(_sources_disagree([("thumbnail", TEAM), ("cards", TEAM[:4] + ["10010"])]))

    def test_differing_sources_offer_each_roster(self) -> None:
        select = TEAM[:5] + ["10010"]
        markup = _render_source_choice(JOIN, claims(thumbnail=TEAM, character_select=select))
        self.assertIn("sources differ", markup)
        self.assertIn(f'data-sids="{" ".join(TEAM)}"', markup)
        self.assertIn(f'data-sids="{" ".join(select)}"', markup)
        # Iori (thumbnail only) and Shiroko (formation only) are the disputed pair.
        self.assertEqual(markup.count('class="who differs"'), 2)


class ThumbnailOrderTests(unittest.TestCase):
    def test_pill_only_when_flagged(self) -> None:
        def scans(evidence):
            return {"thumbnail": [{"evidence_json": json.dumps(evidence)}]}
        self.assertEqual(_order_pills(scans({"order_mismatch": False})), "")
        self.assertEqual(_order_pills({}), "")
        pill = _order_pills(scans({"order_mismatch": True, "reading_rank": 3, "play_rank": 2}))
        self.assertIn("thumbnail order differs: listed 4, played 3", pill)

    def test_signal_carries_l1_order_flag_for_its_segment(self) -> None:
        segment = SegmentEvidence(
            video_id="v", start_frame=10, end_frame=20, attempt_seen=1, team_seen=0, start_ms=0, end_ms=0,
            result_outcome=None, transition_kind=None, roster_json=None, card_counts=Counter(),
            card_confidence={}, card_detection_total=0, select_episode=None, select_episode_ms=None,
            select_frame_count=0)
        video = VideoEvidence("v", "", None, None, None, (segment,), artifact_path="v.analysis.duckdb")
        slots = tuple(ThumbnailAnalysisSlot(
            slot_index=index, state="recognized", character_id="x", student_id=sid,
            identity_resolution_status="resolved", identity_resolution_method="dev_name", box=None,
            detection_index=None, detection_strength=None, yolo_confidence=None, empty_probability=None,
            similarity=0.9, similarity_margin=0.4, accepted=True, rejection_reason=None, star_state=None,
            star_color=None, star_value=None, star_confidence=None, star_margin=None, top_matches=(),
            star_predictions=()) for index, sid in enumerate(TEAM))
        team = ThumbnailAnalysisTeam(3, 1, 1, (0.0, 0.0, 1.0, 1.0), "complete", slots)
        sources = ExternalSources()
        sources._thumbnail_cache["v"] = ThumbnailReading(
            analysis_id="a", association_status="roster_overlap_partial", teams=(team,),
            by_segment={segment.key: team}, problems=(),
            decisions={(1, 0): {"overlap": 6, "margin": 6, "reading_rank": 1, "play_rank": 0,
                                "order_mismatch": True}},
            order_mismatch=True)
        segment_claim = thumbnail_signal(SignalContext(JOIN, video, segment, sources))
        self.assertTrue(segment_claim.evidence["order_mismatch"])
        self.assertEqual((segment_claim.evidence["alignment_overlap"], segment_claim.evidence["play_rank"]), (6, 0))
        video_claim = thumbnail_signal(SignalContext(JOIN, video, None, sources))
        self.assertTrue(video_claim.evidence["order_mismatch"])


if __name__ == "__main__":
    unittest.main()
