from __future__ import annotations

import unittest

import numpy as np

from kronos_analyzer.timer_ctc import decode_timer_ctc_candidates
from kronos_analyzer.timer_ctc import TimerCTCCandidate
from kronos_analyzer.timer_ctc_policy import (
    accepted_mobile_timer_ctc_candidate,
    apply_mobile_timer_ctc_evidence,
)
from kronos_analyzer.offline_runtime import MessageKey
from kronos_analyzer.raid import RaidResult
from kronos_analyzer.session_aggregator import SceneObservation


CHARACTERS = ("blank", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", ":", ".")
INDEX = {character: index for index, character in enumerate(CHARACTERS)}


def evidence(text: str) -> tuple[np.ndarray, np.ndarray]:
    tokens: list[list[int]] = []
    scores: list[list[float]] = []
    for character in text:
        tokens.append([INDEX[character], 0])
        scores.append([0.95, 0.05])
        tokens.append([0, INDEX["8"]])
        scores.append([0.99, 0.01])
    return np.asarray(tokens), np.asarray(scores, dtype=np.float32)


class TimerCTCDecoderTests(unittest.TestCase):
    def test_decodes_only_observed_grammar_path(self) -> None:
        indices, scores = evidence("02:24.033")

        candidates = decode_timer_ctc_candidates(
            indices,
            scores,
            CHARACTERS,
            timer_max_ms=180_000,
        )

        self.assertEqual(candidates[0].text, "02:24.033")
        self.assertGreater(candidates[0].mean_emission_probability, 0.9)

    def test_does_not_insert_missing_separator(self) -> None:
        indices, scores = evidence("0224.033")

        candidates = decode_timer_ctc_candidates(
            indices,
            scores,
            CHARACTERS,
            timer_max_ms=180_000,
        )

        self.assertEqual(candidates, ())

    def test_acceptance_requires_strength_and_unambiguous_margin(self) -> None:
        strong = TimerCTCCandidate("02:24.500", -0.6, 0.94)
        runner_up = TimerCTCCandidate("02:24.508", -3.5, 0.84)
        ambiguous = TimerCTCCandidate("02:24.503", -1.0, 0.93)

        self.assertIs(
            accepted_mobile_timer_ctc_candidate((strong, runner_up)),
            strong,
        )
        self.assertIsNone(
            accepted_mobile_timer_ctc_candidate((strong, ambiguous))
        )

    def test_active_overlay_changes_only_accepted_recognizer_evidence(self) -> None:
        observations = (
            SceneObservation(
                frame_index=10,
                video_time_ms=2000,
                scene="raid",
                raid=RaidResult(None, None, "02:24.633"),
            ),
            SceneObservation(
                frame_index=11,
                video_time_ms=2200,
                scene="raid",
                raid=RaidResult(None, None, "02:24.633"),
            ),
        )
        evidence_by_frame = {
            MessageKey("raid", 10): (
                TimerCTCCandidate("02:24.500", -0.6, 0.94),
                TimerCTCCandidate("02:24.508", -3.5, 0.84),
            ),
            MessageKey("raid", 11): (
                TimerCTCCandidate("02:23.000", -18.0, 0.61),
            ),
        }

        refined = apply_mobile_timer_ctc_evidence(
            observations,
            evidence_by_frame,
            stream_id="raid",
        )

        self.assertEqual(refined[0].raid.timer, "02:24.500")
        self.assertEqual(
            refined[0].raid_field_evidence["timer"].selected_source,
            "fallback",
        )
        self.assertEqual(refined[1], observations[1])
        self.assertIsNone(
            accepted_mobile_timer_ctc_candidate(
                (TimerCTCCandidate("02:23.000", -18.0, 0.61),)
            )
        )

    def test_rejects_recognizer_backed_out_of_range_timer(self) -> None:
        indices, scores = evidence("03:00.001")

        candidates = decode_timer_ctc_candidates(
            indices,
            scores,
            CHARACTERS,
            timer_max_ms=180_000,
        )

        self.assertEqual(candidates, ())


if __name__ == "__main__":
    unittest.main()
