from __future__ import annotations

from types import SimpleNamespace
import unittest

import numpy as np

from kronos_analyzer.inference_layers import Detection
from kronos_analyzer.thumbnail_roster import (
    ThumbnailPortraitCandidate,
    ThumbnailRosterAnalyzer,
    ThumbnailRosterConfig,
    non_maximum_suppression,
    reconstruct_team_layouts,
)


def candidate(
    slot: int,
    *,
    row: int = 0,
    offset_x: float = 0.0,
    confidence: float = 0.9,
    detection_index: int | None = None,
) -> ThumbnailPortraitCandidate:
    x1 = offset_x + 10.0 + slot * 25.0
    y1 = 10.0 + row * 40.0
    return ThumbnailPortraitCandidate(
        detection_index=slot if detection_index is None else detection_index,
        box=(x1, y1, x1 + 20.0, y1 + 20.0),
        confidence=confidence,
    )


def predictor_output(crops):
    return SimpleNamespace(
        embeddings=np.tile(
            np.asarray([[1.0, 0.0]], dtype=np.float32),
            (len(crops), 1),
        ),
        empty_probabilities=np.zeros(len(crops), dtype=np.float32),
        star_state_probabilities=np.tile(
            np.asarray(
                [[0.01, 0.01, 0.01, 0.01, 0.01, 0.02, 0.03, 0.80, 0.05, 0.05]],
                dtype=np.float32,
            ),
            (len(crops), 1),
        ),
    )


def recognize_embeddings(embeddings):
    return tuple(
        SimpleNamespace(
            character_id=f"Character_{index}",
            similarity=0.8,
            similarity_margin=0.4,
            top_matches=(
                SimpleNamespace(
                    rank=1,
                    character_id=f"Character_{index}",
                    similarity=0.8,
                ),
            ),
        )
        for index in range(len(embeddings))
    )


class ThumbnailRosterLayoutTests(unittest.TestCase):
    def test_nms_removes_overlapping_lower_confidence_box(self) -> None:
        candidates = (
            candidate(0, confidence=0.9, detection_index=1),
            ThumbnailPortraitCandidate(2, (11.0, 10.0, 31.0, 30.0), 0.4),
            candidate(1, confidence=0.8, detection_index=3),
        )

        result = non_maximum_suppression(candidates, 0.5)

        self.assertEqual([item.detection_index for item in result], [1, 3])

    def test_weak_candidates_only_fill_lattice_aligned_missing_slots(self) -> None:
        config = ThumbnailRosterConfig()
        candidates = [
            candidate(slot, confidence=0.9, detection_index=slot)
            for slot in (0, 1, 4, 5)
        ]
        candidates.extend(
            [
                candidate(2, confidence=0.16, detection_index=20),
                candidate(3, confidence=0.20, detection_index=21),
                ThumbnailPortraitCandidate(22, (500.0, 10.0, 520.0, 30.0), 0.24),
            ]
        )

        layouts = reconstruct_team_layouts(candidates, config)

        self.assertEqual(len(layouts), 1)
        self.assertEqual(
            [item.detection_index if item is not None else None for item in layouts[0].slots],
            [0, 1, 20, 21, 4, 5],
        )

    def test_missing_detection_remains_an_explicit_sixth_slot(self) -> None:
        config = ThumbnailRosterConfig()
        candidates = [
            candidate(slot, confidence=0.9, detection_index=slot)
            for slot in (0, 1, 2, 4, 5)
        ]

        layouts = reconstruct_team_layouts(candidates, config)

        self.assertEqual(len(layouts), 1)
        self.assertEqual(len(layouts[0].slots), 6)
        self.assertIsNone(layouts[0].slots[3])

    def test_weak_edge_candidate_breaks_translated_lattice_tie(self) -> None:
        config = ThumbnailRosterConfig()
        candidates = [
            candidate(slot, confidence=0.9, detection_index=slot)
            for slot in (0, 1, 3, 4)
        ]
        candidates.extend(
            [
                candidate(2, confidence=0.20, detection_index=20),
                candidate(5, confidence=0.16, detection_index=21),
            ]
        )

        layouts = reconstruct_team_layouts(candidates, config)

        self.assertEqual(
            [item.detection_index if item is not None else None for item in layouts[0].slots],
            [0, 1, 20, 3, 4, 21],
        )

    def test_same_height_multiple_columns_become_separate_teams(self) -> None:
        config = ThumbnailRosterConfig()
        candidates = [
            candidate(slot, offset_x=offset, detection_index=column * 10 + slot)
            for column, offset in enumerate((0.0, 300.0))
            for slot in range(6)
        ]

        layouts = reconstruct_team_layouts(candidates, config)

        self.assertEqual(len(layouts), 2)
        self.assertEqual([layout.column_index for layout in layouts], [0, 1])
        self.assertTrue(all(len(layout.slots) == 6 for layout in layouts))


class ThumbnailRosterAnalyzerTests(unittest.TestCase):
    def test_analyzer_marks_geometry_recovered_and_recognized_slots(self) -> None:
        detections = [
            Detection(
                x1=item.box[0],
                y1=item.box[1],
                x2=item.box[2],
                y2=item.box[3],
                confidence=item.confidence,
                class_id=0,
                class_name="portrait",
            )
            for item in [
                candidate(slot, confidence=0.9 if slot != 2 else 0.16)
                for slot in range(6)
            ]
        ]
        detector = SimpleNamespace(predict=lambda image: detections)
        predictor = SimpleNamespace(
            predict_batch=predictor_output
        )

        analyzer = ThumbnailRosterAnalyzer(
            detector,
            predictor,
            SimpleNamespace(recognize_embeddings=recognize_embeddings),
        )

        result = analyzer.analyze(np.zeros((50, 170, 3), dtype=np.uint8))

        self.assertEqual(len(result.teams), 1)
        self.assertEqual([slot.state for slot in result.teams[0].slots], ["recognized"] * 6)
        self.assertEqual(result.teams[0].slots[2].detection_strength, "recovered")
        self.assertEqual(result.teams[0].slots[2].star_state, "blue_3")
        self.assertAlmostEqual(result.teams[0].slots[2].star_confidence, 0.8)
        self.assertAlmostEqual(result.teams[0].slots[2].star_margin, 0.75)
        self.assertEqual(len(result.teams[0].slots[2].star_predictions), 10)
        self.assertFalse(result.yolo_fallback_attempted)
        self.assertEqual(result.normal_proposal_count, 6)

    def test_empty_normal_pass_does_not_retry_when_fallback_is_disabled(self) -> None:
        calls = []

        def detect(image):
            calls.append(image.shape)
            return []

        analyzer = ThumbnailRosterAnalyzer(
            SimpleNamespace(predict=detect),
            SimpleNamespace(predict_batch=predictor_output),
            SimpleNamespace(recognize_embeddings=recognize_embeddings),
        )

        result = analyzer.analyze(np.zeros((50, 170, 3), dtype=np.uint8))

        self.assertEqual(calls, [(50, 170, 3)])
        self.assertFalse(result.yolo_fallback_attempted)
        self.assertEqual(result.proposal_count, 0)

    def test_existing_normal_team_skips_enabled_fallback(self) -> None:
        calls = []

        def detect(image):
            calls.append(image.shape)
            return [
                Detection(
                    x1=item.box[0],
                    y1=item.box[1],
                    x2=item.box[2],
                    y2=item.box[3],
                    confidence=0.9,
                    class_id=0,
                    class_name="portrait",
                )
                for item in (candidate(slot) for slot in range(6))
            ]

        analyzer = ThumbnailRosterAnalyzer(
            SimpleNamespace(predict=detect),
            SimpleNamespace(predict_batch=predictor_output),
            SimpleNamespace(recognize_embeddings=recognize_embeddings),
            ThumbnailRosterConfig(retry_on_failed_layout_canvas=True),
        )

        result = analyzer.analyze(np.zeros((50, 170, 3), dtype=np.uint8))

        self.assertEqual(calls, [(50, 170, 3)])
        self.assertFalse(result.yolo_fallback_attempted)
        self.assertEqual(result.normal_proposal_count, 6)
        self.assertEqual(len(result.teams), 1)

    def test_failed_normal_layout_uses_2k_canvas_and_maps_boxes_back(self) -> None:
        calls = []
        original_height = 50
        original_width = 170
        canvas_width = 2560
        canvas_height = 1440
        offset_x = (canvas_width - original_width) // 2
        offset_y = (canvas_height - original_height) // 2

        def detect(image):
            calls.append(image.shape)
            if image.shape[:2] == (original_height, original_width):
                return [
                    Detection(
                        x1=item.box[0],
                        y1=item.box[1],
                        x2=item.box[2],
                        y2=item.box[3],
                        confidence=item.confidence,
                        class_id=0,
                        class_name="portrait",
                    )
                    for item in (candidate(slot) for slot in range(2))
                ]
            self.assertEqual(image.shape, (canvas_height, canvas_width, 3))
            self.assertTrue(np.all(image[0, 0] == 0))
            self.assertTrue(np.all(image[offset_y, offset_x] == 99))
            return [
                Detection(
                    x1=item.box[0] + offset_x,
                    y1=item.box[1] + offset_y,
                    x2=item.box[2] + offset_x,
                    y2=item.box[3] + offset_y,
                    confidence=item.confidence,
                    class_id=0,
                    class_name="portrait",
                )
                for item in (candidate(slot) for slot in range(6))
            ]

        analyzer = ThumbnailRosterAnalyzer(
            SimpleNamespace(predict=detect),
            SimpleNamespace(predict_batch=predictor_output),
            SimpleNamespace(recognize_embeddings=recognize_embeddings),
            ThumbnailRosterConfig(
                retry_on_failed_layout_canvas=True,
                fallback_canvas_width=canvas_width,
                fallback_canvas_height=canvas_height,
            ),
        )

        result = analyzer.analyze(
            np.full((original_height, original_width, 3), 99, dtype=np.uint8)
        )

        self.assertEqual(
            calls,
            [
                (original_height, original_width, 3),
                (canvas_height, canvas_width, 3),
            ],
        )
        self.assertTrue(result.yolo_fallback_attempted)
        self.assertEqual(result.normal_raw_detection_count, 2)
        self.assertEqual(result.normal_proposal_count, 2)
        self.assertEqual(result.proposal_count, 6)
        self.assertEqual(len(result.teams), 1)
        self.assertEqual(
            [slot.box for slot in result.teams[0].slots],
            [(10 + slot * 25, 10, 30 + slot * 25, 30) for slot in range(6)],
        )


if __name__ == "__main__":
    unittest.main()
