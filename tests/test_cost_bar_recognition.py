from __future__ import annotations

import cv2
import numpy as np
import unittest
import os
from pathlib import Path

from kronos_analyzer.cost_bar_recognition import CostBarConfig, detect_cost_bar


def _render_crop(
    *,
    padding: tuple[int, int, int, int],
    capacity: float,
    cost: float,
    pitch: int = 38,
    height: int = 28,
    cost_badge: bool = False,
    flash_washed: bool = False,
) -> np.ndarray:
    pad_left, pad_top, pad_right, pad_bottom = padding
    width = int(round(capacity * pitch))
    canvas = np.full(
        (pad_top + height + pad_bottom, pad_left + width + pad_right, 3),
        (72, 58, 48),
        dtype=np.uint8,
    )
    left, top = pad_left, pad_top
    if cost_badge:
        cv2.circle(canvas, (max(8, left - 14), top + height // 2), height, (180, 90, 18), -1)
        cv2.putText(
            canvas,
            "COST",
            (max(0, left - 46), max(12, top + height // 2)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (245, 245, 245),
            1,
            cv2.LINE_AA,
        )
    polygon = np.array(
        [[left + 3, top], [left + width, top], [left + width - 3, top + height], [left, top + height]],
        dtype=np.int32,
    )
    cv2.fillConvexPoly(canvas, polygon, (72, 50, 22))
    magnitude = abs(cost)
    front = int(round(left + magnitude * pitch))
    if magnitude > 0:
        fill_color = (245, 244, 238) if flash_washed else ((5, 165, 245) if cost < 0 else (245, 165, 5))
        fill_polygon = np.array(
            [[left + 3, top], [front, top], [front, top + height], [left, top + height]],
            dtype=np.int32,
        )
        cv2.fillConvexPoly(canvas, fill_polygon, fill_color)
    for index in range(1, int(np.ceil(capacity))):
        x = left + index * pitch
        if x >= left + width:
            break
        cv2.line(canvas, (x + 3, top), (x, top + height), (52, 39, 24), 3)
    return canvas


class CostBarRecognitionTests(unittest.TestCase):
    def test_reads_shifted_scaled_and_padded_complete_bars(self) -> None:
        cases = [
            ((18, 9, 13, 14), 10.0, 3.7, 27),
            ((72, 21, 16, 10), 10.5, 4.5, 38),
            ((9, 7, 91, 25), 11.0, 9.2, 46),
        ]
        for padding, capacity, cost, pitch in cases:
            with self.subTest(capacity=capacity, padding=padding):
                result = detect_cost_bar(
                    _render_crop(
                        padding=padding,
                        capacity=capacity,
                        cost=cost,
                        pitch=pitch,
                    )
                )
                self.assertTrue(result.accepted, result.diagnostics())
                self.assertEqual(result.capacity, capacity)
                self.assertAlmostEqual(result.value, cost, delta=0.2)

    def test_reads_negative_orange_fill(self) -> None:
        result = detect_cost_bar(
            _render_crop(padding=(35, 14, 28, 17), capacity=10.0, cost=-2.3)
        )
        self.assertTrue(result.accepted, result.diagnostics())
        self.assertEqual(result.color_state, "negative")
        self.assertEqual(result.sign_source, "bar_orange")
        self.assertAlmostEqual(result.value, -2.3, delta=0.2)

    def test_debt_with_hidden_empty_segments_over_blue_stage(self) -> None:
        # In debt the game draws only the orange segments; a bright blue stage
        # shows where the empty segments would be.  Geometry is cached from an
        # earlier normal bar, as in the tracker.
        from kronos_analyzer.cost_bar_recognition import geometry_from_detection, read_cost_bar_geometry

        padding, capacity, pitch, height = (30, 14, 24, 16), 11.0, 40, 28
        acquired = detect_cost_bar(_render_crop(padding=padding, capacity=capacity, cost=3.0, pitch=pitch))
        self.assertTrue(acquired.accepted, acquired.diagnostics())
        geometry = geometry_from_detection(acquired)
        for debt in (-5.0, -3.4):
            with self.subTest(debt=debt):
                crop = _render_crop(padding=padding, capacity=capacity, cost=debt, pitch=pitch)
                left, top = padding[0], padding[1]
                front = int(round(left + abs(debt) * pitch))
                crop[top:top + height, front:left + int(capacity * pitch)] = (235, 175, 60)  # blue floor (BGR)
                result = read_cost_bar_geometry(crop, geometry)
                self.assertTrue(result.accepted, result.diagnostics())
                self.assertEqual(result.color_state, "negative")
                self.assertAlmostEqual(result.raw_value, debt, delta=0.25)

    def test_cost_badge_and_uneven_left_padding_do_not_move_bar(self) -> None:
        result = detect_cost_bar(
            _render_crop(
                padding=(88, 23, 11, 19),
                capacity=10.5,
                cost=6.4,
                cost_badge=True,
            )
        )
        self.assertTrue(result.accepted, result.diagnostics())
        self.assertEqual(result.capacity, 10.5)
        self.assertAlmostEqual(result.value, 6.4, delta=0.2)
        assert result.bar_quad_xy is not None
        self.assertAlmostEqual(result.bar_quad_xy[0][0], 88, delta=5)

    def test_reads_flash_washed_fill_from_luminance_transition(self) -> None:
        result = detect_cost_bar(
            _render_crop(
                padding=(23, 12, 31, 14),
                capacity=10.5,
                cost=7.6,
                flash_washed=True,
            )
        )
        self.assertTrue(result.accepted, result.diagnostics())
        self.assertLess(result.color_confidence, 0.05)
        self.assertAlmostEqual(result.value, 7.6, delta=0.2)

    def test_reads_zero(self) -> None:
        result = detect_cost_bar(
            _render_crop(padding=(41, 13, 26, 11), capacity=10.0, cost=0.0)
        )
        self.assertTrue(result.accepted, result.diagnostics())
        self.assertEqual(result.value, 0.0)

    def test_rejects_crop_with_clipped_bar_end(self) -> None:
        crop = _render_crop(padding=(20, 12, 20, 12), capacity=10.0, cost=4.0)
        clipped = crop[:, :-55]
        result = detect_cost_bar(clipped)
        self.assertFalse(result.accepted, result.diagnostics())

    def test_rejects_unsegmented_blue_rectangle(self) -> None:
        image = np.full((62, 480, 3), (48, 56, 62), dtype=np.uint8)
        cv2.rectangle(image, (30, 16), (450, 47), (245, 165, 5), -1)
        result = detect_cost_bar(image)
        self.assertFalse(result.accepted, result.diagnostics())

    def test_reports_failure_instead_of_none(self) -> None:
        image = np.zeros((40, 440, 3), dtype=np.uint8)
        result = detect_cost_bar(image)
        self.assertFalse(result.accepted)
        self.assertIsNotNone(result.issue)

    def test_validates_configuration(self) -> None:
        with self.assertRaisesRegex(ValueError, "height ratios"):
            CostBarConfig(min_bar_height_ratio=0.8, max_bar_height_ratio=0.4)

    def test_progressive_washing_preserves_lattice_and_reduces_color_confidence(self) -> None:
        confidences = []
        for wash in (0.0, 0.25, 0.5, 0.75, 1.0):
            crop = _render_crop(padding=(72, 20, 17, 14), capacity=11.0, cost=7.6)
            filled = (crop[..., 0] > 200) & (crop[..., 2] < 20)
            crop[filled] = np.rint(crop[filled] * (1 - wash) + 245 * wash).astype(np.uint8)
            result = detect_cost_bar(crop)
            with self.subTest(wash=wash):
                self.assertTrue(result.accepted, result.diagnostics())
                self.assertEqual(result.capacity, 11.0)
                self.assertAlmostEqual(result.value, 7.6, delta=0.1)
                self.assertAlmostEqual(result.segment_pitch, 38, delta=0.5)
                self.assertAlmostEqual(result.bar_quad_xy[0][0], 72, delta=3)
                confidences.append(result.color_confidence)
        self.assertEqual(confidences, sorted(confidences, reverse=True))
        self.assertLess(confidences[-1], 0.02)
        self.assertGreater(confidences[0], 0.8)

    def test_zero_full_and_small_prefixes(self) -> None:
        for capacity in (10.0, 10.5, 11.0):
            for cost in (0.0, 0.1, capacity, -capacity):
                with self.subTest(capacity=capacity, cost=cost):
                    result = detect_cost_bar(_render_crop(
                        padding=(41, 13, 26, 11), capacity=capacity, cost=cost,
                    ))
                    self.assertTrue(result.accepted, result.diagnostics())
                    self.assertEqual(result.capacity, capacity)
                    self.assertAlmostEqual(result.value, cost, delta=0.1)

    def test_padding_changes_do_not_change_capacity_or_value(self) -> None:
        for padding in ((0, 0, 0, 0), (140, 15, 9, 18), (10, 25, 130, 9)):
            with self.subTest(padding=padding):
                result = detect_cost_bar(_render_crop(
                    padding=padding, capacity=11.0, cost=-2.3, cost_badge=True,
                ))
                self.assertTrue(result.accepted, result.diagnostics())
                self.assertEqual(result.capacity, 11.0)
                self.assertAlmostEqual(result.value, -2.3, delta=0.1)

    def test_structured_failure_and_input_validation(self) -> None:
        result = detect_cost_bar(np.zeros((40, 440, 3), dtype=np.uint8))
        self.assertIsNone(result.value)
        self.assertIsNone(result.raw_value)
        self.assertEqual(result.color_confidence, 0.0)
        self.assertEqual(result.sign_source, "none")
        for invalid in (np.zeros((40, 440)), np.zeros((40, 440, 3), dtype=float)):
            with self.assertRaises(ValueError):
                detect_cost_bar(invalid)


@unittest.skipUnless(os.environ.get("KRONOS_COST_BAR_CALIBRATION_ROOT"),
                     "set KRONOS_COST_BAR_CALIBRATION_ROOT to the calibration user's home")
class CostBarCalibrationTests(unittest.TestCase):
    """Opt-in real images; ordinary tests have no dependency on personal files."""

    def test_reference_crops(self) -> None:
        root = Path(os.environ["KRONOS_COST_BAR_CALIBRATION_ROOT"])
        for timestamp, expected, capacity in (("20-58-04", 4.5, 10.5),
                                               ("21-18-31", 2.9, 10.0),
                                               ("21-18-02", -2.3, 10.0)):
            paths = list((root / "Downloads").glob(f"Screenshot 2026-08-26 at {timestamp} Blue Archive*.png"))
            self.assertEqual(len(paths), 1, timestamp)
            image = cv2.imread(str(paths[0]))
            self.assertIsNotNone(image)
            with self.subTest(timestamp=timestamp):
                result = detect_cost_bar(image)
                self.assertTrue(result.accepted, result.diagnostics())
                self.assertEqual(result.capacity, capacity)
                self.assertAlmostEqual(result.value, expected, delta=0.15)

    def test_complete_washed_scene_with_varying_padding(self) -> None:
        root = Path(os.environ["KRONOS_COST_BAR_CALIBRATION_ROOT"])
        image = cv2.imread(str(root / "Desktop" / "mpv-shot0012.jpg"))
        self.assertIsNotNone(image)
        for left, top, right, bottom in ((1180, 990, 1750, 1070),
                                          (1210, 1008, 1744, 1060),
                                          (1150, 990, 1780, 1080)):
            with self.subTest(crop=(left, top, right, bottom)):
                result = detect_cost_bar(image[top:bottom, left:right])
                self.assertTrue(result.accepted, result.diagnostics())
                self.assertEqual(result.capacity, 11.0)
                self.assertAlmostEqual(result.value, 7.6, delta=0.15)
                self.assertLess(result.color_confidence, 0.2)


if __name__ == "__main__":
    unittest.main()
