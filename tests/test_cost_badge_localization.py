from __future__ import annotations

from pathlib import Path
import sys
import unittest
from types import SimpleNamespace

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kronos_analyzer.cost_badge_localization import (  # noqa: E402
    CostBadgeLocalizer,
    CostBadgeVisualAnchor,
    CostBadgeVisualAnchorTracker,
)


class CostBadgeLocalizationTests(unittest.TestCase):
    def _synthetic_frame(self, *, angle: float = 0.0) -> tuple[np.ndarray, CostBadgeVisualAnchor]:
        asset = cv2.imread(
            str(ROOT / "src" / "kronos_analyzer" / "data" / "battle_cost_bg_native.png"),
            cv2.IMREAD_UNCHANGED,
        )
        assert asset is not None
        frame = np.full((1080, 1920, 3), 45, dtype=np.uint8)
        scale, center = 0.64, (1213.0, 932.0)
        matrix = cv2.getRotationMatrix2D((asset.shape[1] / 2.0, asset.shape[0] / 2.0), angle, scale)
        matrix[:, 2] += (center[0] - asset.shape[1] / 2.0, center[1] - asset.shape[0] / 2.0)
        image = cv2.warpAffine(asset[:, :, :3], matrix, (1920, 1080))
        alpha = cv2.warpAffine(asset[:, :, 3], matrix, (1920, 1080))
        frame[alpha > 0] = image[alpha > 0]
        badge_width, badge_height = asset.shape[1] * scale, asset.shape[0] * scale
        return frame, CostBadgeVisualAnchor(
            frame_size=(1920, 1080),
            center_norm=(center[0] / 1920.0, center[1] / 1080.0),
            badge_size_norm=(badge_width / 1920.0, badge_height / 1080.0),
            sample_count=3,
        )

    def test_localizes_positive_similarity_transform_and_caches_template(self) -> None:
        frame, anchor = self._synthetic_frame()
        localizer = CostBadgeLocalizer()
        first = localizer.localize(frame, anchor)
        cached_descriptors = localizer._template_descriptors
        second = localizer.localize(frame, anchor)

        self.assertTrue(first.accepted, first.diagnostics())
        self.assertTrue(second.accepted, second.diagnostics())
        self.assertIs(localizer._template_descriptors, cached_descriptors)
        self.assertGreaterEqual(first.good_match_count, 6)
        self.assertGreaterEqual(first.inlier_count, 5)
        self.assertIsNotNone(first.badge_box)

    def test_rejects_missing_or_mismatched_anchor(self) -> None:
        frame, anchor = self._synthetic_frame()
        localizer = CostBadgeLocalizer()

        self.assertEqual(localizer.localize(frame, None).issue, "anchor_unavailable")
        mismatched = CostBadgeVisualAnchor((1280, 720), anchor.center_norm, anchor.badge_size_norm, 3)
        self.assertEqual(localizer.localize(frame, mismatched).issue, "anchor_frame_size_mismatch")

    def test_localizes_blurred_compressed_frame_and_rejects_blank_crop(self) -> None:
        frame, anchor = self._synthetic_frame()
        blurred = cv2.GaussianBlur(frame, (5, 5), 1.0)
        encoded = cv2.imencode(".jpg", blurred, [cv2.IMWRITE_JPEG_QUALITY, 70])[1]
        compressed = cv2.imdecode(encoded, cv2.IMREAD_COLOR)

        self.assertTrue(CostBadgeLocalizer().localize(compressed, anchor).accepted)
        blank = CostBadgeLocalizer().localize(np.zeros_like(frame), anchor)
        self.assertFalse(blank.accepted)
        self.assertEqual(blank.issue, "local_descriptors_missing")

    def test_rejects_implausible_rotation(self) -> None:
        frame, anchor = self._synthetic_frame(angle=18.0)
        result = CostBadgeLocalizer().localize(frame, anchor)

        self.assertFalse(result.accepted)
        self.assertEqual(result.issue, "implausible_rotation")

    def test_anchor_tracker_uses_median_and_resets_for_resolution_change(self) -> None:
        tracker = CostBadgeVisualAnchorTracker()
        labels = [
            SimpleNamespace(left=1190, top=895, right=1245, bottom=920),
            SimpleNamespace(left=1192, top=896, right=1247, bottom=921),
            SimpleNamespace(left=1290, top=995, right=1345, bottom=1020),
        ]
        for label in labels:
            tracker.update_from_label(label, (1080, 1920))
        anchor = tracker.anchor

        self.assertIsNotNone(anchor)
        assert anchor is not None
        self.assertEqual(anchor.sample_count, 3)
        self.assertLess(anchor.badge_box().center[0], 1230)
        tracker.update_from_label(labels[0], (720, 1280))
        self.assertIsNone(tracker.anchor)
        self.assertEqual(tracker.sample_count, 1)

    def test_visual_anchor_recovers_median_label_geometry(self) -> None:
        tracker = CostBadgeVisualAnchorTracker()
        labels = [
            SimpleNamespace(left=1025, top=796, right=1076, bottom=821),
            SimpleNamespace(left=1025, top=796, right=1077, bottom=821),
            SimpleNamespace(left=1032, top=800, right=1065, bottom=818),
        ]

        anchor = None
        for label in labels:
            anchor = tracker.update_from_label(label, (1080, 1920))

        self.assertIsNotNone(anchor)
        assert anchor is not None
        recovered = anchor.label_box()
        self.assertAlmostEqual(recovered.left, 1025.0)
        self.assertAlmostEqual(recovered.top, 796.0)
        self.assertAlmostEqual(recovered.right, 1076.0)
        self.assertAlmostEqual(recovered.bottom, 818.2758620689655)
