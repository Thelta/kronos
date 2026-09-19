from dataclasses import replace
from pathlib import Path
import unittest

from kronos_analyzer.cost_gauge_localization import CostGaugeLayout, calibrate_auto_ocr, resolve_cost_gauge


class CostGaugeLocalizationTests(unittest.TestCase):
    def setUp(self):
        self.layout = CostGaugeLayout.load(Path(__file__).resolve().parents[1] / "config/cost_gauge.normal.experimental.json")

    def test_segment_area_includes_slanted_background_and_outward_rounding(self):
        w = 284 * 1.0008001
        h = 134 * 1.0008001
        result = resolve_cost_gauge((1800-w/2, 900-h/2, 1800+w/2, 900+h/2),
                                    (2000, 1100), self.layout, anchor_kind="artwork")
        self.assertTrue(result["accepted"])
        expected = [896.3732403858307, 912.099976, 1643.4263196141693, 952.099976]
        for a, b in zip(result["gauge_xyxy"], expected):
            self.assertAlmostEqual(a, b)
        self.assertEqual(result["gauge_rounded_xyxy"], [896, 912, 1644, 953])
        self.assertAlmostEqual(result["artwork_height_scale_ratio"], 1)

    def test_calibration_reconstructs_independent_artwork_mapping(self):
        ocr = (1710., 860., 1810., 910.)
        artwork = (1680., 840., 1840., 920.)
        layout = replace(self.layout, **calibrate_auto_ocr(ocr, artwork, self.layout))
        measured = resolve_cost_gauge(artwork, (2000, 1100), layout, anchor_kind="artwork")
        inferred = resolve_cost_gauge(ocr, (2000, 1100), layout)
        self.assertEqual(inferred["gauge_xyxy"], measured["gauge_xyxy"])
        self.assertIsNone(inferred["artwork_height_scale_ratio"])

    def test_larger_canvas_does_not_change_coordinates_of_same_anchor(self):
        # This checks coordinate handling, not the game's aspect-ratio behavior.
        box = (1680., 840., 1840., 920.)
        a = resolve_cost_gauge(box, (1920, 1080), self.layout, anchor_kind="artwork")
        b = resolve_cost_gauge(box, (2560, 1600), self.layout, anchor_kind="artwork")
        self.assertEqual(a["gauge_xyxy"], b["gauge_xyxy"])

    def test_registered_raid_auto_contains_observed_bar_endpoints(self):
        result = resolve_cost_gauge((2270, 1276, 2507, 1388), (2560, 1440),
                                    self.layout, anchor_kind="artwork")
        l, t, r, b = result["crop_xyxy"]
        # Independently inspected approximate visible bar extent in raid_01.
        self.assertLessEqual(l, 1634)
        self.assertLessEqual(t, 1342)
        self.assertGreaterEqual(r, 2252)
        self.assertGreaterEqual(b, 1374)

    def test_missing_calibration_and_clipping_are_explicit(self):
        self.assertEqual(resolve_cost_gauge((100, 50, 150, 80), (200, 100),
                         replace(self.layout, ocr_width_multiplier=None))["issue"],
                         "ocr_calibration_missing")
        result = resolve_cost_gauge((100, 50, 150, 80), (200, 100), self.layout, anchor_kind="artwork")
        self.assertEqual(result["issue"], "crop_out_of_frame")
        self.assertFalse(result["accepted"])

    def test_rejects_invalid_geometry(self):
        with self.assertRaises(ValueError):
            replace(self.layout, ocr_width_multiplier=float("nan"))
        with self.assertRaises(ValueError):
            resolve_cost_gauge((0, 0, 0, 10), (100, 100), self.layout)


if __name__ == "__main__":
    unittest.main()
