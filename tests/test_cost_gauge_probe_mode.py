import unittest
from unittest.mock import patch

from tools.cost_gauge_native_probe import main


class CostGaugeProbeModeTests(unittest.TestCase):
    def test_default_routes_to_ocr_even_with_legacy_template_arguments(self):
        # A nonexistent texture must never be opened on the default path.
        with patch("tools.cost_gauge_crop_probe.main", return_value=0) as ocr:
            self.assertEqual(main([
                "--image", "frame.png", "--output", "probe",
                "--texture", "missing.png", "--search", "0", "0", "100", "100",
                "--scale-range", "0.1", "1", "--auto-ocr", "10", "20", "30", "40",
            ]), 0)
        argv = ocr.call_args.args[0]
        self.assertIn("--auto-ocr", argv)
        self.assertNotIn("--texture", argv)

    def test_template_mode_still_requires_its_assets(self):
        with patch("tools.cost_gauge_crop_probe.main") as ocr:
            with self.assertRaises(SystemExit) as raised:
                main(["--image", "frame.png", "--output", "probe", "--localization", "template"])
            self.assertEqual(raised.exception.code, 2)
            ocr.assert_not_called()
