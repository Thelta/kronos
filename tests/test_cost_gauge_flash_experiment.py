"""Narrow behavioral controls for the opt-in blue-prefix experiment."""
import unittest

import numpy as np

from kronos_analyzer.cost_bar_recognition import _GeometryFit, read_cost_bar_geometry
from kronos_analyzer.cost_gauge_flash_experiment import read_cost_bar_flash_experiment


def render(cost: float, *, flash: bool = False, inconsistent: bool = False):
    image = np.full((24, 400, 3), (60, 30, 15), dtype=np.uint8)
    if flash:
        # Orange glow extends well beyond a white/blue surviving filled prefix.
        image[:, :180] = (60, 140, 250)
    image[:, :round(abs(cost)*40)] = (5, 170, 250) if cost < 0 else (250, 180, 20)
    if flash:
        image[:, :round(abs(cost)*40)] = (250, 225, 255)
    if inconsistent:
        image[4:10, :170] = (250, 225, 255)
    for x in range(40, 400, 40):
        image[:, x-2:x+2] = (50, 35, 20)
    return image, _GeometryFit(10, 40, 0, 0, 400, 24, .9, .1)


class FlashExperimentTests(unittest.TestCase):
    def test_orange_glow_with_surviving_blue_prefix(self):
        image, geometry = render(2.4, flash=True)
        baseline = read_cost_bar_geometry(image, geometry)
        result, diagnostic = read_cost_bar_flash_experiment(image, geometry)
        self.assertLess(baseline.raw_value, 0)
        self.assertEqual(diagnostic["selected"], "positive_blue_prefix")
        self.assertAlmostEqual(result.raw_value, 2.4, delta=.15)

    def test_clear_negative_and_positive_unchanged(self):
        for cost in (-1.7, -3.4, .6, 3.2, 8.5):
            with self.subTest(cost=cost):
                image, geometry = render(cost)
                baseline = read_cost_bar_geometry(image, geometry)
                result, diagnostic = read_cost_bar_flash_experiment(image, geometry)
                self.assertEqual(result, baseline)
                self.assertEqual(diagnostic["selected"], "baseline")

    def test_disagreeing_strips_do_not_override(self):
        image, geometry = render(2.4, flash=True, inconsistent=True)
        baseline = read_cost_bar_geometry(image, geometry)
        result, diagnostic = read_cost_bar_flash_experiment(image, geometry)
        self.assertEqual(result, baseline)
        self.assertGreater(diagnostic["strip_spread"], .2)


if __name__ == "__main__":
    unittest.main()
