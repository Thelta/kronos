from __future__ import annotations

import sys
import unittest
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[1] / "packages" / "kronos-train" / "src"
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from kronos_train.battle_cost_model import (  # noqa: E402
    BATTLE_COST_CLASS_COUNT, battle_cost_parameter_count, build_battle_cost_model,
    class_id_for_value, value_for_class_id,
)


class BattleCostModelTests(unittest.TestCase):
    def test_direct_label_mapping_covers_negative22_through_22(self) -> None:
        self.assertEqual((class_id_for_value(-22), class_id_for_value(0), class_id_for_value(22)), (0, 22, 44))
        self.assertEqual((value_for_class_id(0), value_for_class_id(44)), (-22, 22))
        with self.assertRaises(ValueError):
            class_id_for_value(23)

    def test_depthwise_model_shape_and_parameter_count(self) -> None:
        import torch
        model = build_battle_cost_model()
        self.assertEqual(tuple(model(torch.zeros(2, 3, 160, 192)).shape), (2, BATTLE_COST_CLASS_COUNT))
        self.assertEqual(battle_cost_parameter_count(model), 444_093)

    def test_export_pool_matches_adaptive_pool_for_fixed_feature_shape(self) -> None:
        import torch
        features = torch.randn(2, 128, 5, 6)
        expected = torch.nn.functional.adaptive_avg_pool2d(features, (4, 5))
        actual = torch.nn.functional.avg_pool2d(features, kernel_size=2, stride=1)
        torch.testing.assert_close(actual, expected)
