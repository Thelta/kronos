from __future__ import annotations

import sys
import unittest
from importlib.util import find_spec
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "packages" / "kronos-train" / "src"))

from kronos_train.model import build_model  # noqa: E402
from kronos_train.skill_model import build_skill_model  # noqa: E402
from kronos_train.skill_training_config import SkillTrainConfig  # noqa: E402
from kronos_train.training_config import TrainConfig  # noqa: E402


class ModelTests(unittest.TestCase):
    def test_mobilenetv4_forward_with_roi_heads(self) -> None:
        if find_spec("torch") is None:
            self.skipTest("torch is not installed in this environment")
        import torch

        config = TrainConfig()
        config.model.pretrained = False
        model = build_model(config, num_classes=10)
        outputs = model(torch.randn(4, 3, 224, 224), torch.tensor([0, 1, 2, 3], dtype=torch.long))

        self.assertEqual(tuple(outputs["embedding"].shape), (4, 256))
        self.assertEqual(tuple(outputs["identity_logits"].shape), (4, 10))
        self.assertEqual(tuple(outputs["empty_logits"].shape), (4,))
        self.assertEqual(tuple(outputs["star_state_logits"].shape), (4, 10))
        self.assertEqual(tuple(outputs["assist_logits"].shape), (4,))

    def test_antialiased_star_reader_emits_consistency_view_only_in_training(self) -> None:
        if find_spec("torch") is None:
            self.skipTest("torch is not installed in this environment")
        import torch

        from kronos_train.pipeline import compute_losses, freeze_except

        config = TrainConfig()
        config.model.pretrained = False
        config.model.star_classifier = "antialiased"
        config.model.star_crop_size = 96
        config.losses.star_consistency_weight = 1.0
        model = build_model(config, num_classes=10)
        images = torch.randn(2, 3, 224, 224)
        star_boxes = torch.tensor([[30.0, 160.0, 75.0, 205.0], [32.0, 158.0, 77.0, 203.0]])
        outputs = model(images, torch.tensor([0, 1]), None, star_boxes)
        self.assertEqual(tuple(outputs["star_digit_logits_alt"].shape), (2, 5))

        batch = {
            "non_empty_mask": torch.tensor([True, True]),
            "auxiliary_mask": torch.tensor([True, True]),
            "identity_indices": torch.tensor([0, 1]),
            "empty_labels": torch.zeros(2),
            "star_indices": torch.tensor([1, 2]),
            "star_color_indices": torch.tensor([1, 1]),
            "star_state_indices": torch.tensor([6, 7]),
            "assist": torch.zeros(2),
            "star_boxes": star_boxes,
        }
        _, parts = compute_losses(config, outputs, batch)
        self.assertGreater(parts["star_consistency_loss"], 0.0)

        model.eval()
        with torch.no_grad():
            self.assertNotIn("star_digit_logits_alt", model(images))

        frozen = freeze_except(model, ["star_classifier_encoder", "star_digit_head", "star_color_head"])
        self.assertIn(model.backbone, frozen)
        self.assertFalse(any(p.requires_grad for p in model.star_locator_encoder.parameters()))
        self.assertTrue(all(p.requires_grad for p in model.star_digit_head.parameters()))

    def test_unknown_star_state_adds_eleventh_logit_and_trains_on_unknown_rows(self) -> None:
        if find_spec("torch") is None:
            self.skipTest("torch is not installed in this environment")
        import torch

        from kronos_train.pipeline import compute_losses, derive_star_predictions, star_state_label

        config = TrainConfig()
        config.model.pretrained = False
        config.model.star_classifier = "antialiased"
        config.model.star_unknown_state = True
        config.losses.star_consistency_weight = 1.0
        model = build_model(config, num_classes=10)
        images = torch.randn(2, 3, 224, 224)
        star_boxes = torch.tensor([[30.0, 160.0, 75.0, 205.0], [32.0, 158.0, 77.0, 203.0]])
        outputs = model(images, torch.tensor([0, 1]), None, star_boxes)
        self.assertEqual(tuple(outputs["star_state_logits"].shape), (2, 11))
        self.assertEqual(tuple(outputs["star_state_logits_alt"].shape), (2, 11))

        batch = {
            "non_empty_mask": torch.tensor([True, True]),
            "auxiliary_mask": torch.tensor([True, True]),
            "star_known_mask": torch.tensor([False, True]),
            "identity_indices": torch.tensor([0, 1]),
            "empty_labels": torch.zeros(2),
            "star_indices": torch.tensor([0, 2]),
            "star_color_indices": torch.tensor([0, 1]),
            "star_state_indices": torch.tensor([10, 7]),
            "assist": torch.zeros(2),
            "star_boxes": star_boxes,
        }
        _, parts = compute_losses(config, outputs, batch)
        self.assertGreater(parts["star_loss"], 0.0)
        self.assertGreater(parts["star_consistency_loss"], 0.0)

        # Soft targets replace the hard index: a pure one-hot target gives the
        # same loss as the index, a split target a different one.
        from kronos_train.pipeline import star_state_loss
        logits = outputs["star_state_logits"].detach()
        hard = torch.nn.functional.one_hot(batch["star_state_indices"], 11).float()
        self.assertAlmostEqual(float(star_state_loss(logits, dict(batch, star_state_targets=hard), batch["auxiliary_mask"])),
                               float(torch.nn.functional.cross_entropy(logits, batch["star_state_indices"])), places=5)
        soft = hard.clone()
        soft[0] = 0.0
        soft[0, 7], soft[0, 10] = 0.7, 0.3
        self.assertNotAlmostEqual(float(star_state_loss(logits, dict(batch, star_state_targets=soft), batch["auxiliary_mask"])),
                                  float(star_state_loss(logits, dict(batch, star_state_targets=hard), batch["auxiliary_mask"])), places=4)

        count, color = derive_star_predictions(torch.tensor([[0.0] * 10 + [9.0], [0.0] * 7 + [9.0] + [0.0] * 3]))
        self.assertEqual(count.tolist(), [0, 3])
        self.assertEqual(color.tolist(), [2, 1])
        self.assertEqual(star_state_label(10), "unknown")

        model.eval()
        with torch.no_grad():
            logits, _ = model.star_forward(images)
        self.assertEqual(tuple(logits.shape), (2, 11))

    def test_blur_pool_is_stable_under_one_pixel_shift(self) -> None:
        if find_spec("torch") is None:
            self.skipTest("torch is not installed in this environment")
        import torch

        config = TrainConfig()
        config.model.pretrained = False
        config.model.star_classifier = "antialiased"
        blur = build_model(config, num_classes=2).star_classifier_encoder.features[3]
        # A one-pixel checkerboard aliases to a constant under plain stride 2;
        # the low-pass removes it, so shifting it by one pixel changes nothing.
        stripes = (torch.arange(16).view(1, 1, 1, 16) % 2).float().expand(1, 32, 16, 16)
        shifted = torch.roll(stripes, 1, dims=3)
        inner = (slice(None), slice(None), slice(1, -1), slice(1, -1))
        self.assertTrue(torch.allclose(blur(stripes)[inner], blur(shifted)[inner], atol=1e-6))

    def test_skill_model_forward_with_state_and_copy_heads(self) -> None:
        if find_spec("torch") is None:
            self.skipTest("torch is not installed in this environment")
        import torch
        from kronos_shared.skill_state import NATIVE_SKILL_STATE_COUNT

        config = SkillTrainConfig()
        config.model.pretrained = False
        model = build_skill_model(config, num_classes=7)
        outputs = model(torch.randn(3, 3, 224, 224), torch.tensor([0, 1, 2], dtype=torch.long))

        self.assertEqual(tuple(outputs["embedding"].shape), (3, 256))
        self.assertEqual(tuple(outputs["identity_logits"].shape), (3, 7))
        self.assertEqual(tuple(outputs["state_logits"].shape), (3, NATIVE_SKILL_STATE_COUNT))
        self.assertEqual(tuple(outputs["copy_logits"].shape), (3,))


if __name__ == "__main__":
    unittest.main()
