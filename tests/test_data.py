from __future__ import annotations

import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "packages" / "kronos-train" / "src"))

from kronos_train.data import degrade_tiny_card_image, build_star_slot_indices, star_color_to_index  # noqa: E402


class DataTests(unittest.TestCase):
    def test_star_color_to_index(self) -> None:
        self.assertEqual(star_color_to_index("yellow"), 0)
        self.assertEqual(star_color_to_index("blue"), 1)
        self.assertEqual(star_color_to_index(" Blue "), 1)

    def test_build_star_slot_indices(self) -> None:
        self.assertEqual(build_star_slot_indices(star_value=3, star_color="yellow"), [1, 1, 1, 0, 0])
        self.assertEqual(build_star_slot_indices(star_value=2, star_color="blue"), [2, 2, 0, 0, 0])

    def test_unknown_star_row_targets_unknown_state_without_digit(self) -> None:
        import io
        import tempfile

        from PIL import Image

        from kronos_shared.synthetic import synthetic_row_from_dict
        from kronos_train.data import STAR_UNKNOWN_STATE_INDEX, SyntheticCardDataset, collate_samples

        payload = {
            "image_path": "card.png", "split": "train", "mode": "classification", "character_id": "CH0172",
            "portrait_path": None, "attack_type": None, "role": None, "level": 90, "star_value": None,
            "star_color": None, "assist": False, "seed": 1, "background_kind": "bright",
            "card_box": [0, 0, 224, 176], "portrait_box": [0, 0, 224, 176], "star_box": [14, 116, 57, 156],
            "star_unknown": True, "star_label": "unknown", "star_yellow_value": 5, "star_blue_value": 3,
        }
        known = dict(payload, image_path="known.png", star_value=3, star_color="blue", star_unknown=False)
        with tempfile.TemporaryDirectory() as root:
            for name in ("card.png", "known.png"):
                Image.new("RGB", (224, 176)).save(Path(root) / name)
            dataset = SyntheticCardDataset(
                rows=[synthetic_row_from_dict(payload), synthetic_row_from_dict(known)],
                dataset_root=Path(root), character_to_index={"CH0172": 0}, image_size=64,
            )
            batch = collate_samples([dataset[0], dataset[1]])

        self.assertEqual(batch["star_state_indices"].tolist(), [STAR_UNKNOWN_STATE_INDEX, 7])
        self.assertEqual(batch["auxiliary_mask"].tolist(), [True, True])
        self.assertEqual(batch["star_known_mask"].tolist(), [False, True])
        # The crossfade box still supervises the localizer.
        self.assertTrue(bool(batch["star_boxes"][0].isfinite().all()))

    def test_star_switch_opacities_give_soft_readability_targets(self) -> None:
        import tempfile

        from PIL import Image

        from kronos_shared.synthetic import synthetic_row_from_dict
        from kronos_train.data import STAR_UNKNOWN_STATE_INDEX, SyntheticCardDataset, collate_samples

        def switch(name, yellow, blue):
            return {
                "image_path": name, "split": "train", "mode": "classification", "character_id": "CH0172",
                "portrait_path": None, "attack_type": None, "role": None, "level": 90, "star_value": None,
                "star_color": None, "assist": False, "seed": 1, "background_kind": "bright",
                "card_box": [0, 0, 224, 176], "portrait_box": [0, 0, 224, 176], "star_box": [14, 116, 57, 156],
                "star_unknown": True, "star_yellow_value": 5, "star_blue_value": 3,
                "star_yellow_alpha": yellow, "star_blue_alpha": blue,
            }

        payloads = [switch("mixed.png", 0.5, 0.5), switch("mostly.png", 0.3, 0.7), switch("clear.png", 0.9, 0.1)]
        with tempfile.TemporaryDirectory() as root:
            for payload in payloads:
                Image.new("RGB", (224, 176)).save(Path(root) / payload["image_path"])
            dataset = SyntheticCardDataset(
                rows=[synthetic_row_from_dict(p) for p in payloads], dataset_root=Path(root),
                character_to_index={"CH0172": 0}, image_size=64, star_readable_low=0.5, star_readable_high=0.8,
            )
            batch = collate_samples([dataset[i] for i in range(3)])

        targets = batch["star_state_targets"]
        blue_3, yellow_5 = 7, 4
        # 50/50: fully unknown.
        self.assertAlmostEqual(float(targets[0, STAR_UNKNOWN_STATE_INDEX]), 1.0)
        # 70% blue: smoothstep(2/3) ~ 0.741 on blue 3, the rest on unknown.
        self.assertAlmostEqual(float(targets[1, blue_3]), 20 / 27, places=5)
        self.assertAlmostEqual(float(targets[1, STAR_UNKNOWN_STATE_INDEX]), 7 / 27, places=5)
        self.assertEqual(int(batch["star_state_indices"][1]), blue_3)
        # 90% yellow: past the readable bound, an ordinary yellow 5.
        self.assertAlmostEqual(float(targets[2, yellow_5]), 1.0)
        self.assertEqual(batch["star_known_mask"].tolist(), [False, False, True])
        self.assertEqual(batch["star_indices"].tolist()[2], 4)

    def test_degrade_tiny_card_image_preserves_original_size(self) -> None:
        from PIL import Image
        import random

        image = Image.new("RGB", (275, 275), color=(255, 255, 255))
        degraded = degrade_tiny_card_image(
            image,
            probability=1.0,
            sizes=[[63, 50]],
            size_jitter=0.0,
            rng=random.Random(7),
        )

        self.assertEqual(degraded.size, image.size)


if __name__ == "__main__":
    unittest.main()
