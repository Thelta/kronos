from __future__ import annotations

import random
import sys
import unittest
from importlib.util import find_spec
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "packages" / "kronos-train" / "src"))

from kronos_train.training_config import TrainConfig, config_from_dict  # noqa: E402


def noisy_image(size: int = 120):
    from PIL import Image

    rng = random.Random(3)
    image = Image.new("RGB", (size, size))
    image.putdata([(rng.randrange(256), rng.randrange(256), rng.randrange(256)) for _ in range(size * size)])
    return image


def degrade(image, **kwargs):
    from kronos_train.data import degrade_tiny_card_image

    return degrade_tiny_card_image(
        image, probability=1.0, sizes=[[40, 32]], size_jitter=0.0, rng=random.Random(11), **kwargs
    )


class CompressionTests(unittest.TestCase):
    def setUp(self) -> None:
        if find_spec("PIL") is None:
            self.skipTest("Pillow is not installed in this environment")

    def test_jpeg_applies_before_upsizing(self) -> None:
        from kronos_train import data

        calls: list[tuple[int, int]] = []
        original = data.jpeg_roundtrip

        def spy(image, quality):
            calls.append(image.size)
            return original(image, quality)

        data.jpeg_roundtrip = spy
        try:
            out = degrade(noisy_image(), jpeg_quality=[42, 82])
        finally:
            data.jpeg_roundtrip = original
        self.assertEqual(calls, [(40, 32)])
        self.assertEqual(out.size, (120, 120))

    def test_deterministic_and_differs_from_resize_only(self) -> None:
        image = noisy_image()
        first = degrade(image, jpeg_quality=[42, 82])
        again = degrade(image, jpeg_quality=[42, 82])
        plain = degrade(image, jpeg_quality=None)
        self.assertEqual(first.tobytes(), again.tobytes())
        self.assertNotEqual(first.tobytes(), plain.tobytes())

    def test_off_switch_matches_resize_only_rng_stream(self) -> None:
        image = noisy_image()
        rng = random.Random(11)
        rng.random()
        width, height = rng.choice([[40, 32]])
        rng.uniform(1.0, 1.0)
        from PIL import Image

        options = [Image.Resampling.BILINEAR, Image.Resampling.BICUBIC, Image.Resampling.LANCZOS, Image.Resampling.NEAREST]
        down, up = rng.choice(options), rng.choice(options)
        expected = image.resize((width, height), down).resize(image.size, up)
        self.assertEqual(degrade(image, jpeg_quality=None).tobytes(), expected.tobytes())
        self.assertEqual(degrade(image, jpeg_quality=[]).tobytes(), expected.tobytes())

    def test_capture_scale_helper_is_deterministic(self) -> None:
        from kronos_train.data import compress_at_capture_scale

        image = noisy_image()
        a = compress_at_capture_scale(image, width=55, quality=60)
        b = compress_at_capture_scale(image, width=55, quality=60)
        self.assertEqual(a.tobytes(), b.tobytes())
        self.assertEqual(a.size, image.size)
        self.assertNotEqual(a.tobytes(), compress_at_capture_scale(image, width=90, quality=60).tobytes())


class ConfigKnobTests(unittest.TestCase):
    def test_defaults_and_round_trip(self) -> None:
        config = TrainConfig()
        self.assertEqual(config.data.tiny_card_jpeg_quality, [42, 82])
        self.assertEqual(config.data.capture_val_widths, [55, 90])
        self.assertEqual(config.data.capture_val_quality, 60)
        restored = config_from_dict(config.to_dict())
        self.assertEqual(restored.data.tiny_card_jpeg_quality, [42, 82])

    def test_off_switch_round_trips(self) -> None:
        config = TrainConfig()
        config.data.tiny_card_jpeg_quality = None
        self.assertIsNone(config_from_dict(config.to_dict()).data.tiny_card_jpeg_quality)

    def test_sample_configs_load(self) -> None:
        import json

        for path in (ROOT / "packages" / "kronos-train" / "configs").glob("arcface_v*.sample.json"):
            payload = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(payload["data"]["tiny_card_jpeg_quality"], [42, 82], path.name)


class StarStabilityMaskTests(unittest.TestCase):
    def test_ten_state_reader_scores_only_known_rows(self) -> None:
        if find_spec("torch") is None:
            self.skipTest("torch is not installed in this environment")
        import torch

        from kronos_train.pipeline import evaluate_star_stability

        class FakeModel:
            def eval(self):
                pass

            def locate_star(self, images):
                return torch.full((images.shape[0], 4), 0.5)

            def star_forward(self, images):
                logits = torch.zeros(images.shape[0], 10)
                logits[:, 3] = 1.0  # always reads state 3
                return (logits,)

            def crop_star(self, images, box):
                return images

            def classify_star(self, crops):
                digit = torch.zeros(crops.shape[0], 5)
                digit[:, 3] = 1.0
                return digit, torch.zeros(crops.shape[0], 2)

        batch = {
            "images": torch.zeros(3, 3, 8, 8),
            "identity_indices": torch.tensor([0, 0, 0]),
            "empty_labels": torch.zeros(3),
            "non_empty_mask": torch.tensor([True, True, True]),
            "auxiliary_mask": torch.tensor([True, True, True]),
            "star_known_mask": torch.tensor([False, True, False]),
            "star_indices": torch.zeros(3, dtype=torch.long),
            "star_color_indices": torch.zeros(3, dtype=torch.long),
            "star_state_indices": torch.tensor([10, 3, 10]),
            "star_slot_indices": torch.zeros(3, 5, dtype=torch.long),
            "assist": torch.zeros(3),
            "card_boxes": torch.zeros(3, 4),
            "star_boxes": torch.zeros(3, 4),
            "rows": [None] * 3,
        }
        result = evaluate_star_stability(model=FakeModel(), loader=[batch], device=torch.device("cpu"))
        self.assertEqual(result["count"], 1.0)
        self.assertEqual(result["accuracy"], 1.0)
        self.assertEqual(result["excluded_unknown_count"], 2.0)


if __name__ == "__main__":
    unittest.main()
