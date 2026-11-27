from __future__ import annotations

from pathlib import Path
import sys
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kronos_analyzer import inference_layers, raid_skills  # noqa: E402
from kronos_analyzer.ort_runtime import (  # noqa: E402
    OnnxInputSignature,
    OrtRuntimeConfig,
    batch_range_profile,
)


def _signature(shape, metadata=None):
    return OnnxInputSignature(name="images", shape=tuple(shape), metadata=metadata or {})


class BatchRangeProfileTests(unittest.TestCase):
    def test_covers_one_through_max_batch(self) -> None:
        profile = batch_range_profile("images", (3, 224, 224), 32)

        self.assertEqual(profile.min_shapes, {"images": (1, 3, 224, 224)})
        self.assertEqual(profile.opt_shapes, {"images": (32, 3, 224, 224)})
        self.assertEqual(profile.max_shapes, {"images": (32, 3, 224, 224)})

    def test_rejects_invalid_bounds(self) -> None:
        with self.assertRaises(ValueError):
            batch_range_profile("images", (3, 224, 224), 0)
        with self.assertRaises(ValueError):
            batch_range_profile("images", (3, 0, 224), 8)

    def test_static_image_profile_uses_declared_item_shape(self) -> None:
        with patch.object(
            inference_layers, "inspect_onnx_input", return_value=_signature(["batch", 3, 160, 192])
        ):
            profile = inference_layers.static_image_batch_profile("cost.onnx", 16)

        self.assertEqual(profile.min_shapes, {"images": (1, 3, 160, 192)})
        self.assertEqual(profile.max_shapes, {"images": (16, 3, 160, 192)})

    def test_static_image_profile_rejects_dynamic_item_dims(self) -> None:
        with patch.object(
            inference_layers, "inspect_onnx_input", return_value=_signature(["batch", 3, "h", "w"])
        ):
            with self.assertRaises(ValueError):
                inference_layers.static_image_batch_profile("model.onnx", 8)

    def test_yolo_profile_resolves_dynamic_size_from_metadata(self) -> None:
        signature = _signature(["batch", 3, "height", "width"], {"imgsz": "[640, 640]"})
        with patch.object(inference_layers, "inspect_onnx_input", return_value=signature):
            profile = inference_layers.yolo_batch_profile("yolo.onnx", 8)

        self.assertEqual(profile.min_shapes, {"images": (1, 3, 640, 640)})
        self.assertEqual(profile.max_shapes, {"images": (8, 3, 640, 640)})


class RaidSkillAnalyzerProfileTests(unittest.TestCase):
    def _create(self, provider: str):
        configs = {}

        def capture(name):
            def layer(config, *args, **kwargs):
                configs[name] = config
                return object()

            return layer

        with (
            patch.object(raid_skills, "YOLOModelLayer", side_effect=capture("yolo")),
            patch.object(raid_skills, "SkillArcFaceLayer", side_effect=capture("arcface")),
            patch.object(raid_skills.SkillRecognizer, "from_cache", return_value=object()),
            patch.object(raid_skills, "RaidSkillAnalyzer", side_effect=lambda *args: args),
            patch.object(
                raid_skills,
                "yolo_batch_profile",
                side_effect=lambda path, size: ("yolo", size),
            ),
            patch.object(
                raid_skills,
                "static_image_batch_profile",
                side_effect=lambda path, size: ("arcface", size),
            ),
        ):
            raid_skills.create_raid_skill_analyzer(
                yolo_model_path="yolo.onnx",
                skill_model_path="skill.onnx",
                canonical_cache_path="cache.duckdb",
                runtime=OrtRuntimeConfig(preferred_provider=provider),
                yolo_max_batch_size=4,
                arcface_max_batch_size=24,
            )
        return configs

    def test_tensorrt_sessions_get_configured_batch_ranges(self) -> None:
        configs = self._create("tensorrt")

        self.assertEqual(configs["yolo"].profile, ("yolo", 4))
        self.assertEqual(configs["arcface"].profile, ("arcface", 24))

    def test_non_tensorrt_sessions_skip_profiles(self) -> None:
        configs = self._create("cuda")

        self.assertIsNone(configs["yolo"].profile)
        self.assertIsNone(configs["arcface"].profile)


if __name__ == "__main__":
    unittest.main()
