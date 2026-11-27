from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from kronos_analyzer.model_layers import (
    ArcFaceModelConfig,
    CharacterArcFaceLayer,
    OCRModelLayer,
    SkillArcFaceLayer,
    YOLOModelConfig,
    YOLOModelLayer,
)
from kronos_analyzer.character_prediction import CharacterCardPredictor, star_state_label
from kronos_analyzer.ort_runtime import (
    OrtRuntimeConfig,
    OrtSessionBinding,
    TensorRTShapeProfile,
)


class FakeSession:
    def __init__(
        self,
        *,
        input_shape: tuple[object, ...],
        output_names: tuple[str, ...],
        metadata: dict[str, str],
        run_result,
    ) -> None:
        self._inputs = [SimpleNamespace(name="images", shape=input_shape)]
        self._outputs = [SimpleNamespace(name=name, shape=("batch", 5) if name == "state_logits" else ("batch",)) for name in output_names]
        self._metadata = SimpleNamespace(custom_metadata_map=metadata)
        self._run_result = run_result
        self.calls: list[tuple[list[str], dict[str, object]]] = []

    def get_inputs(self):
        return self._inputs

    def get_outputs(self):
        return self._outputs

    def get_modelmeta(self):
        return self._metadata

    def get_providers(self):
        return ["TensorrtExecutionProvider", "CUDAExecutionProvider"]

    def run(self, output_names, feeds):
        self.calls.append((list(output_names), dict(feeds)))
        return self._run_result(output_names, feeds)


def binding(session: FakeSession) -> OrtSessionBinding:
    return OrtSessionBinding(
        session=session,
        model_path=Path("model.onnx"),
        model_sha256="hash",
        active_providers=("TensorrtExecutionProvider", "CUDAExecutionProvider"),
        engine_cache_path=Path("cache/engine"),
        timing_cache_path=Path("cache/timing"),
    )


def arcface_metadata(kind: str, image_size: int = 2) -> dict[str, str]:
    return {
        **({"skill_state_contract_version": "1", "native_skill_states": '["normal", "flash", "dim_gauge", "disabled_gauge", "empty"]'} if kind == "skill" else {}),
        "model_kind": kind,
        "image_size": str(image_size),
        "input_layout": "NCHW",
        "input_color": "RGB",
        "input_mean": "[0.0,0.0,0.0]",
        "input_std": "[1.0,1.0,1.0]",
    }


class ModelLayerTests(unittest.TestCase):
    def test_claimed_runtime_rejects_inference_and_release_from_other_thread(self) -> None:
        session = FakeSession(
            input_shape=("batch", 3, 2, 2),
            output_names=(
                "embedding",
                "identity_logits",
                "empty_logits",
                "star_state_logits",
                "assist_logits",
            ),
            metadata=arcface_metadata("character"),
            run_result=lambda output_names, feeds: [np.zeros((1, 2), dtype=np.float32)],
        )
        layer = CharacterArcFaceLayer(
            ArcFaceModelConfig(Path("character.onnx")),
            binding=binding(session),
        )
        layer.claim_runtime_owner()
        with ThreadPoolExecutor(max_workers=1) as executor:
            inference_error = executor.submit(
                layer.embed,
                np.zeros((2, 2, 3), dtype=np.uint8),
            ).exception()
            release_error = executor.submit(layer.release_runtime_session).exception()
        for error in (inference_error, release_error):
            self.assertIsInstance(error, RuntimeError)
            self.assertIn("owned by a different thread", str(error))
        layer.release_runtime_session()

    def test_ocr_model_layer_owns_engine_and_predicts(self) -> None:
        expected = object()

        class FakeOCREngine:
            def run(self, image, image_name, *, model_preset=None):
                self.call = (image, image_name, model_preset)
                return expected

        engine = FakeOCREngine()
        layer = OCRModelLayer(model_preset="mobile", engine=engine)
        image = np.zeros((4, 5, 3), dtype=np.uint8)

        actual = layer.predict(image, "frame.png")

        self.assertIs(actual, expected)
        self.assertEqual(engine.call[1:], ("frame.png", "mobile"))

    def test_ocr_model_layer_rejects_non_bgr_input(self) -> None:
        layer = OCRModelLayer(engine=SimpleNamespace())

        with self.assertRaisesRegex(ValueError, "height, width, 3"):
            layer.predict(np.zeros((4, 5), dtype=np.uint8))

    def test_character_arcface_preprocesses_bgr_and_returns_only_embedding(self) -> None:
        raw_embedding = np.array([[3.0, 4.0]], dtype=np.float32)

        def run_result(output_names, feeds):
            self.assertEqual(output_names, ["embedding"])
            tensor = feeds["images"]
            self.assertEqual(tensor.shape, (1, 3, 2, 2))
            np.testing.assert_allclose(tensor[0, :, 0, 0], [1.0, 0.0, 0.0])
            return [raw_embedding]

        session = FakeSession(
            input_shape=("batch", 3, 2, 2),
            output_names=(
                "embedding",
                "identity_logits",
                "empty_logits",
                "star_state_logits",
                "assist_logits",
            ),
            metadata=arcface_metadata("character"),
            run_result=run_result,
        )
        layer = CharacterArcFaceLayer(
            ArcFaceModelConfig(Path("character.onnx")),
            binding=binding(session),
        )
        red_bgr = np.zeros((2, 2, 3), dtype=np.uint8)
        red_bgr[:, :, 2] = 255

        embedding = layer.embed(red_bgr)

        np.testing.assert_allclose(embedding, [0.6, 0.8])
        self.assertFalse(hasattr(layer, "recognize"))

    def test_character_card_predictor_decodes_auxiliary_heads_without_changing_embedding_layer(self) -> None:
        def run_result(output_names, feeds):
            self.assertEqual(
                output_names,
                ["embedding", "empty_logits", "star_state_logits", "assist_logits"],
            )
            return [
                np.array([[3.0, 4.0]], dtype=np.float32),
                np.array([-2.0], dtype=np.float32),
                np.array([[0.0] * 7 + [4.0] + [0.0] * 2], dtype=np.float32),
                np.array([2.0], dtype=np.float32),
            ]

        session = FakeSession(
            input_shape=("batch", 3, 2, 2),
            output_names=(
                "embedding",
                "identity_logits",
                "empty_logits",
                "star_state_logits",
                "assist_logits",
            ),
            metadata=arcface_metadata("character"),
            run_result=run_result,
        )
        layer = CharacterArcFaceLayer(ArcFaceModelConfig(Path("character.onnx")), binding=binding(session))

        prediction = CharacterCardPredictor(layer).predict(np.zeros((2, 2, 3), dtype=np.uint8))

        np.testing.assert_allclose(prediction.embedding, [0.6, 0.8])
        self.assertLess(prediction.empty_probability, 0.5)
        self.assertGreater(prediction.assist_probability, 0.5)
        self.assertEqual(int(prediction.star_state_probabilities.argmax()), 7)
        self.assertEqual(star_state_label(7), "blue_3")

    def test_character_card_predictor_decodes_unknown_star_state(self) -> None:
        from kronos_analyzer.character_prediction import star_state_color_value

        session = FakeSession(
            input_shape=("batch", 3, 2, 2),
            output_names=("embedding", "identity_logits", "empty_logits", "star_state_logits", "assist_logits"),
            metadata=arcface_metadata("character"),
            run_result=lambda output_names, feeds: [
                np.array([[3.0, 4.0]], dtype=np.float32),
                np.array([-2.0], dtype=np.float32),
                np.array([[0.0] * 10 + [5.0]], dtype=np.float32),
                np.array([0.0], dtype=np.float32),
            ],
        )
        layer = CharacterArcFaceLayer(ArcFaceModelConfig(Path("character.onnx")), binding=binding(session))

        prediction = CharacterCardPredictor(layer).predict(np.zeros((2, 2, 3), dtype=np.uint8))

        state = star_state_label(int(prediction.star_state_probabilities.argmax()))
        self.assertEqual(state, "unknown")
        self.assertEqual(star_state_color_value(state), (None, None))
        self.assertEqual(star_state_color_value("blue_5"), ("blue", 5))

    def test_character_card_predictor_rejects_invalid_star_shape(self) -> None:
        session = FakeSession(
            input_shape=("batch", 3, 2, 2),
            output_names=(
                "embedding",
                "identity_logits",
                "empty_logits",
                "star_state_logits",
                "assist_logits",
            ),
            metadata=arcface_metadata("character"),
            run_result=lambda output_names, feeds: [
                np.array([[1.0, 0.0]], dtype=np.float32),
                np.array([0.0], dtype=np.float32),
                np.zeros((1, 9), dtype=np.float32),
                np.array([0.0], dtype=np.float32),
            ],
        )
        layer = CharacterArcFaceLayer(ArcFaceModelConfig(Path("character.onnx")), binding=binding(session))

        with self.assertRaisesRegex(ValueError, "star-state logits"):
            CharacterCardPredictor(layer).predict(np.zeros((2, 2, 3), dtype=np.uint8))

    def test_skill_arcface_batches_and_normalizes_embeddings(self) -> None:
        def run_result(output_names, feeds):
            self.assertEqual(output_names, ["embedding"])
            self.assertEqual(feeds["images"].shape, (2, 3, 2, 2))
            return [np.array([[10.0, 0.0], [0.0, -2.0]], dtype=np.float32)]

        session = FakeSession(
            input_shape=("batch", 3, 2, 2),
            output_names=("embedding", "identity_logits", "state_logits", "copy_logits"),
            metadata=arcface_metadata("skill"),
            run_result=run_result,
        )
        layer = SkillArcFaceLayer(
            ArcFaceModelConfig(Path("skill.onnx")),
            binding=binding(session),
        )
        images = [np.zeros((2, 2, 3), dtype=np.uint8) for _ in range(2)]

        embeddings = layer.embed_batch(images)

        np.testing.assert_allclose(embeddings, [[1.0, 0.0], [0.0, -1.0]])
        self.assertEqual(embeddings.dtype, np.float32)

    def test_skill_arcface_predict_batch_returns_same_embeddings_and_empty_probabilities(self) -> None:
        def run_result(output_names, feeds):
            self.assertEqual(output_names, ["embedding", "state_logits", "copy_logits"])
            return [
                np.array([[3.0, 4.0], [0.0, 2.0]], dtype=np.float32),
                np.array([[0, 0, 0, 0, -2], [0, 0, 0, 0, 2]], dtype=np.float32),
                np.array([-2.0, 2.0], dtype=np.float32),
            ]

        session = FakeSession(
            input_shape=("batch", 3, 2, 2),
            output_names=("embedding", "identity_logits", "state_logits", "copy_logits"),
            metadata=arcface_metadata("skill"),
            run_result=run_result,
        )
        layer = SkillArcFaceLayer(
            ArcFaceModelConfig(Path("skill.onnx")),
            binding=binding(session),
        )

        output = layer.predict_batch(
            [np.zeros((2, 2, 3), dtype=np.uint8) for _ in range(2)]
        )

        np.testing.assert_allclose(output.embeddings, [[0.6, 0.8], [0.0, 1.0]])
        np.testing.assert_allclose(
            output.empty_probabilities,
            [0.03272656, 0.64878564],
            rtol=1e-6,
        )

    def test_arcface_variants_validate_different_output_contracts(self) -> None:
        session = FakeSession(
            input_shape=("batch", 3, 2, 2),
            output_names=("embedding", "identity_logits", "empty_logits"),
            metadata=arcface_metadata("character"),
            run_result=lambda output_names, feeds: [],
        )

        with self.assertRaisesRegex(ValueError, "character ArcFace outputs"):
            CharacterArcFaceLayer(
                ArcFaceModelConfig(Path("character.onnx")),
                binding=binding(session),
            )

    def test_yolo26_predict_letterboxes_filters_and_restores_coordinates(self) -> None:
        rows = np.array(
            [
                [20.0, 60.0, 180.0, 140.0, 0.9, 0.0],
                [0.0, 0.0, 10.0, 10.0, 0.1, 0.0],
            ],
            dtype=np.float32,
        )

        def run_result(output_names, feeds):
            self.assertEqual(output_names, ["detections"])
            tensor = feeds["images"]
            self.assertEqual(tensor.shape, (1, 3, 200, 200))
            np.testing.assert_allclose(
                tensor[0, :, 50, 0],
                np.array([30.0, 20.0, 10.0]) / 255.0,
            )
            return [rows[None]]

        session = FakeSession(
            input_shape=("batch", 3, "height", "width"),
            output_names=("detections",),
            metadata={
                "model_kind": "yolo",
                "input_layout": "NCHW",
                "input_color": "RGB",
                "output_format": "yolo26_end2end",
                "class_names": '["portrait"]',
            },
            run_result=run_result,
        )
        layer = YOLOModelLayer(
            YOLOModelConfig(
                Path("portrait.onnx"),
                input_size=(200, 200),
                confidence_threshold=0.25,
                gpu_preprocess=False,
            ),
            binding=binding(session),
        )
        image = np.full((100, 200, 3), [10, 20, 30], dtype=np.uint8)

        detections = layer.predict(image)

        self.assertEqual(len(detections), 1)
        np.testing.assert_allclose(detections[0].box, [20.0, 10.0, 180.0, 90.0])
        self.assertAlmostEqual(detections[0].confidence, 0.9, places=6)
        self.assertEqual(detections[0].class_name, "portrait")

    def test_yolo26_clips_boxes_to_original_image(self) -> None:
        session = FakeSession(
            input_shape=(1, 3, 100, 100),
            output_names=("detections",),
            metadata={
                "model_kind": "yolo",
                "input_layout": "NCHW",
                "input_color": "RGB",
                "output_format": "yolo26_end2end",
                "class_names": '["portrait"]',
            },
            run_result=lambda output_names, feeds: [
                np.array([[[-20.0, -10.0, 120.0, 110.0, 0.8, 0.0]]], dtype=np.float32)
            ],
        )
        layer = YOLOModelLayer(
            YOLOModelConfig(Path("portrait.onnx"), gpu_preprocess=False),
            binding=binding(session),
        )

        detection = layer.predict(np.zeros((100, 100, 3), dtype=np.uint8))[0]

        self.assertEqual(detection.box, (0.0, 0.0, 100.0, 100.0))

    def test_yolo_resolves_dynamic_input_size_from_ultralytics_metadata(self) -> None:
        session = FakeSession(
            input_shape=("batch", 3, "height", "width"),
            output_names=("detections",),
            metadata={
                "model_kind": "yolo",
                "input_layout": "NCHW",
                "input_color": "RGB",
                "output_format": "yolo26_end2end",
                "class_names": '["portrait"]',
                "imgsz": "[640, 960]",
            },
            run_result=lambda output_names, feeds: [
                np.empty((1, 0, 6), dtype=np.float32)
            ],
        )

        layer = YOLOModelLayer(
            YOLOModelConfig(Path("portrait.onnx")),
            binding=binding(session),
        )

        self.assertEqual(layer.input_size, (640, 960))
        tensor, _ = layer.preprocess(np.zeros((100, 200, 3), dtype=np.uint8))
        self.assertEqual(tensor.shape, (1, 3, 640, 960))

    def test_yolo_cuda_preprocess_matches_cpu_letterbox(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("torch is not installed")
        if not torch.cuda.is_available():
            self.skipTest("CUDA is unavailable")
        session = FakeSession(
            input_shape=("batch", 3, "height", "width"),
            output_names=("detections",),
            metadata={
                "model_kind": "yolo",
                "input_layout": "NCHW",
                "input_color": "RGB",
                "output_format": "yolo26_end2end",
                "class_names": '["portrait"]',
            },
            run_result=lambda output_names, feeds: [],
        )
        layer = YOLOModelLayer(
            YOLOModelConfig(Path("portrait.onnx"), input_size=(96, 160)),
            binding=binding(session),
        )
        rng = np.random.default_rng(7)
        # Down-scale, up-scale, exact-size and tall inputs exercise every pad placement.
        images = [
            rng.integers(0, 256, size=shape, dtype=np.uint8)
            for shape in ((300, 700, 3), (40, 50, 3), (96, 160, 3), (400, 90, 3))
        ]

        batch, transforms = layer.preprocess_cuda(images)

        self.assertTrue(layer._use_cuda_preprocess())
        self.assertEqual(tuple(batch.shape), (4, 3, 96, 160))
        self.assertEqual(batch.dtype, torch.float32)
        for index, image in enumerate(images):
            expected, expected_transform = layer.preprocess(image)
            self.assertEqual(transforms[index], expected_transform)
            # cv2 resizes in fixed point; allow one 8-bit level of rounding drift.
            np.testing.assert_allclose(
                batch[index : index + 1].cpu().numpy(), expected, atol=1.5 / 255.0, rtol=0
            )

    def test_yolo_predict_batch_feeds_cuda_tensor_through_torch_binding(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("torch is not installed")
        if not torch.cuda.is_available():
            self.skipTest("CUDA is unavailable")
        session = FakeSession(
            input_shape=("batch", 3, 200, 200),
            output_names=("detections",),
            metadata={
                "model_kind": "yolo",
                "input_layout": "NCHW",
                "input_color": "RGB",
                "output_format": "yolo26_end2end",
                "class_names": '["portrait"]',
            },
            run_result=lambda output_names, feeds: self.fail("numpy path must not run"),
        )
        seen: list[tuple[tuple[int, ...], bool, str | None, tuple[str, ...]]] = []

        class TorchBinding(OrtSessionBinding):
            def run_torch_input(self, input_tensor, *, input_name=None, output_names=None):
                seen.append(
                    (tuple(input_tensor.shape), input_tensor.is_cuda, input_name, tuple(output_names))
                )
                rows = np.array([[[20.0, 60.0, 180.0, 140.0, 0.9, 0.0]]], dtype=np.float32)
                return [np.repeat(rows, input_tensor.shape[0], axis=0)]

        layer = YOLOModelLayer(
            YOLOModelConfig(Path("portrait.onnx"), input_size=(200, 200)),
            binding=TorchBinding(
                session=session,
                model_path=Path("model.onnx"),
                model_sha256="hash",
                active_providers=("TensorrtExecutionProvider", "CUDAExecutionProvider"),
                engine_cache_path=None,
                timing_cache_path=None,
            ),
        )
        images = [np.zeros((100, 200, 3), dtype=np.uint8), np.zeros((100, 200, 3), dtype=np.uint8)]

        results = layer.predict_batch(images)

        self.assertEqual(seen, [((2, 3, 200, 200), True, "images", ("detections",))])
        for detections in results:
            np.testing.assert_allclose(detections[0].box, [20.0, 10.0, 180.0, 90.0])

    def test_yolo_cuda_preprocess_is_disabled_for_cpu_provider_or_config(self) -> None:
        session = FakeSession(
            input_shape=("batch", 3, 200, 200),
            output_names=("detections",),
            metadata={
                "model_kind": "yolo",
                "input_layout": "NCHW",
                "input_color": "RGB",
                "output_format": "yolo26_end2end",
                "class_names": '["portrait"]',
            },
            run_result=lambda output_names, feeds: [],
        )
        cpu_binding = OrtSessionBinding(
            session=session,
            model_path=Path("model.onnx"),
            model_sha256="hash",
            active_providers=("CPUExecutionProvider",),
            engine_cache_path=None,
            timing_cache_path=None,
        )

        self.assertFalse(
            YOLOModelLayer(YOLOModelConfig(Path("portrait.onnx")), binding=cpu_binding)._use_cuda_preprocess()
        )
        self.assertFalse(
            YOLOModelLayer(
                YOLOModelConfig(Path("portrait.onnx"), gpu_preprocess=False),
                binding=binding(session),
            )._use_cuda_preprocess()
        )

    def test_yolo_layer_passes_runtime_and_profile_to_ort_factory(self) -> None:
        profile = TensorRTShapeProfile(
            min_shapes={"images": (1, 3, 200, 200)},
            opt_shapes={"images": (2, 3, 200, 200)},
            max_shapes={"images": (4, 3, 200, 200)},
        )
        runtime = OrtRuntimeConfig(preferred_provider="cpu")
        config = YOLOModelConfig(
            Path("portrait.onnx"),
            runtime=runtime,
            profile=profile,
            input_size=(200, 200),
        )
        session = FakeSession(
            input_shape=("batch", 3, 200, 200),
            output_names=("detections",),
            metadata={
                "model_kind": "yolo",
                "input_layout": "NCHW",
                "input_color": "RGB",
                "output_format": "yolo26_end2end",
                "class_names": '["portrait"]',
            },
            run_result=lambda output_names, feeds: [],
        )

        with patch(
            "kronos_analyzer.inference_layers.create_ort_session",
            return_value=binding(session),
        ) as factory:
            YOLOModelLayer(config)

        factory.assert_called_once_with(Path("portrait.onnx"), runtime, profile)


if __name__ == "__main__":
    unittest.main()
