from __future__ import annotations

import argparse
import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kronos_analyzer.character_select import extract_students  # noqa: E402
from kronos_analyzer.cli import handle_dump_ocr  # noqa: E402
from kronos_analyzer.config import CHARACTER_SELECT_CONFIG  # noqa: E402
from kronos_analyzer.ocr_engine import (  # noqa: E402
    OnDemandOCREngine,
    OCRBackendConfig,
    OCRPreparedBatch,
    OCRPreparedTensorGroup,
    OCRCompactRecognition,
    OCRRecognitionInference,
    OCRRecognitionCrop,
    OCRRun,
    OCRFrameTensor,
    RapidOCREngine,
    _DetectorHostMaps,
    _PinnedHostBufferPool,
    _bind_rapidocr_ort_sessions,
    _build_detector_tensor_groups,
    _detector_masks_to_cpu,
    _detector_results_from_host_maps,
    _torch_detector_tensor,
    _ort_runtime_config_from_ocr,
    _normalize_box,
    _preload_onnxruntime_gpu_dlls,
    _prepare_scheduled_recognition_tensor,
    _rapidocr_boxes_from_compact_bitmap,
    _rapidocr_tensorrt_profile,
    _resolve_cuda_enabled,
    _ShapeLoggingOrtSession,
    build_rapidocr_params,
    create_ocr_engine,
    resolve_ocr_backend_config,
)
from kronos_analyzer.ort_runtime import OrtSessionBinding  # noqa: E402
from kronos_analyzer.schemas import OCRDump, OCRLine  # noqa: E402


class FakeEngine:
    def __init__(self, run: OCRRun | None = None, crop_lines: list[OCRLine] | None = None):
        self._run = run
        self._crop_lines = crop_lines or []
        self.calls: list[tuple[str, object]] = []

    def run(self, image_array, image_name: str, *, model_preset=None) -> OCRRun:
        self.calls.append(("run", image_name))
        if self._run is None:
            raise AssertionError("run() was not configured for this fake engine")
        return self._run

    def detect_text(self, image_array, *, model_preset=None):
        self.calls.append(("detect_text", None))
        return []

    def recognize_crops(self, crops, profile: str = "default", *, model_preset=None) -> list[OCRLine]:
        self.calls.append(("recognize_crops", profile))
        return list(self._crop_lines)


class OCREngineTests(unittest.TestCase):
    def test_detector_cuda_threshold_matches_rapidocr_strict_semantics(self) -> None:
        probabilities = np.array(
            [[[0.2999, 0.3, 0.3001, np.nan]]], dtype=np.float32
        )

        mask = _detector_masks_to_cpu(probabilities, 0.3)

        self.assertEqual(mask.dtype, np.uint8)
        np.testing.assert_array_equal(mask, np.array([[[0, 0, 1, 0]]], dtype=np.uint8))

    def test_compact_detector_postprocessing_matches_rapidocr(self) -> None:
        from rapidocr.ch_ppocr_det.utils import DBPostProcess

        rng = np.random.default_rng(1701)
        probability = rng.uniform(0.0, 0.18, size=(72, 96)).astype(np.float32)
        probability[8:24, 7:42] = 0.82
        probability[39:61, 51:89] = 0.67
        probability[42:45, 54:57] = 0.29

        for score_mode in ("fast", "slow"):
            for use_dilation in (False, True):
                postprocess = DBPostProcess(
                    thresh=0.3,
                    box_thresh=0.5,
                    max_candidates=1000,
                    unclip_ratio=1.6,
                    score_mode=score_mode,
                    use_dilation=use_dilation,
                )
                prediction = probability[None, None, :, :]
                expected_boxes, expected_scores = postprocess(prediction, (144, 192))
                mask = _detector_masks_to_cpu(probability, postprocess.thresh)
                if postprocess.dilation_kernel is not None:
                    import cv2

                    mask = cv2.dilate(mask, postprocess.dilation_kernel)
                boxes, scores = _rapidocr_boxes_from_compact_bitmap(
                    postprocess, probability, mask, 192, 144
                )
                boxes, scores = postprocess.filter_det_res(boxes, scores, 144, 192)

                np.testing.assert_array_equal(boxes, expected_boxes)
                np.testing.assert_array_equal(np.asarray(scores), np.asarray(expected_scores))

    def test_compact_boxes_are_bitwise_rapidocr_on_random_maps(self) -> None:
        import cv2
        from rapidocr.ch_ppocr_det.utils import DBPostProcess

        rng = np.random.default_rng(4242)
        compared = 0
        for trial in range(48):
            height, width = ((96, 160), (160, 288), (241, 383))[trial % 3]
            probability = rng.uniform(0.0, 0.25, size=(height, width)).astype(np.float32)
            for _ in range(int(rng.integers(0, 30))):
                # Rotated blobs, some cut by the map border or holed.
                center = (int(rng.integers(-10, width + 10)), int(rng.integers(-10, height + 10)))
                axes = (int(rng.integers(1, 60)), int(rng.integers(1, 14)))
                angle = float(rng.uniform(0, 180))
                cv2.ellipse(probability, center, axes, angle, 0, 360, float(rng.uniform(0.25, 1.0)), -1)
                if rng.random() < 0.2:
                    inner = (max(1, axes[0] // 3), max(1, axes[1] // 3))
                    cv2.ellipse(probability, center, inner, angle, 0, 360, 0.05, -1)
            for score_mode in ("fast", "slow"):
                postprocess = DBPostProcess(
                    thresh=0.3,
                    box_thresh=float(rng.choice([0.3, 0.5, 0.7])),
                    unclip_ratio=float(rng.choice([1.5, 1.6, 2.0])),
                    score_mode=score_mode,
                    use_dilation=bool(trial % 2),
                )
                mask = _detector_masks_to_cpu(probability, postprocess.thresh)
                if postprocess.dilation_kernel is not None:
                    mask = cv2.dilate(mask, postprocess.dilation_kernel)
                dest_width, dest_height = ((width, height), (width * 2, height * 2), (width - 8, height - 5))[trial % 3]
                expected = postprocess.boxes_from_bitmap(probability, mask, dest_width, dest_height)
                actual = _rapidocr_boxes_from_compact_bitmap(
                    postprocess, probability, mask, dest_width, dest_height
                )
                self.assertEqual(actual[0].dtype, expected[0].dtype)
                np.testing.assert_array_equal(actual[0], expected[0])
                self.assertEqual(actual[1], expected[1])
                compared += len(expected[1])
        self.assertGreater(compared, 200)

    def test_host_map_detector_results_match_rapidocr_for_batches(self) -> None:
        from rapidocr.ch_ppocr_det.utils import DBPostProcess

        rng = np.random.default_rng(2026)
        maps = rng.uniform(0.0, 0.18, size=(3, 72, 96)).astype(np.float32)
        maps[0, 8:24, 7:42] = 0.82
        maps[1, 39:61, 51:89] = 0.67
        maps[2, 10:20, 10:30] = 0.9
        maps[2, 40:55, 60:90] = 0.55
        shapes = [(144, 192), (144, 192), (216, 288)]

        for score_mode in ("fast", "slow"):
            for use_dilation in (False, True):
                postprocess = DBPostProcess(
                    thresh=0.3,
                    box_thresh=0.5,
                    max_candidates=1000,
                    unclip_ratio=1.6,
                    score_mode=score_mode,
                    use_dilation=use_dilation,
                )
                masks = (maps > postprocess.thresh).astype(np.uint8)
                host_maps = _DetectorHostMaps(maps, masks)

                results = _detector_results_from_host_maps(
                    host_maps, SimpleNamespace(postprocess_op=postprocess), shapes
                )

                self.assertEqual(len(results), 3)
                for index, result in enumerate(results):
                    expected_boxes, expected_scores = postprocess(
                        maps[index][None, None], shapes[index]
                    )
                    np.testing.assert_array_equal(result.boxes, expected_boxes)
                    self.assertEqual(result.scores, tuple(expected_scores))
                    self.assertEqual(result.mask_shape, (72, 96))

    def test_pinned_host_buffer_pool_never_shares_an_acquired_buffer(self) -> None:
        class FakeBuffer:
            def __init__(self, size: int) -> None:
                self.size = size

            def numel(self) -> int:
                return self.size

        pool = _PinnedHostBufferPool(max_idle=2)
        small, medium, large = FakeBuffer(10), FakeBuffer(20), FakeBuffer(40)
        for buffer in (large, small, medium):
            pool.release(buffer)

        # The smallest idle buffer is dropped when the pool overflows.
        first = pool.acquire(15)
        second = pool.acquire(15)

        self.assertIs(first, medium)
        self.assertIs(second, large)
        host_maps = _DetectorHostMaps(
            np.zeros((1, 1, 1), dtype=np.float32),
            np.zeros((1, 1, 1), dtype=np.uint8),
            first,
            pool,
        )
        host_maps.release()
        host_maps.release()
        self.assertIs(pool.acquire(15), medium)

    def test_detector_cuda_fallback_releases_lease_and_preserves_frame_order(self) -> None:
        class FakeCudaTensor:
            is_cuda = True
            shape = (2, 3, 4, 6)
            device = SimpleNamespace(index=0)

        from kronos_analyzer.ort_runtime import OrtCudaOutputLease

        lease = OrtCudaOutputLease(
            outputs=[object()],
            output_names=["maps"],
            device_id=0,
            input_tensor=FakeCudaTensor(),
            binding=object(),
        )
        fallback = np.stack(
            [np.full((1, 2, 2), value, dtype=np.float32) for value in (1.0, 2.0)]
        )
        binding = SimpleNamespace(
            run_torch_input_cuda_outputs=lambda _tensor, **_kwargs: lease,
            run_torch_input=lambda _tensor: [fallback],
        )
        engine = RapidOCREngine.__new__(RapidOCREngine)
        engine.config = OCRBackendConfig()
        engine._shape_log_context = threading.local()
        engine._ort_bindings = {"det": binding}
        engine._engine = SimpleNamespace(text_det=SimpleNamespace())
        frames = [
            {"prediction": None, "image": np.zeros((4, 6, 3), dtype=np.uint8)},
            {"prediction": None, "image": np.zeros((4, 6, 3), dtype=np.uint8)},
        ]
        prepared = OCRPreparedBatch(
            ("frame_0", "frame_1"),
            frames,
            (OCRPreparedTensorGroup((0, 1), FakeCudaTensor()),),
        )

        with patch(
            "kronos_analyzer.ocr_engine._compact_ort_detector_to_host",
            side_effect=Exception,
        ) as compact:
            from kronos_analyzer.ocr_engine import _CudaOutputAdaptationUnsupported

            compact.side_effect = _CudaOutputAdaptationUnsupported("unsupported")
            engine.infer_detection_batch(prepared)

        self.assertTrue(lease.released)
        self.assertEqual(float(frames[0]["prediction"][0, 0, 0, 0]), 1.0)
        self.assertEqual(float(frames[1]["prediction"][0, 0, 0, 0]), 2.0)

    def test_compact_ctc_inputs_decode_identically_to_full_logits(self) -> None:
        from rapidocr.ch_ppocr_rec.utils import CTCLabelDecode

        logits = np.array(
            [[[0.9, 0.1, 0.0], [0.1, 0.8, 0.1], [0.0, 0.7, 0.3], [0.8, 0.1, 0.1]]],
            dtype=np.float32,
        )
        decoder = CTCLabelDecode(character=["a"])
        expected_lines, _expected_words = decoder(logits)
        engine = RapidOCREngine.__new__(RapidOCREngine)
        engine.config = OCRBackendConfig()
        engine._engine = SimpleNamespace(
            text_rec=SimpleNamespace(postprocess_op=decoder),
            return_word_box=False,
        )
        inference = OCRRecognitionInference(
            OCRCompactRecognition(logits.argmax(axis=2), logits.max(axis=2)),
            (1.0,),
            1.0,
        )

        actual = engine.decode_scheduled_recognition(inference)

        self.assertEqual([(item.text, item.score) for item in actual], expected_lines)
        self.assertEqual([item.word_result for item in actual], [None])

    def test_normalize_box_accepts_numpy_detector_points(self) -> None:
        box = np.asarray(
            [[10.5, 20.25], [30.0, 20.25], [30.0, 40.0], [10.5, 40.0]],
            dtype=np.float32,
        )

        self.assertEqual(
            _normalize_box(box),
            [[10.5, 20.25], [30.0, 20.25], [30.0, 40.0], [10.5, 40.0]],
        )

    def test_scheduled_opencv_preprocessing_uses_stable_bucket_width(self) -> None:
        import cv2

        crop = np.arange(12 * 40 * 3, dtype=np.uint8).reshape(12, 40, 3)
        item = OCRRecognitionCrop(
            crop=crop,
            source=None,
            box=None,
            width=160,
            aspect_ratio=40 / 12,
        )

        batch = _prepare_scheduled_recognition_tensor(
            [item],
            320,
            mode="opencv",
        )

        reference = cv2.resize(crop, (160, 48)).astype(np.float32)
        reference = (reference.transpose((2, 0, 1)) / 255.0 - 0.5) / 0.5
        self.assertEqual(batch.shape, (1, 3, 48, 320))
        np.testing.assert_allclose(batch[0, :, :, :160], reference, rtol=0.0, atol=0.0)
        np.testing.assert_array_equal(batch[0, :, :, 160:], 0.0)

    def test_scheduled_torch_cpu_preprocessing_matches_shape_and_padding(self) -> None:
        crop = np.full((24, 80, 3), 255, dtype=np.uint8)
        item = OCRRecognitionCrop(
            crop=crop,
            source=None,
            box=None,
            width=160,
            aspect_ratio=80 / 24,
        )

        batch = _prepare_scheduled_recognition_tensor(
            [item],
            320,
            mode="torch_two_stage",
        )

        self.assertEqual(batch.shape, (1, 3, 48, 320))
        np.testing.assert_allclose(batch[0, :, :, :160], 1.0, rtol=0.0, atol=1e-6)
        np.testing.assert_array_equal(batch[0, :, :, 160:], 0.0)

    def test_fused_same_frame_batch_matches_individual_sampling(self) -> None:
        import torch

        frame = torch.arange(96 * 160 * 3, dtype=torch.int64).reshape(96, 160, 3)
        source = OCRFrameTensor((frame % 256).to(dtype=torch.uint8), "bgr")
        boxes = (
            np.asarray([[8, 10], [78, 12], [76, 35], [6, 33]], dtype=np.float32),
            np.asarray([[42, 48], [142, 46], [144, 76], [44, 78]], dtype=np.float32),
        )
        items = [
            OCRRecognitionCrop(
                crop=np.empty((24, 72, 3), dtype=np.uint8),
                source=source,
                box=box,
                width=width,
                aspect_ratio=width / 48.0,
            )
            for box, width in zip(boxes, (144, 160), strict=True)
        ]

        combined = _prepare_scheduled_recognition_tensor(
            items, 320, mode="torch_fused"
        )
        individual = np.concatenate(
            [
                _prepare_scheduled_recognition_tensor(
                    [item], 320, mode="torch_fused"
                )
                for item in items
            ],
            axis=0,
        )

        np.testing.assert_allclose(combined, individual, rtol=0.0, atol=1e-6)

    def test_fused_multi_source_batch_matches_per_source_batches(self) -> None:
        import torch

        values = torch.arange(96 * 160 * 3, dtype=torch.int64).reshape(96, 160, 3)
        rgb_frame = ((values * 7) % 256).to(dtype=torch.uint8)
        bgr_frame = ((values * 13) % 256).to(dtype=torch.uint8)
        small_frame = ((values[:64, :120] * 5) % 256).to(dtype=torch.uint8)
        rgb = OCRFrameTensor(rgb_frame, "rgb")
        bgr = OCRFrameTensor(bgr_frame, "bgr")
        small = OCRFrameTensor(small_frame, "bgr")

        def item(source, box, width):
            return OCRRecognitionCrop(
                crop=np.empty((24, 72, 3), dtype=np.uint8),
                source=source,
                box=np.asarray(box, dtype=np.float32),
                width=width,
                aspect_ratio=width / 48.0,
            )

        rgb_items = [
            item(rgb, [[8, 10], [78, 12], [76, 35], [6, 33]], 144),
            # Tall box: exercises the rotated-corner path.
            item(rgb, [[100, 5], [118, 5], [119, 90], [101, 90]], 60),
        ]
        bgr_items = [
            item(bgr, [[42, 48], [142, 46], [144, 76], [44, 78]], 160),
            item(bgr, [[-3, 70], [50, 70], [50, 99], [-3, 99]], 88),
        ]
        small_items = [item(small, [[10, 10], [110, 12], [108, 40], [9, 38]], 200)]
        fallback = OCRRecognitionCrop(
            crop=np.full((20, 60, 3), 200, dtype=np.uint8),
            source=None,
            box=None,
            width=144,
            aspect_ratio=3.0,
        )
        interleaved = [
            rgb_items[0],
            bgr_items[0],
            small_items[0],
            fallback,
            rgb_items[1],
            bgr_items[1],
        ]

        combined = _prepare_scheduled_recognition_tensor(
            interleaved, 320, mode="torch_fused"
        )
        per_source = {
            id(group[0]): _prepare_scheduled_recognition_tensor(
                group, 320, mode="torch_fused"
            )
            for group in (rgb_items, bgr_items, small_items, [fallback])
        }
        expected = np.stack(
            [
                per_source[id(rgb_items[0])][0],
                per_source[id(bgr_items[0])][0],
                per_source[id(small_items[0])][0],
                per_source[id(fallback)][0],
                per_source[id(rgb_items[0])][1],
                per_source[id(bgr_items[0])][1],
            ]
        )
        np.testing.assert_array_equal(combined, expected)
        for row, crop in enumerate(interleaved):
            np.testing.assert_array_equal(combined[row, :, :, crop.width :], 0.0)

        as_bgr = OCRFrameTensor(rgb_frame.flip(-1).contiguous(), "bgr")
        reordered = _prepare_scheduled_recognition_tensor(
            [
                OCRRecognitionCrop(
                    crop=entry.crop,
                    source=as_bgr,
                    box=entry.box,
                    width=entry.width,
                    aspect_ratio=entry.aspect_ratio,
                )
                for entry in rgb_items
            ],
            320,
            mode="torch_fused",
        )
        np.testing.assert_array_equal(reordered, per_source[id(rgb_items[0])])

    def test_recognition_tensorrt_profile_tracks_configured_scheduler_batch(self) -> None:
        session = SimpleNamespace(
            get_inputs=lambda: [SimpleNamespace(name="rec_input")]
        )

        profile = _rapidocr_tensorrt_profile(
            "rec",
            session,
            rec_batch_num=32,
        )

        self.assertEqual(profile.opt_shapes["rec_input"], (32, 3, 48, 128))
        self.assertEqual(profile.max_shapes["rec_input"], (32, 3, 48, 1664))

    def test_shape_logging_session_reports_component_context_and_inputs(self) -> None:
        calls = []
        session = SimpleNamespace(
            run=lambda output_names, input_feed, *args, **kwargs: calls.append(
                (output_names, input_feed)
            )
            or ["result"]
        )
        proxy = _ShapeLoggingOrtSession(session, "rec", lambda: "frame_001.png")

        with self.assertLogs("kronos_analyzer.ocr_engine", level="DEBUG") as captured:
            result = proxy.run(None, {"x": np.zeros((22, 3, 48, 515), dtype=np.float32)})

        self.assertEqual(result, ["result"])
        self.assertEqual(len(calls), 1)
        joined = "\n".join(captured.output)
        self.assertIn("context=frame_001.png", joined)
        self.assertIn("component=rec", joined)
        self.assertIn("[22, 3, 48, 515]", joined)

    def test_shape_logging_session_resizes_oversized_recognition_input(self) -> None:
        received_shapes = []
        session = SimpleNamespace(
            run=lambda output_names, input_feed, *args, **kwargs: received_shapes.append(
                tuple(input_feed["x"].shape)
            )
            or ["result"]
        )
        proxy = _ShapeLoggingOrtSession(
            session,
            "rec",
            lambda: "frame_009804.png",
            max_input_width=2048,
        )
        oversized = np.zeros((4, 3, 48, 2115), dtype=np.float32)

        with self.assertLogs("kronos_analyzer.ocr_engine", level="INFO") as captured:
            result = proxy.run(None, {"x": oversized})

        self.assertEqual(result, ["result"])
        self.assertEqual(received_shapes, [(4, 3, 48, 2048)])
        joined = "\n".join(captured.output)
        self.assertIn("original_shape=[4, 3, 48, 2115]", joined)
        self.assertIn("resized_shape=[4, 3, 48, 2048]", joined)

    def test_build_rapidocr_params_defaults_use_configured_weights(self) -> None:
        with patch("kronos_analyzer.ocr_engine._get_onnxruntime_available_providers", return_value=["CUDAExecutionProvider", "CPUExecutionProvider"]):
            params = build_rapidocr_params(OCRBackendConfig())

        self.assertEqual(params["Det.model_type"].value, "mobile")
        self.assertEqual(params["Cls.model_type"].value, "mobile")
        self.assertEqual(params["Rec.model_type"].value, "mobile")
        self.assertEqual(params["Cls.cls_batch_num"], 64)
        self.assertEqual(params["Rec.rec_batch_num"], 16)
        self.assertFalse(params["Global.use_cls"])
        self.assertTrue(params["EngineConfig.onnxruntime.use_cuda"])
        self.assertEqual(params["EngineConfig.onnxruntime.cuda_ep_cfg.device_id"], 0)

    def test_resolve_ocr_backend_config_applies_mobile_preset(self) -> None:
        resolved = resolve_ocr_backend_config(OCRBackendConfig(), model_preset="mobile")

        self.assertEqual(resolved.det_model_type, "mobile")
        self.assertEqual(resolved.cls_model_type, "mobile")
        self.assertEqual(resolved.rec_model_type, "mobile")

    def test_resolve_ocr_backend_config_rejects_removed_server_preset(self) -> None:
        with self.assertRaisesRegex(ValueError, "server OCR preset has been removed"):
            resolve_ocr_backend_config(OCRBackendConfig(), model_preset="server")

    def test_create_ocr_engine_resolves_model_preset_before_building_backend(self) -> None:
        created = create_ocr_engine(model_preset="mobile")

        self.assertIsInstance(created, OnDemandOCREngine)

    def test_on_demand_engine_forwards_cross_frame_batches(self) -> None:
        calls = []

        class BuiltEngine:
            def run_batch(self, images, image_names):
                calls.append((list(images), list(image_names)))
                return tuple(
                    OCRRun(
                        dump=OCRDump(name, 0, "", []),
                        _write_visualization=lambda _path: None,
                    )
                    for name in image_names
                )

        engine = OnDemandOCREngine(engine_builder=lambda _config: BuiltEngine())
        runs = engine.run_batch(
            [object(), object()],
            ["a.png", "b.png"],
            model_preset="mobile",
        )

        self.assertEqual([run.dump.image for run in runs], ["a.png", "b.png"])
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][1], ["a.png", "b.png"])

    def test_on_demand_engine_forwards_profiler_before_lazy_build(self) -> None:
        configured = []

        class BuiltEngine:
            def configure_profiler(self, profiler):
                configured.append(profiler)

            def run_batch(self, _images, _image_names):
                return ()

        profiler = object()
        engine = OnDemandOCREngine(engine_builder=lambda _config: BuiltEngine())
        engine.configure_profiler(profiler)

        engine.run_batch([], [], model_preset="mobile")

        self.assertEqual(configured, [profiler])

    def test_on_demand_engine_forwards_detection_materialization(self) -> None:
        calls = []

        class BuiltEngine:
            def materialize_detection_batch(self, prepared, images):
                calls.append((prepared, list(images)))

        prepared = object()
        images = [object(), object()]
        engine = OnDemandOCREngine(engine_builder=lambda _config: BuiltEngine())

        engine.materialize_detection_batch(
            prepared,
            images,
            model_preset="mobile",
        )

        self.assertEqual(calls, [(prepared, images)])

    def test_build_rapidocr_params_honors_non_default_values(self) -> None:
        with patch("kronos_analyzer.ocr_engine._get_onnxruntime_available_providers", return_value=["CUDAExecutionProvider", "CPUExecutionProvider"]):
            params = build_rapidocr_params(
                OCRBackendConfig(
                    cuda_device_id=2,
                    det_lang="en",
                    rec_lang="japan",
                    det_ocr_version="ppocrv4",
                    det_model_type="mobile",
                    cls_model_type="mobile",
                    rec_model_type="mobile",
                    cls_batch_num=32,
                    rec_batch_num=48,
                    use_cls=True,
                )
            )

        self.assertEqual(params["Det.lang_type"].value, "en")
        self.assertEqual(params["Rec.lang_type"].value, "japan")
        self.assertEqual(params["Det.ocr_version"].value, "PP-OCRv4")
        self.assertEqual(params["Det.model_type"].value, "mobile")
        self.assertEqual(params["Cls.model_type"].value, "mobile")
        self.assertEqual(params["Rec.model_type"].value, "mobile")
        self.assertEqual(params["Cls.cls_batch_num"], 32)
        self.assertEqual(params["Rec.rec_batch_num"], 48)
        self.assertTrue(params["Global.use_cls"])
        self.assertTrue(params["EngineConfig.onnxruntime.use_cuda"])
        self.assertEqual(params["EngineConfig.onnxruntime.cuda_ep_cfg.device_id"], 2)

    def test_ocr_batch_sizes_must_be_positive(self) -> None:
        with self.assertRaisesRegex(ValueError, "classification batch size"):
            OCRBackendConfig(cls_batch_num=0)
        with self.assertRaisesRegex(ValueError, "recognition batch size"):
            OCRBackendConfig(rec_batch_num=-1)
        with self.assertRaisesRegex(ValueError, "detection batch size"):
            OCRBackendConfig(det_batch_num=0)
        with self.assertRaisesRegex(ValueError, "detection batch size"):
            OCRBackendConfig(det_batch_num=9)

    def test_server_model_types_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "server OCR model type has been removed"):
            OCRBackendConfig(rec_model_type="server")

    def test_gpu_request_falls_back_to_cpu_when_cuda_provider_is_unavailable(self) -> None:
        with (
            patch("kronos_analyzer.ocr_engine._preload_onnxruntime_gpu_dlls"),
            patch("kronos_analyzer.ocr_engine._get_onnxruntime_available_providers", return_value=["CPUExecutionProvider"]),
        ):
            self.assertFalse(_resolve_cuda_enabled(OCRBackendConfig(use_gpu=True)))

    def test_cpu_config_disables_cuda_even_if_provider_exists(self) -> None:
        with patch("kronos_analyzer.ocr_engine._get_onnxruntime_available_providers", return_value=["CUDAExecutionProvider", "CPUExecutionProvider"]):
            self.assertFalse(_resolve_cuda_enabled(OCRBackendConfig(use_gpu=False)))

    def test_preload_onnxruntime_gpu_dlls_uses_packaged_search_path(self) -> None:
        fake_ort = SimpleNamespace(preload_dlls=lambda **kwargs: kwargs)
        recorded: list[dict[str, object]] = []
        fake_ort.preload_dlls = lambda **kwargs: recorded.append(kwargs)

        with (
            patch.dict(sys.modules, {"onnxruntime": fake_ort}),
            patch("kronos_analyzer.ort_runtime._GPU_DLL_PRELOAD_COMPLETE", False),
        ):
            _preload_onnxruntime_gpu_dlls()

        self.assertEqual(
            recorded,
            [{"cuda": True, "cudnn": True, "msvc": True, "directory": ""}],
        )

    def test_ocr_config_translates_to_global_ort_runtime_config(self) -> None:
        runtime = _ort_runtime_config_from_ocr(
            OCRBackendConfig(
                cuda_device_id=2,
                tensorrt_cache_dir=Path("custom-cache"),
                tensorrt_fp16_enable=True,
                tensorrt_engine_cache_enable=False,
            )
        )

        self.assertEqual(runtime.preferred_provider, "tensorrt")
        self.assertEqual(runtime.cuda_device_id, 2)
        self.assertEqual(runtime.cache_root, Path("custom-cache"))
        self.assertTrue(runtime.fp16)
        self.assertFalse(runtime.engine_cache_enable)

    def test_ocr_config_selects_cuda_or_cpu_when_tensorrt_is_disabled(self) -> None:
        cuda = _ort_runtime_config_from_ocr(OCRBackendConfig(use_tensorrt=False))
        cpu = _ort_runtime_config_from_ocr(OCRBackendConfig(use_gpu=False))
        tensorrt = _ort_runtime_config_from_ocr(OCRBackendConfig(use_tensorrt=True))

        self.assertEqual(cuda.preferred_provider, "cuda")
        self.assertEqual(cpu.preferred_provider, "cpu")
        self.assertEqual(tensorrt.preferred_provider, "tensorrt")

    def test_rapidocr_sessions_use_global_ort_binding(self) -> None:
        input_names = ["det_input", "cls_input", "rec_input"]
        sessions = [
            SimpleNamespace(
                _model_path=f"component_{index}.onnx",
                get_inputs=lambda name=name: [SimpleNamespace(name=name)],
            )
            for index, name in enumerate(input_names)
        ]
        rapidocr_engine = SimpleNamespace(
            text_det=SimpleNamespace(session=SimpleNamespace(session=sessions[0])),
            text_cls=SimpleNamespace(session=SimpleNamespace(session=sessions[1])),
            text_rec=SimpleNamespace(session=SimpleNamespace(session=sessions[2])),
        )
        calls = []

        def fake_bind(session, model_path, config, profile):
            calls.append((session, model_path, config, profile))
            return OrtSessionBinding(
                session=session,
                model_path=model_path,
                model_sha256="hash",
                active_providers=("TensorrtExecutionProvider",),
                engine_cache_path=Path("cache/engine"),
                timing_cache_path=Path("cache/timing"),
            )

        with patch("kronos_analyzer.ocr_engine.bind_ort_session", side_effect=fake_bind):
            bindings = _bind_rapidocr_ort_sessions(
                rapidocr_engine,
                OCRBackendConfig(use_tensorrt=True),
            )

        self.assertEqual(list(bindings), ["det", "cls", "rec"])
        self.assertEqual([call[0] for call in calls], sessions)
        self.assertEqual(
            [call[1] for call in calls],
            [Path("component_0.onnx"), Path("component_1.onnx"), Path("component_2.onnx")],
        )
        self.assertTrue(all(call[2].preferred_provider == "tensorrt" for call in calls))
        expected_shapes = [
            (
                (1, 3, 1088, 1920),
                (8, 3, 1088, 1920),
                (8, 3, 1088, 1920),
            ),
            ((1, 3, 80, 160), (6, 3, 80, 160), (64, 3, 80, 160)),
            ((1, 3, 48, 32), (8, 3, 48, 128), (16, 3, 48, 1664)),
        ]
        for call, input_name, expected in zip(calls, input_names, expected_shapes, strict=True):
            profile = call[3]
            self.assertEqual(profile.min_shapes[input_name], expected[0])
            self.assertEqual(profile.opt_shapes[input_name], expected[1])
            self.assertEqual(profile.max_shapes[input_name], expected[2])

    def test_torch_detector_tensor_matches_rapidocr_normalization(self) -> None:
        image = np.array(
            [[[0, 20, 40], [60, 80, 100]], [[120, 140, 160], [180, 200, 255]]],
            dtype=np.uint8,
        )
        rapidocr_reference = np.expand_dims(
            (
                (image.astype("float32") * (1.0 / 255.0) - np.array([0.5] * 3))
                / np.array([0.5] * 3)
            ).transpose((2, 0, 1)),
            axis=0,
        ).astype(np.float32)

        blob = _torch_detector_tensor([image], [0.5] * 3, [0.5] * 3)

        self.assertEqual(blob.dtype, np.float32)
        self.assertTrue(blob.flags.c_contiguous)
        np.testing.assert_allclose(blob, rapidocr_reference, rtol=0.0, atol=2e-7)

    def test_torch_detector_tensor_keeps_cuda_rgb_input_on_device(self) -> None:
        import torch

        if not torch.cuda.is_available():
            self.skipTest("CUDA is unavailable")
        rgb = torch.tensor([[[10, 20, 30]]], dtype=torch.uint8, device="cuda")

        tensor = _torch_detector_tensor(
            [OCRFrameTensor(rgb, channel_order="rgb")],
            [0.0] * 3,
            [1.0] * 3,
        )

        self.assertTrue(tensor.is_cuda)
        self.assertEqual(tuple(tensor.shape), (1, 3, 1, 1))
        np.testing.assert_allclose(
            tensor.cpu().numpy(),
            np.array([[[[30 / 255]], [[20 / 255]], [[10 / 255]]]], dtype=np.float32),
            rtol=0.0,
            atol=1e-7,
        )

    def test_detector_tensor_groups_preserve_shape_and_frame_order(self) -> None:
        preprocess = SimpleNamespace(
            mean=np.array([0.5] * 3),
            std=np.array([0.5] * 3),
        )
        image_a = np.zeros((4, 6, 3), dtype=np.uint8)
        image_b = np.zeros((8, 6, 3), dtype=np.uint8)

        groups = _build_detector_tensor_groups(
            [
                (2, image_a, preprocess),
                (3, image_b, preprocess),
                (4, image_a, preprocess),
            ]
        )

        self.assertEqual([group.frame_indices for group in groups], [(2, 4), (3,)])
        self.assertEqual([group.tensor.shape for group in groups], [(2, 3, 4, 6), (1, 3, 8, 6)])

    def test_prepare_detection_batch_builds_one_tensor_for_equal_frames(self) -> None:
        preprocess = SimpleNamespace(
            mean=np.array([0.5] * 3),
            std=np.array([0.5] * 3),
            resize=lambda image: image,
        )
        detector = SimpleNamespace(get_preprocess=lambda _max_wh: preprocess)
        backend = SimpleNamespace(
            load_img=lambda image: image,
            preprocess_img=lambda image: (image, {}),
            width_height_ratio=1.0,
            min_height=1,
            text_det=detector,
        )
        engine = RapidOCREngine.__new__(RapidOCREngine)
        engine.config = OCRBackendConfig()
        engine._engine = backend
        images = [
            np.zeros((32, 32, 3), dtype=np.uint8),
            np.ones((32, 32, 3), dtype=np.uint8),
        ]

        prepared = engine.prepare_detection_batch(images, ["frame_0", "frame_1"])

        self.assertEqual(len(prepared.frames), 2)
        self.assertNotIn("tensor", prepared.frames[0])
        self.assertEqual(len(prepared.tensor_groups), 1)
        self.assertEqual(prepared.tensor_groups[0].frame_indices, (0, 1))
        self.assertEqual(prepared.tensor_groups[0].tensor.shape, (2, 3, 32, 32))

    def test_detector_inference_consumes_prebuilt_tensor_without_copy(self) -> None:
        calls: list[np.ndarray] = []

        def session(tensor: np.ndarray) -> np.ndarray:
            calls.append(tensor)
            return np.zeros((tensor.shape[0], 1, 2, 2), dtype=np.float32)

        engine = RapidOCREngine.__new__(RapidOCREngine)
        engine.config = OCRBackendConfig()
        engine._shape_log_context = threading.local()
        engine._engine = SimpleNamespace(
            text_det=SimpleNamespace(session=session),
        )
        tensor = np.zeros((2, 3, 4, 6), dtype=np.float32)
        frames = [{"prediction": None}, {"prediction": None}]
        prepared = OCRPreparedBatch(
            ("frame_0", "frame_1"),
            frames,
            (OCRPreparedTensorGroup((0, 1), tensor),),
        )

        detected = engine.infer_detection_batch(prepared)

        self.assertIs(calls[0], tensor)
        self.assertIs(detected.prepared, prepared)
        self.assertEqual(frames[0]["prediction"].shape, (1, 1, 2, 2))
        self.assertEqual(frames[1]["prediction"].shape, (1, 1, 2, 2))

    def test_rapidocr_log_reports_requested_and_active_providers(self) -> None:
        session = SimpleNamespace(
            get_providers=lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"]
        )
        component = SimpleNamespace(session=SimpleNamespace(session=session))
        engine = RapidOCREngine.__new__(RapidOCREngine)
        engine.config = OCRBackendConfig()
        engine._engine = SimpleNamespace(
            text_det=component,
            text_cls=component,
            text_rec=component,
        )

        with (
            patch(
                "kronos_analyzer.ocr_engine._get_onnxruntime_available_providers",
                return_value=["CUDAExecutionProvider", "CPUExecutionProvider"],
            ),
            self.assertLogs("kronos_analyzer.ocr_engine", level="INFO") as captured,
        ):
            engine._log_execution_providers()

        joined = "\n".join(captured.output)
        self.assertIn("requested_provider=tensorrt", joined)
        self.assertIn("CUDAExecutionProvider", joined)

    def test_recognize_crops_routes_profiles(self) -> None:
        engine = RapidOCREngine.__new__(RapidOCREngine)
        engine.config = OCRBackendConfig()
        default_result = [OCRLine(text="alpha", score=0.8, box=[])]
        digit_result = OCRLine(text="5", score=0.9, box=[])

        with (
            patch.object(engine, "_recognize_default_crops", return_value=default_result) as default_mock,
            patch.object(engine, "_recognize_digits_crop", return_value=digit_result) as digits_mock,
        ):
            self.assertEqual(engine.recognize_crops([object()], profile="default"), default_result)
            self.assertEqual(engine.recognize_crops([object(), object()], profile="digits"), [digit_result, digit_result])

        default_mock.assert_called_once()
        self.assertEqual(digits_mock.call_count, 2)

    def test_detect_text_restores_rapidocr_flags(self) -> None:
        class StatefulRapidOCR:
            def __init__(self) -> None:
                self.use_cls = True
                self.use_rec = True

            def __call__(self, image_array, *, use_cls=None, use_rec=None):
                if use_cls is not None:
                    self.use_cls = use_cls
                if use_rec is not None:
                    self.use_rec = use_rec
                return SimpleNamespace(
                    boxes=[[[1.0, 2.0], [3.0, 2.0], [3.0, 4.0], [1.0, 4.0]]]
                )

        backend = StatefulRapidOCR()
        engine = RapidOCREngine.__new__(RapidOCREngine)
        engine.config = OCRBackendConfig()
        engine._engine = backend

        boxes = engine.detect_text(object())

        self.assertEqual(
            boxes,
            [[[1.0, 2.0], [3.0, 2.0], [3.0, 4.0], [1.0, 4.0]]],
        )
        self.assertTrue(backend.use_cls)
        self.assertTrue(backend.use_rec)

    def test_detect_text_restores_rapidocr_flags_after_failure(self) -> None:
        class FailingStatefulRapidOCR:
            def __init__(self) -> None:
                self.use_cls = True
                self.use_rec = True

            def __call__(self, image_array, *, use_cls=None, use_rec=None):
                self.use_cls = use_cls
                self.use_rec = use_rec
                raise RuntimeError("detection failed")

        backend = FailingStatefulRapidOCR()
        engine = RapidOCREngine.__new__(RapidOCREngine)
        engine.config = OCRBackendConfig()
        engine._engine = backend

        with self.assertRaisesRegex(RuntimeError, "detection failed"):
            engine.detect_text(object())

        self.assertTrue(backend.use_cls)
        self.assertTrue(backend.use_rec)

    def test_ocr_run_writes_visualization_without_exposing_backend_types(self) -> None:
        dump = OCRDump(image="frame.png", line_count=1, combined_text="alpha", lines=[OCRLine(text="alpha", score=0.9, box=[])])
        written_paths: list[Path] = []
        run = OCRRun(dump=dump, _write_visualization=written_paths.append)

        run.write_visualization(Path("sample.vis.png"))

        self.assertIs(run.dump, dump)
        self.assertEqual(written_paths, [Path("sample.vis.png")])

    def test_character_select_digit_fallback_uses_engine_profile(self) -> None:
        dump = OCRDump(
            image="frame.png",
            line_count=5,
            combined_text="部隊4\nSTRIKER\nHoshino\nLv.90\n出撃",
            lines=[
                OCRLine(
                    text="部隊4",
                    score=0.99,
                    box=[[10.0, 50.0], [32.0, 50.0], [32.0, 55.0], [10.0, 55.0]],
                ),
                OCRLine(
                    text="STRIKER",
                    score=0.99,
                    box=[[10.0, 72.0], [32.0, 72.0], [32.0, 80.0], [10.0, 80.0]],
                ),
                OCRLine(
                    text="Hoshino",
                    score=0.95,
                    box=[[35.0, 64.0], [62.0, 64.0], [62.0, 72.0], [35.0, 72.0]],
                ),
                OCRLine(
                    text="Lv.90",
                    score=0.9,
                    box=[[35.0, 70.0], [52.0, 70.0], [52.0, 78.0], [35.0, 78.0]],
                ),
                OCRLine(
                    text="出撃",
                    score=0.99,
                    box=[[10.0, 86.0], [32.0, 86.0], [32.0, 91.0], [10.0, 91.0]],
                ),
            ],
        )
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        engine = FakeEngine(crop_lines=[OCRLine(text="5", score=0.95, box=[])])

        with tempfile.TemporaryDirectory() as temp_dir:
            students, _ = extract_students(
                dump=dump,
                image_array=image,
                image_stem="frame",
                output_dir=Path(temp_dir),
                engine=engine,
                config=CHARACTER_SELECT_CONFIG,
            )

        self.assertEqual(engine.calls, [("recognize_crops", "digits"), ("recognize_crops", "digits")])
        self.assertIsNone(students[0].star_yellow)
        self.assertIsNone(students[0].star_blue)

    def test_cli_dump_ocr_uses_engine_abstraction_and_preserves_output_shape(self) -> None:
        dump = OCRDump(
            image="raid_01.png",
            line_count=1,
            combined_text="battle boss",
            lines=[OCRLine(text="battle boss", score=0.88, box=[[1.0, 2.0], [3.0, 4.0]])],
        )

        def write_visualization(output_path: Path) -> None:
            output_path.write_bytes(b"vis")

        engine = FakeEngine(run=OCRRun(dump=dump, _write_visualization=write_visualization))

        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            input_path = temp_path / "raid_01.png"
            input_path.touch()
            output_dir = temp_path / "ocr"
            args = argparse.Namespace(
                input=str(input_path),
                output=str(output_dir),
                glob="*.png",
                identify_scene="ocr",
            )

            with (
                patch("kronos_analyzer.cli.create_ocr_engine", return_value=engine),
                patch("kronos_analyzer.cli.load_image_array", return_value=np.zeros((8, 8, 3), dtype=np.uint8)),
            ):
                exit_code = handle_dump_ocr(args)

            self.assertEqual(exit_code, 0)
            self.assertEqual(engine.calls, [("run", "raid_01.png")])

            written_json = json.loads((output_dir / "raid_01.json").read_text(encoding="utf-8"))
            written_txt = (output_dir / "raid_01.txt").read_text(encoding="utf-8")

            self.assertEqual(written_json["image"], "raid_01.png")
            self.assertEqual(written_json["combined_text"], "battle boss")
            self.assertIn("image: raid_01.png", written_txt)
            self.assertEqual((output_dir / "raid_01.vis.png").read_bytes(), b"vis")

    def test_rapidocr_import_is_isolated_to_engine_module(self) -> None:
        module_dir = ROOT / "src" / "kronos_analyzer"
        importers: list[str] = []
        for path in sorted(module_dir.glob("*.py")):
            text = path.read_text(encoding="utf-8")
            if "from rapidocr" in text or "import rapidocr" in text:
                importers.append(path.name)

        self.assertEqual(importers, ["ocr_engine.py"])


if __name__ == "__main__":
    unittest.main()
