from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kronos_analyzer.ocr_engine import OCRBackendConfig  # noqa: E402
from kronos_analyzer.ocr_tensorrt_cache import (  # noqa: E402
    OCRTensorRTBuildRequest,
    OCRTensorRTBuildResult,
    OCRTensorRTPreparationError,
    _BUILD_ORDER,
    _build_ocr_tensorrt_cache,
    prepare_ocr_tensorrt_caches,
)
from kronos_analyzer.ort_runtime import (  # noqa: E402
    OrtRuntimeConfig,
    TensorRTEngineCacheStatus,
    TensorRTShapeProfile,
)


def make_profile() -> TensorRTShapeProfile:
    return TensorRTShapeProfile(
        min_shapes={"x": (1, 3, 48, 32)},
        opt_shapes={"x": (8, 3, 48, 320)},
        max_shapes={"x": (16, 3, 48, 1664)},
    )


def make_status(model_path: Path, *, complete: bool) -> TensorRTEngineCacheStatus:
    cache_path = model_path.parent / f"{model_path.stem}-cache"
    engine_files = (cache_path / "partition.engine",) if complete else ()
    profile_files = (cache_path / "partition.profile",) if complete else ()
    return TensorRTEngineCacheStatus(
        model_sha256=model_path.stem,
        engine_cache_path=cache_path,
        engine_files=engine_files,
        profile_files=profile_files,
        complete=complete,
    )


class OCRTensorRTCacheTests(unittest.TestCase):
    def test_isolated_worker_prepares_gpu_runtime_before_building(self) -> None:
        from kronos_analyzer import ocr_tensorrt_cache

        order: list[str] = []
        sent: list[OCRTensorRTBuildResult] = []
        sender = SimpleNamespace(send=sent.append, close=lambda: order.append("close"))
        with (
            patch(
                "kronos_analyzer.ocr_tensorrt_cache.preload_onnxruntime_gpu_dlls",
                side_effect=lambda: order.append("preload"),
            ),
            patch(
                "kronos_analyzer.ocr_tensorrt_cache._build_ocr_tensorrt_cache",
                side_effect=lambda request: order.append("build"),
            ),
        ):
            ocr_tensorrt_cache._build_worker_entry(SimpleNamespace(), sender)

        self.assertEqual(order, ["preload", "build", "close"])
        self.assertEqual(sent, [OCRTensorRTBuildResult(success=True)])

    def test_preparation_builds_missing_components_serially_in_priority_order(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            requests = {
                (preset, component): OCRTensorRTBuildRequest(
                    preset=preset,
                    component=component,
                    model_path=root / f"{preset}-{component}.onnx",
                    runtime=OrtRuntimeConfig(cache_root=root / "cache"),
                    profile=make_profile(),
                )
                for preset, component in _BUILD_ORDER
            }
            for request in requests.values():
                request.model_path.write_bytes(b"model")

            inspections: dict[Path, int] = {}

            def inspect(model_path, runtime, profile):
                path = Path(model_path)
                inspections[path] = inspections.get(path, 0) + 1
                return make_status(path, complete=inspections[path] >= 2)

            built: list[tuple[str, str]] = []

            def run(request):
                built.append((request.preset, request.component))
                return OCRTensorRTBuildResult(success=True)

            with (
                patch(
                    "kronos_analyzer.ocr_tensorrt_cache.get_available_providers",
                    return_value=["TensorrtExecutionProvider", "CUDAExecutionProvider"],
                ),
                patch(
                    "kronos_analyzer.ocr_tensorrt_cache._resolve_build_request",
                    side_effect=lambda config, runtime, preset, component: requests[
                        (preset, component)
                    ],
                ),
                patch(
                    "kronos_analyzer.ocr_tensorrt_cache.inspect_tensorrt_engine_cache",
                    side_effect=inspect,
                ),
                patch(
                    "kronos_analyzer.ocr_tensorrt_cache._run_isolated_build",
                    side_effect=run,
                ),
            ):
                prepare_ocr_tensorrt_caches(OCRBackendConfig())

        self.assertEqual(built, list(_BUILD_ORDER))

    def test_preparation_skips_complete_caches(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            model_path = Path(temp_dir) / "mobile-rec.onnx"
            model_path.write_bytes(b"model")
            request = OCRTensorRTBuildRequest(
                preset="mobile",
                component="rec",
                model_path=model_path,
                runtime=OrtRuntimeConfig(cache_root=Path(temp_dir) / "cache"),
                profile=make_profile(),
            )
            with (
                patch(
                    "kronos_analyzer.ocr_tensorrt_cache._BUILD_ORDER",
                    (("mobile", "rec"),),
                ),
                patch(
                    "kronos_analyzer.ocr_tensorrt_cache.get_available_providers",
                    return_value=["TensorrtExecutionProvider"],
                ),
                patch(
                    "kronos_analyzer.ocr_tensorrt_cache._resolve_build_request",
                    return_value=request,
                ),
                patch(
                    "kronos_analyzer.ocr_tensorrt_cache.inspect_tensorrt_engine_cache",
                    return_value=make_status(model_path, complete=True),
                ),
                patch(
                    "kronos_analyzer.ocr_tensorrt_cache._run_isolated_build"
                ) as runner,
            ):
                prepare_ocr_tensorrt_caches(OCRBackendConfig())

        runner.assert_not_called()

    def test_preparation_aborts_when_worker_fails(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            model_path = Path(temp_dir) / "mobile-rec.onnx"
            model_path.write_bytes(b"model")
            request = OCRTensorRTBuildRequest(
                preset="mobile",
                component="rec",
                model_path=model_path,
                runtime=OrtRuntimeConfig(cache_root=Path(temp_dir) / "cache"),
                profile=make_profile(),
            )
            with (
                patch(
                    "kronos_analyzer.ocr_tensorrt_cache._BUILD_ORDER",
                    (("mobile", "rec"),),
                ),
                patch(
                    "kronos_analyzer.ocr_tensorrt_cache.get_available_providers",
                    return_value=["TensorrtExecutionProvider"],
                ),
                patch(
                    "kronos_analyzer.ocr_tensorrt_cache._resolve_build_request",
                    return_value=request,
                ),
                patch(
                    "kronos_analyzer.ocr_tensorrt_cache.inspect_tensorrt_engine_cache",
                    return_value=make_status(model_path, complete=False),
                ),
                patch(
                    "kronos_analyzer.ocr_tensorrt_cache._run_isolated_build",
                    return_value=OCRTensorRTBuildResult(False, "GPU out of memory"),
                ),
            ):
                with self.assertRaisesRegex(
                    OCRTensorRTPreparationError,
                    r"(?s)preset=mobile component=rec.*GPU out of memory",
                ):
                    prepare_ocr_tensorrt_caches(OCRBackendConfig())

    def test_worker_uses_optimal_profile_shape_and_requires_tensorrt(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            model_path = Path(temp_dir) / "rec.onnx"
            model_path.write_bytes(b"model")
            request = OCRTensorRTBuildRequest(
                preset="mobile",
                component="rec",
                model_path=model_path,
                runtime=OrtRuntimeConfig(cache_root=Path(temp_dir) / "cache"),
                profile=make_profile(),
            )
            feeds = []
            binding = SimpleNamespace(
                active_providers=("TensorrtExecutionProvider", "CUDAExecutionProvider"),
                session=SimpleNamespace(
                    get_inputs=lambda: [SimpleNamespace(name="x", type="tensor(float)")]
                ),
                warmup=lambda value: feeds.append(value),
            )
            with (
                patch(
                    "kronos_analyzer.ocr_tensorrt_cache.create_ort_session",
                    return_value=binding,
                ),
                patch(
                    "kronos_analyzer.ocr_tensorrt_cache.inspect_tensorrt_engine_cache",
                    return_value=make_status(model_path, complete=True),
                ),
            ):
                _build_ocr_tensorrt_cache(request)

        self.assertEqual(len(feeds), 1)
        self.assertEqual(feeds[0]["x"].shape, (8, 3, 48, 320))
        self.assertEqual(feeds[0]["x"].dtype, np.float32)


if __name__ == "__main__":
    unittest.main()
