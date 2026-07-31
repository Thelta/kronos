from __future__ import annotations

from dataclasses import dataclass, replace
import gc
import logging
import multiprocessing
from pathlib import Path
import time
import traceback
from typing import Any, Literal

from .ocr_engine import (
    OCRBackendConfig,
    OCRModelPreset,
    _ort_runtime_config_from_ocr,
    _resolve_rapidocr_model_path,
    _rapidocr_tensorrt_profile,
    resolve_ocr_backend_config,
)
from .ort_runtime import (
    OrtRuntimeConfig,
    TensorRTEngineCacheStatus,
    TensorRTShapeProfile,
    create_ort_session,
    get_available_providers,
    inspect_tensorrt_engine_cache,
    preload_onnxruntime_gpu_dlls,
)


OCRComponent = Literal["det", "cls", "rec"]
logger = logging.getLogger(__name__)

_BUILD_ORDER: tuple[tuple[OCRModelPreset, OCRComponent], ...] = (
    ("server", "rec"),
    ("server", "det"),
    ("server", "cls"),
    ("mobile", "rec"),
    ("mobile", "det"),
    ("mobile", "cls"),
)


@dataclass(frozen=True)
class OCRTensorRTBuildRequest:
    preset: OCRModelPreset
    component: OCRComponent
    model_path: Path
    runtime: OrtRuntimeConfig
    profile: TensorRTShapeProfile


@dataclass(frozen=True)
class OCRTensorRTBuildResult:
    success: bool
    error: str | None = None


class OCRTensorRTPreparationError(RuntimeError):
    pass


def prepare_ocr_tensorrt_caches(config: OCRBackendConfig) -> None:
    """Build every missing RapidOCR TensorRT engine before persistent GPU sessions."""
    runtime = _ort_runtime_config_from_ocr(config)
    if runtime.preferred_provider != "tensorrt":
        return
    if not runtime.engine_cache_enable:
        raise OCRTensorRTPreparationError(
            "TensorRT OCR preparation requires the engine cache to be enabled"
        )

    available = get_available_providers()
    if "TensorrtExecutionProvider" not in available:
        raise OCRTensorRTPreparationError(
            "TensorRT OCR preparation requested, but TensorrtExecutionProvider is unavailable; "
            f"available={available}"
        )

    runtime = replace(runtime, cache_root=runtime.cache_root.expanduser().resolve())
    for preset, component in _BUILD_ORDER:
        request = _resolve_build_request(config, runtime, preset, component)
        status = inspect_tensorrt_engine_cache(
            request.model_path,
            request.runtime,
            request.profile,
        )
        if status.complete:
            logger.info(
                "TensorRT OCR cache hit preset=%s component=%s path=%s engines=%d",
                preset,
                component,
                status.engine_cache_path,
                len(status.engine_files),
            )
            continue

        _clean_incomplete_cache(status)
        logger.info(
            "Preparing TensorRT OCR cache in isolated process preset=%s component=%s "
            "model=%s path=%s",
            preset,
            component,
            request.model_path,
            status.engine_cache_path,
        )
        started = time.perf_counter()
        result = _run_isolated_build(request)
        if not result.success:
            raise OCRTensorRTPreparationError(
                _format_failure(request, status, result.error or "worker failed without details")
            )

        completed = inspect_tensorrt_engine_cache(
            request.model_path,
            request.runtime,
            request.profile,
        )
        if not completed.complete:
            raise OCRTensorRTPreparationError(
                _format_failure(
                    request,
                    completed,
                    "worker exited successfully but no complete engine/profile pair was written",
                )
            )
        logger.info(
            "Prepared TensorRT OCR cache preset=%s component=%s elapsed_ms=%.3f "
            "path=%s engines=%d",
            preset,
            component,
            (time.perf_counter() - started) * 1000.0,
            completed.engine_cache_path,
            len(completed.engine_files),
        )


def _resolve_build_request(
    config: OCRBackendConfig,
    runtime: OrtRuntimeConfig,
    preset: OCRModelPreset,
    component: OCRComponent,
) -> OCRTensorRTBuildRequest:
    resolved_config = resolve_ocr_backend_config(config, model_preset=preset)
    model_path = _resolve_rapidocr_model_path(resolved_config, preset, component)

    import onnxruntime as ort

    session = ort.InferenceSession(
        str(model_path),
        providers=["CPUExecutionProvider"],
    )
    try:
        profile = _rapidocr_tensorrt_profile(
            component,
            session,
            preset=preset,
            det_batch_num=resolved_config.det_batch_num,
            rec_batch_num=resolved_config.rec_batch_num,
        )
    finally:
        del session
        gc.collect()
    return OCRTensorRTBuildRequest(
        preset=preset,
        component=component,
        model_path=model_path,
        runtime=runtime,
        profile=profile,
    )


def _clean_incomplete_cache(status: TensorRTEngineCacheStatus) -> None:
    if status.complete:
        return
    files = (*status.engine_files, *status.profile_files)
    if files:
        logger.warning(
            "Removing incomplete TensorRT OCR cache files path=%s files=%d",
            status.engine_cache_path,
            len(files),
        )
    for path in files:
        path.unlink(missing_ok=True)


def _run_isolated_build(request: OCRTensorRTBuildRequest) -> OCRTensorRTBuildResult:
    context = multiprocessing.get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    process = context.Process(
        target=_build_worker_entry,
        args=(request, sender),
        name=f"kronos-ocr-trt-{request.preset}-{request.component}",
    )
    process.start()
    sender.close()
    try:
        try:
            result = receiver.recv()
        except EOFError:
            result = OCRTensorRTBuildResult(
                success=False,
                error="worker exited without returning a result",
            )
    finally:
        receiver.close()
        process.join()

    if process.exitcode != 0:
        return OCRTensorRTBuildResult(
            success=False,
            error=(
                f"worker exited with code {process.exitcode}"
                + (f"\n{result.error}" if result.error else "")
            ),
        )
    return result


def _build_worker_entry(request: OCRTensorRTBuildRequest, sender: Any) -> None:
    try:
        # ``spawn`` starts a fresh Windows process.  Register PyTorch's CUDA
        # DLL directory before any OCR worker code can create an ORT session.
        preload_onnxruntime_gpu_dlls()
        _build_ocr_tensorrt_cache(request)
        result = OCRTensorRTBuildResult(success=True)
    except BaseException:
        result = OCRTensorRTBuildResult(success=False, error=traceback.format_exc())
    try:
        sender.send(result)
    finally:
        sender.close()


def _build_ocr_tensorrt_cache(request: OCRTensorRTBuildRequest) -> None:
    import numpy as np

    binding = create_ort_session(
        request.model_path,
        request.runtime,
        request.profile,
    )
    if not binding.active_providers or binding.active_providers[0] != "TensorrtExecutionProvider":
        raise RuntimeError(
            "TensorRT worker activated fallback providers instead of TensorRT: "
            f"{binding.active_providers}"
        )

    inputs = {item.name: item for item in binding.session.get_inputs()}
    feeds: dict[str, Any] = {}
    for input_name, shape in request.profile.opt_shapes.items():
        input_metadata = inputs.get(input_name)
        if input_metadata is None:
            raise RuntimeError(f"TensorRT warmup input is absent from the model: {input_name}")
        feeds[input_name] = np.zeros(shape, dtype=_numpy_dtype(input_metadata.type))
    binding.warmup(feeds)

    status = inspect_tensorrt_engine_cache(
        request.model_path,
        request.runtime,
        request.profile,
    )
    if not status.complete:
        raise RuntimeError(
            "TensorRT session completed warmup without writing a complete engine/profile cache "
            f"at {status.engine_cache_path}"
        )


def _numpy_dtype(ort_type: str) -> Any:
    import numpy as np

    dtypes = {
        "tensor(float)": np.float32,
        "tensor(float16)": np.float16,
        "tensor(double)": np.float64,
        "tensor(int32)": np.int32,
        "tensor(int64)": np.int64,
    }
    try:
        return dtypes[ort_type]
    except KeyError as exc:
        raise RuntimeError(f"Unsupported OCR warmup input type: {ort_type}") from exc


def _format_failure(
    request: OCRTensorRTBuildRequest,
    status: TensorRTEngineCacheStatus,
    error: str,
) -> str:
    return (
        "TensorRT OCR cache preparation failed: "
        f"preset={request.preset} component={request.component} "
        f"model={request.model_path} cache={status.engine_cache_path}\n{error}"
    )


__all__ = [
    "OCRTensorRTPreparationError",
    "prepare_ocr_tensorrt_caches",
]
