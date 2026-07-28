from __future__ import annotations

from dataclasses import dataclass, field, replace
import gc
import logging
from pathlib import Path
import time
from typing import Any, Callable, Literal, Protocol

from .ort_runtime import (
    OrtRuntimeConfig,
    OrtSessionBinding,
    TensorRTShapeProfile,
    bind_ort_session,
    get_available_providers,
    preload_onnxruntime_gpu_dlls,
)
from .schemas import OCRDump, OCRLine

RecognitionProfile = Literal["default", "digits"]
OCRModelPreset = Literal["mobile", "server"]
logger = logging.getLogger(__name__)
_RAPIDOCR_REC_TENSORRT_MAX_WIDTH = 2048


@dataclass(frozen=True)
class OCRBackendConfig:
    backend: Literal["rapidocr"] = "rapidocr"
    log_level: str = "INFO"
    use_gpu: bool = True
    cuda_device_id: int = 0
    use_tensorrt: bool = True
    tensorrt_cache_dir: Path = Path(".cache/kronos/ort-tensorrt")
    tensorrt_engine_cache_enable: bool = True
    tensorrt_timing_cache_enable: bool = True
    tensorrt_fp16_enable: bool = False
    det_lang: str = "ch"
    cls_lang: str = "ch"
    rec_lang: str = "ch"
    det_ocr_version: str = "ppocrv5"
    cls_ocr_version: str = "ppocrv5"
    rec_ocr_version: str = "ppocrv5"
    det_model_type: str = "mobile"
    cls_model_type: str = "mobile"
    rec_model_type: str = "mobile"
    cls_batch_num: int = 64
    rec_batch_num: int = 16

    def __post_init__(self) -> None:
        if self.cls_batch_num <= 0:
            raise ValueError("OCR classification batch size must be positive")
        if self.rec_batch_num <= 0:
            raise ValueError("OCR recognition batch size must be positive")

    def with_model_types(
        self,
        *,
        det_model_type: str | None = None,
        cls_model_type: str | None = None,
        rec_model_type: str | None = None,
    ) -> OCRBackendConfig:
        return replace(
            self,
            det_model_type=self.det_model_type if det_model_type is None else det_model_type,
            cls_model_type=self.cls_model_type if cls_model_type is None else cls_model_type,
            rec_model_type=self.rec_model_type if rec_model_type is None else rec_model_type,
        )


@dataclass
class OCRRun:
    dump: OCRDump
    _write_visualization: Callable[[Path], None] = field(repr=False)

    def write_visualization(self, output_path: Path) -> None:
        self._write_visualization(output_path)


class OCREngine(Protocol):
    def run(
        self,
        image_array: Any,
        image_name: str,
        *,
        model_preset: OCRModelPreset | None = None,
    ) -> OCRRun:
        ...

    def detect_text(
        self,
        image_array: Any,
        *,
        model_preset: OCRModelPreset | None = None,
    ) -> list[list[list[float]]]:
        ...

    def recognize_crops(
        self,
        crops: list[Any],
        profile: RecognitionProfile = "default",
        *,
        model_preset: OCRModelPreset | None = None,
    ) -> list[OCRLine]:
        ...


def resolve_ocr_backend_config(
    config: OCRBackendConfig | None = None,
    *,
    model_preset: OCRModelPreset | None = None,
) -> OCRBackendConfig:
    resolved = config or OCRBackendConfig()
    if model_preset is None:
        return resolved
    return resolved.with_model_types(
        det_model_type=model_preset,
        cls_model_type=model_preset,
        rec_model_type=model_preset,
    )


def _resolve_rapidocr_model_path(
    config: OCRBackendConfig,
    preset: OCRModelPreset,
    component: Literal["det", "cls", "rec"],
) -> Path:
    """Resolve and validate one default RapidOCR ONNX model without loading it."""
    import rapidocr
    from rapidocr.inference_engine.base import FileInfo, InferSession
    from rapidocr.utils.download_file import DownloadFile, DownloadFileInput
    from rapidocr.utils.log import logger as rapidocr_logger
    from rapidocr.utils.typings import (
        EngineType,
        LangCls,
        LangDet,
        LangRec,
        ModelType,
        OCRVersion,
        TaskType,
    )

    component_settings: dict[str, tuple[str, str, Any, Any]] = {
        "det": (config.det_ocr_version, config.det_lang, TaskType.DET, LangDet),
        "cls": (config.cls_ocr_version, config.cls_lang, TaskType.CLS, LangCls),
        "rec": (config.rec_ocr_version, config.rec_lang, TaskType.REC, LangRec),
    }
    ocr_version, lang, task_type, lang_type = component_settings[component]
    file_info = FileInfo(
        engine_type=EngineType.ONNXRUNTIME,
        ocr_version=_map_enum(ocr_version, OCRVersion, "ocr_version"),
        task_type=task_type,
        lang_type=_map_enum(lang, lang_type, "lang_type"),
        model_type=_map_enum(preset, ModelType, "model_type"),
    )
    model_info = InferSession.get_model_url(file_info)
    package_file = getattr(rapidocr, "__file__", None)
    if package_file is None:
        raise RuntimeError("Unable to resolve the RapidOCR package directory")
    model_root = Path(package_file).resolve().parent / "models"
    model_root.mkdir(parents=True, exist_ok=True)
    model_path = model_root / Path(model_info["model_dir"]).name
    DownloadFile.run(
        DownloadFileInput(
            file_url=model_info["model_dir"],
            sha256=model_info.get("SHA256"),
            save_path=model_path,
            logger=rapidocr_logger,
        )
    )
    return model_path.resolve()


def create_ocr_engine(
    config: OCRBackendConfig | None = None,
    *,
    model_preset: OCRModelPreset | None = None,
) -> OCREngine:
    return OnDemandOCREngine(base_config=config, default_model_preset=model_preset)


def _build_fixed_ocr_engine(config: OCRBackendConfig) -> OCREngine:
    if config.backend != "rapidocr":
        raise ValueError(f"Unsupported OCR backend: {config.backend}")
    return RapidOCREngine(config)


class OnDemandOCREngine:
    def __init__(
        self,
        *,
        base_config: OCRBackendConfig | None = None,
        default_model_preset: OCRModelPreset | None = None,
        engine_builder: Callable[[OCRBackendConfig], OCREngine] | None = None,
    ):
        self._base_config = base_config or OCRBackendConfig()
        self._default_model_preset = default_model_preset
        self._engine_builder = engine_builder or _build_fixed_ocr_engine
        self._active_config: OCRBackendConfig | None = None
        self._active_engine: OCREngine | None = None

    def run(
        self,
        image_array: Any,
        image_name: str,
        *,
        model_preset: OCRModelPreset | None = None,
    ) -> OCRRun:
        return self._get_engine(model_preset=model_preset).run(image_array, image_name)

    def detect_text(
        self,
        image_array: Any,
        *,
        model_preset: OCRModelPreset | None = None,
    ) -> list[list[list[float]]]:
        return self._get_engine(model_preset=model_preset).detect_text(image_array)

    def recognize_crops(
        self,
        crops: list[Any],
        profile: RecognitionProfile = "default",
        *,
        model_preset: OCRModelPreset | None = None,
    ) -> list[OCRLine]:
        return self._get_engine(model_preset=model_preset).recognize_crops(crops, profile=profile)

    def unload(self) -> None:
        self._active_config = None
        self._active_engine = None
        gc.collect()

    def _get_engine(self, *, model_preset: OCRModelPreset | None) -> OCREngine:
        resolved = resolve_ocr_backend_config(
            self._base_config,
            model_preset=self._default_model_preset if model_preset is None else model_preset,
        )
        if self._active_engine is None or self._active_config != resolved:
            self.unload()
            self._active_engine = self._engine_builder(resolved)
            self._active_config = resolved
        return self._active_engine


def build_rapidocr_params(config: OCRBackendConfig) -> dict[str, object]:
    from rapidocr import LangCls, LangDet, LangRec, ModelType, OCRVersion

    use_cuda = _resolve_cuda_enabled(config)
    return {
        "Global.log_level": config.log_level,
        "EngineConfig.onnxruntime.use_cuda": use_cuda,
        "EngineConfig.onnxruntime.cuda_ep_cfg.device_id": config.cuda_device_id,
        "Det.lang_type": _map_enum(config.det_lang, LangDet, "det_lang"),
        "Det.ocr_version": _map_enum(config.det_ocr_version, OCRVersion, "det_ocr_version"),
        "Det.model_type": _map_enum(config.det_model_type, ModelType, "det_model_type"),
        "Cls.lang_type": _map_enum(config.cls_lang, LangCls, "cls_lang"),
        "Cls.ocr_version": _map_enum(config.cls_ocr_version, OCRVersion, "cls_ocr_version"),
        "Cls.model_type": _map_enum(config.cls_model_type, ModelType, "cls_model_type"),
        "Cls.cls_batch_num": config.cls_batch_num,
        "Rec.lang_type": _map_enum(config.rec_lang, LangRec, "rec_lang"),
        "Rec.ocr_version": _map_enum(config.rec_ocr_version, OCRVersion, "rec_ocr_version"),
        "Rec.model_type": _map_enum(config.rec_model_type, ModelType, "rec_model_type"),
        "Rec.rec_batch_num": config.rec_batch_num,
    }


class RapidOCREngine:
    def __init__(self, config: OCRBackendConfig):
        from rapidocr import RapidOCR

        self.config = config
        self._shape_log_context: str | None = None
        self._engine = RapidOCR(params=build_rapidocr_params(config))
        self._ort_bindings = _bind_rapidocr_ort_sessions(self._engine, config)
        rec_binding = self._ort_bindings.get("rec")
        rec_max_input_width = (
            _RAPIDOCR_REC_TENSORRT_MAX_WIDTH
            if rec_binding is not None
            and rec_binding.active_providers
            and rec_binding.active_providers[0] == "TensorrtExecutionProvider"
            else None
        )
        _install_ocr_shape_logging(
            self._engine,
            context_provider=lambda: self._shape_log_context,
            rec_max_input_width=rec_max_input_width,
        )
        self._log_execution_providers()

    def run(
        self,
        image_array: Any,
        image_name: str,
        *,
        model_preset: OCRModelPreset | None = None,
    ) -> OCRRun:
        _validate_fixed_engine_model_preset(self.config, model_preset)
        started = time.perf_counter()
        previous_context = getattr(self, "_shape_log_context", None)
        self._shape_log_context = image_name
        try:
            result = self._engine(image_array)
        finally:
            self._shape_log_context = previous_context
        wall_ms = (time.perf_counter() - started) * 1000.0
        component_times = list(getattr(result, "elapse_list", []) or [])
        component_times.extend([None] * (3 - len(component_times)))
        det_ms, cls_ms, rec_ms = [
            float(value) * 1000.0 if value is not None else 0.0
            for value in component_times[:3]
        ]
        logger.info(
            "OCR frame timing image=%s lines=%d det_ms=%.3f cls_ms=%.3f "
            "rec_ms=%.3f backend_total_ms=%.3f wall_ms=%.3f",
            image_name,
            len(_coerce_sequence(getattr(result, "txts", None))),
            det_ms,
            cls_ms,
            rec_ms,
            det_ms + cls_ms + rec_ms,
            wall_ms,
        )
        dump = _build_dump(image_name, result)
        return OCRRun(
            dump=dump,
            _write_visualization=lambda output_path: result.vis(str(output_path)),
        )

    def detect_text(
        self,
        image_array: Any,
        *,
        model_preset: OCRModelPreset | None = None,
    ) -> list[list[list[float]]]:
        _validate_fixed_engine_model_preset(self.config, model_preset)
        previous_use_cls = self._engine.use_cls
        previous_use_rec = self._engine.use_rec
        try:
            result = self._engine(image_array, use_cls=False, use_rec=False)
        finally:
            # RapidOCR persists non-None call options on the shared engine.
            # Detection-only overrides must not disable classification or
            # recognition for subsequent full-frame OCR calls.
            self._engine.use_cls = previous_use_cls
            self._engine.use_rec = previous_use_rec
        boxes = _coerce_sequence(getattr(result, "boxes", None))
        return [_normalize_box(box) for box in boxes]

    def recognize_crops(
        self,
        crops: list[Any],
        profile: RecognitionProfile = "default",
        *,
        model_preset: OCRModelPreset | None = None,
    ) -> list[OCRLine]:
        _validate_fixed_engine_model_preset(self.config, model_preset)
        if not crops:
            return []
        started = time.perf_counter()
        previous_context = getattr(self, "_shape_log_context", None)
        self._shape_log_context = f"crop:{profile}"
        try:
            if profile == "default":
                lines = self._recognize_default_crops(crops)
            elif profile == "digits":
                lines = [self._recognize_digits_crop(crop) for crop in crops]
            else:
                raise ValueError(f"Unsupported recognition profile: {profile}")
        finally:
            self._shape_log_context = previous_context
        logger.info(
            "OCR crop timing profile=%s crops=%d total_ms=%.3f",
            profile,
            len(crops),
            (time.perf_counter() - started) * 1000.0,
        )
        return lines

    def _recognize_default_crops(self, crops: list[Any]) -> list[OCRLine]:
        crop_images = [_ensure_three_channel(crop) for crop in crops]
        cls_started = time.perf_counter()
        if self._engine.use_cls:
            crop_images, _ = self._engine.cls_and_rotate(crop_images)
        cls_ms = (time.perf_counter() - cls_started) * 1000.0
        rec_started = time.perf_counter()
        rec_res = self._engine.recognize_txt(crop_images)
        rec_ms = (time.perf_counter() - rec_started) * 1000.0
        logger.info(
            "OCR crop component timing crops=%d cls_ms=%.3f rec_ms=%.3f",
            len(crop_images),
            cls_ms,
            rec_ms,
        )

        txts = _coerce_sequence(getattr(rec_res, "txts", None))
        scores = _coerce_sequence(getattr(rec_res, "scores", None))
        lines: list[OCRLine] = []
        for index, text in enumerate(txts):
            score = float(scores[index]) if index < len(scores) and scores[index] is not None else None
            lines.append(OCRLine(text=str(text), score=score, box=[]))
        return lines

    def _recognize_digits_crop(self, crop: Any) -> OCRLine:
        import numpy as np

        crop_bgr = _ensure_three_channel(crop)
        text_rec = self._engine.text_rec

        _, img_h, img_w = text_rec.rec_image_shape[:3]
        max_wh_ratio = max(img_w / img_h, crop_bgr.shape[1] / float(crop_bgr.shape[0]))
        norm_img = text_rec.resize_norm_img(crop_bgr, max_wh_ratio)
        norm_img_batch = np.expand_dims(norm_img, axis=0).astype(np.float32)
        preds = text_rec.session(norm_img_batch)

        text, score = _decode_digits_only_preds(preds, text_rec.postprocess_op)
        return OCRLine(text=text, score=score, box=[])

    def _log_execution_providers(self) -> None:
        component_sessions = {
            "det": _unwrap_rapidocr_session(getattr(self._engine, "text_det", None)),
            "cls": _unwrap_rapidocr_session(getattr(self._engine, "text_cls", None)),
            "rec": _unwrap_rapidocr_session(getattr(self._engine, "text_rec", None)),
        }
        available_providers = _get_onnxruntime_available_providers()
        active_providers = {
            name: session.get_providers()
            for name, session in component_sessions.items()
            if session is not None and hasattr(session, "get_providers")
        }
        requested_provider = _ort_runtime_config_from_ocr(self.config).preferred_provider
        logger.info(
            "RapidOCR initialized: requested_provider=%s use_gpu=%s cuda_device_id=%d "
            "tensorrt_cache_dir=%s "
            "available_ort_providers=%s active_component_providers=%s",
            requested_provider,
            self.config.use_gpu,
            self.config.cuda_device_id,
            self.config.tensorrt_cache_dir,
            available_providers,
            active_providers,
        )


def _map_enum(raw_value: str, enum_type: type[Any], field_name: str) -> Any:
    normalized = raw_value.strip().lower().replace("-", "")
    for item in enum_type:
        item_name = item.name.lower().replace("_", "")
        item_value = str(item.value).lower().replace("-", "")
        if normalized in (item_name, item_value):
            return item
    raise ValueError(f"Unsupported {field_name}: {raw_value}")


def _validate_fixed_engine_model_preset(
    config: OCRBackendConfig,
    model_preset: OCRModelPreset | None,
) -> None:
    if model_preset is None:
        return
    if (
        config.det_model_type == model_preset
        and config.cls_model_type == model_preset
        and config.rec_model_type == model_preset
    ):
        return
    raise ValueError(
        "This OCR engine instance is fixed to a different model preset; "
        "use create_ocr_engine() for on-demand switching."
    )


def _resolve_cuda_enabled(config: OCRBackendConfig) -> bool:
    if not config.use_gpu:
        logger.info("OCR backend configured for CPU execution")
        return False

    _preload_onnxruntime_gpu_dlls()
    available_providers = _get_onnxruntime_available_providers()
    if "CUDAExecutionProvider" in available_providers:
        logger.info(
            "Enabling CUDA for OCR backend on device %d; available ORT providers=%s",
            config.cuda_device_id,
            available_providers,
        )
        return True

    logger.warning(
        "GPU OCR requested but CUDAExecutionProvider is unavailable; falling back to CPU. available ORT providers=%s",
        available_providers,
    )
    return False


def _get_onnxruntime_available_providers() -> list[str]:
    return get_available_providers()


def _preload_onnxruntime_gpu_dlls() -> None:
    preload_onnxruntime_gpu_dlls()


def _ort_runtime_config_from_ocr(config: OCRBackendConfig) -> OrtRuntimeConfig:
    if not config.use_gpu:
        preferred_provider: Literal["tensorrt", "cuda", "cpu"] = "cpu"
    elif config.use_tensorrt:
        preferred_provider = "tensorrt"
    else:
        preferred_provider = "cuda"
    return OrtRuntimeConfig(
        preferred_provider=preferred_provider,
        cuda_device_id=config.cuda_device_id,
        cache_root=config.tensorrt_cache_dir,
        fp16=config.tensorrt_fp16_enable,
        engine_cache_enable=config.tensorrt_engine_cache_enable,
        timing_cache_enable=config.tensorrt_timing_cache_enable,
    )


def _unwrap_rapidocr_session(component: Any) -> Any | None:
    wrapper = getattr(component, "session", None)
    return getattr(wrapper, "session", None)


class _ShapeLoggingOrtSession:
    def __init__(
        self,
        session: Any,
        component_name: str,
        context_provider: Callable[[], str | None],
        *,
        max_input_width: int | None = None,
    ) -> None:
        self._session = session
        self._component_name = component_name
        self._context_provider = context_provider
        self._max_input_width = max_input_width

    def run(self, output_names: Any, input_feed: Any, *args: Any, **kwargs: Any) -> Any:
        shapes = {
            str(name): list(getattr(value, "shape", ()))
            for name, value in input_feed.items()
        }
        logger.info(
            "OCR ORT input shape context=%s component=%s inputs=%s",
            self._context_provider() or "unknown",
            self._component_name,
            shapes,
        )
        bounded_feed = input_feed
        if self._max_input_width is not None:
            bounded_feed = _bound_ocr_input_width(
                input_feed,
                component_name=self._component_name,
                max_width=self._max_input_width,
            )
        return self._session.run(output_names, bounded_feed, *args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._session, name)


def _install_ocr_shape_logging(
    rapidocr_engine: Any,
    *,
    context_provider: Callable[[], str | None],
    rec_max_input_width: int | None = None,
) -> None:
    for component_name, component in (
        ("det", getattr(rapidocr_engine, "text_det", None)),
        ("cls", getattr(rapidocr_engine, "text_cls", None)),
        ("rec", getattr(rapidocr_engine, "text_rec", None)),
    ):
        wrapper = getattr(component, "session", None)
        session = getattr(wrapper, "session", None)
        if session is None or isinstance(session, _ShapeLoggingOrtSession):
            continue
        wrapper.session = _ShapeLoggingOrtSession(
            session,
            component_name,
            context_provider,
            max_input_width=(
                rec_max_input_width if component_name == "rec" else None
            ),
        )


def _bound_ocr_input_width(
    input_feed: Any,
    *,
    component_name: str,
    max_width: int,
) -> Any:
    for input_name, value in input_feed.items():
        shape = tuple(int(dimension) for dimension in getattr(value, "shape", ()))
        if len(shape) != 4 or shape[-1] <= max_width:
            continue

        resized_value = _resize_nchw_width(value, max_width)
        bounded_feed = dict(input_feed)
        bounded_feed[input_name] = resized_value
        logger.warning(
            "OCR ORT input resized to TensorRT profile component=%s input=%s "
            "original_shape=%s resized_shape=%s",
            component_name,
            input_name,
            list(shape),
            list(resized_value.shape),
        )
        return bounded_feed
    return input_feed


def _resize_nchw_width(value: Any, width: int) -> Any:
    import cv2
    import numpy as np

    array = np.asarray(value)
    batch_size, channels, height, _ = array.shape
    resized_batch = np.empty(
        (batch_size, channels, height, width),
        dtype=array.dtype,
    )
    for index, image in enumerate(array):
        image_hwc = np.transpose(image, (1, 2, 0))
        resized_hwc = cv2.resize(
            image_hwc,
            (width, height),
            interpolation=cv2.INTER_AREA,
        )
        if resized_hwc.ndim == 2:
            resized_hwc = resized_hwc[:, :, np.newaxis]
        resized_batch[index] = np.transpose(resized_hwc, (2, 0, 1))
    return resized_batch


def _bind_rapidocr_ort_sessions(
    rapidocr_engine: Any,
    config: OCRBackendConfig,
) -> dict[str, OrtSessionBinding]:
    runtime_config = _ort_runtime_config_from_ocr(config)
    bindings: dict[str, OrtSessionBinding] = {}
    for component_name, component in (
        ("det", getattr(rapidocr_engine, "text_det", None)),
        ("cls", getattr(rapidocr_engine, "text_cls", None)),
        ("rec", getattr(rapidocr_engine, "text_rec", None)),
    ):
        session = _unwrap_rapidocr_session(component)
        model_path = getattr(session, "_model_path", None)
        if session is None or model_path is None:
            raise RuntimeError(
                f"RapidOCR {component_name} does not expose an ONNX Runtime session and model path"
            )
        profile = (
            _rapidocr_tensorrt_profile(component_name, session)
            if runtime_config.preferred_provider == "tensorrt"
            else None
        )
        bindings[component_name] = bind_ort_session(
            session,
            Path(model_path),
            runtime_config,
            profile,
        )

    logger.info(
        "Bound RapidOCR components through global ORT runtime: %s",
        {name: binding.active_providers for name, binding in bindings.items()},
    )
    return bindings


def _rapidocr_tensorrt_profile(
    component_name: str,
    session: Any,
) -> TensorRTShapeProfile:
    inputs = list(session.get_inputs())
    if len(inputs) != 1 or not getattr(inputs[0], "name", None):
        raise RuntimeError(
            f"RapidOCR {component_name} must expose exactly one named ONNX input"
        )
    input_name = str(inputs[0].name)
    shapes = {
        "det": (
            (1, 3, 32, 32),
            (1, 3, 736, 736),
            (1, 3, 2048, 2048),
        ),
        "cls": (
            (1, 3, 48, 192),
            (6, 3, 48, 192),
            (64, 3, 48, 192),
        ),
        "rec": (
            (1, 3, 48, 32),
            (8, 3, 48, 320),
            (16, 3, 48, _RAPIDOCR_REC_TENSORRT_MAX_WIDTH),
        ),
    }
    try:
        minimum, optimum, maximum = shapes[component_name]
    except KeyError as exc:
        raise ValueError(f"Unsupported RapidOCR component: {component_name}") from exc
    return TensorRTShapeProfile(
        min_shapes={input_name: minimum},
        opt_shapes={input_name: optimum},
        max_shapes={input_name: maximum},
    )


def _build_dump(image_name: str, result: Any) -> OCRDump:
    lines: list[OCRLine] = []
    boxes = _coerce_sequence(getattr(result, "boxes", None))
    txts = _coerce_sequence(getattr(result, "txts", None))
    scores = _coerce_sequence(getattr(result, "scores", None))

    count = max(len(boxes), len(txts), len(scores))
    for index in range(count):
        box = _normalize_box(boxes[index]) if index < len(boxes) else []
        text = str(txts[index]) if index < len(txts) else ""
        score = float(scores[index]) if index < len(scores) and scores[index] is not None else None
        lines.append(OCRLine(text=text, score=score, box=box))

    combined_text = "\n".join(line.text for line in lines if line.text)
    return OCRDump(
        image=image_name,
        line_count=len(lines),
        combined_text=combined_text,
        lines=lines,
    )


def _normalize_box(box: Any) -> list[list[float]]:
    normalized: list[list[float]] = []
    for point in box:
        if isinstance(point, (list, tuple)) and len(point) >= 2:
            normalized.append([float(point[0]), float(point[1])])
    return normalized


def _coerce_sequence(value: Any) -> list[Any]:
    if value is None:
        return []
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def _ensure_three_channel(image: Any) -> Any:
    import cv2

    if len(image.shape) == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 3:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)


def _decode_digits_only_preds(preds: Any, decoder: Any) -> tuple[str, float]:
    import numpy as np

    preds_array = preds[0] if isinstance(preds, (list, tuple)) else preds
    allowed_indices = [0] + [
        index for index, character in enumerate(decoder.character) if character.isdigit()
    ]
    restricted_preds = preds_array[:, :, allowed_indices]
    restricted_argmax = restricted_preds.argmax(axis=2)
    preds_idx = np.take(np.array(allowed_indices), restricted_argmax)
    preds_prob = restricted_preds.max(axis=2)

    line_results, _ = decoder.decode(
        preds_idx,
        preds_prob,
        return_word_box=False,
        remove_duplicate=True,
    )
    if not line_results:
        return "", 0.0
    return line_results[0]
