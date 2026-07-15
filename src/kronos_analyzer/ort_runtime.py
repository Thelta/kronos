from __future__ import annotations

from dataclasses import dataclass
import hashlib
from importlib import metadata
import json
import logging
import os
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence


PreferredProvider = Literal["tensorrt", "cuda", "cpu"]
ShapeMap = Mapping[str, Sequence[int]]
logger = logging.getLogger(__name__)

_WINDOWS_DLL_DIRECTORY_HANDLES: list[Any] = []
_WINDOWS_DLL_DIRECTORIES: set[str] = set()
_WINDOWS_TENSORRT_DLL_HANDLES: list[Any] = []


@dataclass(frozen=True)
class OrtRuntimeConfig:
    """Provider and persistent-cache policy shared by all ONNX runtime models."""

    preferred_provider: PreferredProvider = "tensorrt"
    cuda_device_id: int = 0
    cache_root: Path = Path(".cache/kronos/ort-tensorrt")
    fp16: bool = False
    engine_cache_enable: bool = True
    timing_cache_enable: bool = True

    def __post_init__(self) -> None:
        if self.preferred_provider not in ("tensorrt", "cuda", "cpu"):
            raise ValueError(f"Unsupported ORT provider: {self.preferred_provider}")
        if self.cuda_device_id < 0:
            raise ValueError("cuda_device_id must be non-negative")
        object.__setattr__(self, "cache_root", Path(self.cache_root))


@dataclass(frozen=True)
class TensorRTShapeProfile:
    """Explicit TensorRT optimization bounds for dynamic ONNX inputs."""

    min_shapes: ShapeMap
    opt_shapes: ShapeMap
    max_shapes: ShapeMap

    def __post_init__(self) -> None:
        normalized_min = _normalize_shape_map(self.min_shapes, "min_shapes")
        normalized_opt = _normalize_shape_map(self.opt_shapes, "opt_shapes")
        normalized_max = _normalize_shape_map(self.max_shapes, "max_shapes")
        key_sets = (set(normalized_min), set(normalized_opt), set(normalized_max))
        if not key_sets[0] or key_sets[0] != key_sets[1] or key_sets[0] != key_sets[2]:
            raise ValueError(
                "TensorRT min, opt, and max profiles must contain the same non-empty input names"
            )

        for input_name in sorted(key_sets[0]):
            min_shape = normalized_min[input_name]
            opt_shape = normalized_opt[input_name]
            max_shape = normalized_max[input_name]
            if len(min_shape) != len(opt_shape) or len(min_shape) != len(max_shape):
                raise ValueError(
                    f"TensorRT profile ranks differ for input {input_name!r}: "
                    f"min={min_shape}, opt={opt_shape}, max={max_shape}"
                )
            for dimension, (minimum, optimum, maximum) in enumerate(
                zip(min_shape, opt_shape, max_shape, strict=True)
            ):
                if not minimum <= optimum <= maximum:
                    raise ValueError(
                        f"TensorRT profile must satisfy min <= opt <= max for "
                        f"input {input_name!r} dimension {dimension}: "
                        f"{minimum} <= {optimum} <= {maximum}"
                    )

        object.__setattr__(self, "min_shapes", normalized_min)
        object.__setattr__(self, "opt_shapes", normalized_opt)
        object.__setattr__(self, "max_shapes", normalized_max)

    def provider_options(self) -> dict[str, str]:
        return {
            "trt_profile_min_shapes": _serialize_shape_map(self.min_shapes),
            "trt_profile_opt_shapes": _serialize_shape_map(self.opt_shapes),
            "trt_profile_max_shapes": _serialize_shape_map(self.max_shapes),
        }

    def fingerprint(self) -> str:
        payload = {
            "min": self.min_shapes,
            "opt": self.opt_shapes,
            "max": self.max_shapes,
        }
        return _hash_json(payload)[:16]


@dataclass(frozen=True)
class OrtSessionBinding:
    """An owned ORT session plus the resolved provider and cache diagnostics."""

    session: Any
    model_path: Path
    model_sha256: str
    active_providers: tuple[str, ...]
    engine_cache_path: Path | None
    timing_cache_path: Path | None

    def warmup(
        self,
        feeds: Mapping[str, Any],
        output_names: Sequence[str] | None = None,
    ) -> list[Any]:
        """Run representative inputs once, allowing TensorRT to build its engine cache."""
        return list(self.session.run(output_names, dict(feeds)))


@dataclass(frozen=True)
class TensorRTEngineCacheStatus:
    """Resolved TensorRT engine-cache files for one model/profile namespace."""

    model_sha256: str
    engine_cache_path: Path | None
    engine_files: tuple[Path, ...]
    profile_files: tuple[Path, ...]
    complete: bool


@dataclass(frozen=True)
class _TensorRTCachePaths:
    model_sha256: str
    engine: Path | None
    timing: Path | None


def create_ort_session(
    model_path: str | Path,
    config: OrtRuntimeConfig | None = None,
    profile: TensorRTShapeProfile | None = None,
    *,
    session_options: Any | None = None,
) -> OrtSessionBinding:
    """Create a new ORT session using the shared provider and cache policy."""
    resolved_path = _require_model_path(model_path)
    resolved_config = config or OrtRuntimeConfig()
    ort = _import_onnxruntime()
    providers, cache_paths, requested_tensorrt = _resolve_provider_configuration(
        resolved_path,
        resolved_config,
        profile,
    )

    try:
        session = ort.InferenceSession(
            str(resolved_path),
            sess_options=session_options,
            providers=providers,
        )
    except Exception as exc:
        if not requested_tensorrt:
            raise
        logger.warning(
            "TensorRT session initialization failed for %s; retrying with CUDA/CPU: %s",
            resolved_path,
            exc,
        )
        providers = _cuda_cpu_providers(ort.get_available_providers(), resolved_config)
        cache_paths = None
        requested_tensorrt = False
        session = ort.InferenceSession(
            str(resolved_path),
            sess_options=session_options,
            providers=providers,
        )

    session, cache_paths = _ensure_requested_provider_or_fallback(
        session=session,
        providers=providers,
        cache_paths=cache_paths,
        requested_tensorrt=requested_tensorrt,
        config=resolved_config,
    )
    return _binding_from_session(session, resolved_path, cache_paths)


def bind_ort_session(
    session: Any,
    model_path: str | Path,
    config: OrtRuntimeConfig | None = None,
    profile: TensorRTShapeProfile | None = None,
) -> OrtSessionBinding:
    """Reconfigure an existing ORT session using the shared provider and cache policy."""
    if not hasattr(session, "set_providers") or not hasattr(session, "get_providers"):
        raise TypeError("session must expose ONNX Runtime set_providers() and get_providers()")

    resolved_path = _require_model_path(model_path)
    resolved_config = config or OrtRuntimeConfig()
    providers, cache_paths, requested_tensorrt = _resolve_provider_configuration(
        resolved_path,
        resolved_config,
        profile,
    )
    try:
        session.set_providers(providers)
    except Exception as exc:
        if not requested_tensorrt:
            raise
        logger.warning(
            "TensorRT provider binding failed for %s; retrying with CUDA/CPU: %s",
            resolved_path,
            exc,
        )
        ort = _import_onnxruntime()
        providers = _cuda_cpu_providers(ort.get_available_providers(), resolved_config)
        cache_paths = None
        requested_tensorrt = False
        session.set_providers(providers)

    session, cache_paths = _ensure_requested_provider_or_fallback(
        session=session,
        providers=providers,
        cache_paths=cache_paths,
        requested_tensorrt=requested_tensorrt,
        config=resolved_config,
    )
    return _binding_from_session(session, resolved_path, cache_paths)


def get_available_providers() -> list[str]:
    try:
        ort = _import_onnxruntime()
    except ImportError:
        return []
    return list(ort.get_available_providers())


def inspect_tensorrt_engine_cache(
    model_path: str | Path,
    config: OrtRuntimeConfig,
    profile: TensorRTShapeProfile | None = None,
) -> TensorRTEngineCacheStatus:
    """Inspect the exact engine/profile namespace without creating an ORT session."""
    resolved_path = _require_model_path(model_path)
    cache_paths = _resolve_tensorrt_cache_paths(resolved_path, config, profile)
    engine_path = cache_paths.engine
    if engine_path is None or not engine_path.is_dir():
        return TensorRTEngineCacheStatus(
            model_sha256=cache_paths.model_sha256,
            engine_cache_path=engine_path,
            engine_files=(),
            profile_files=(),
            complete=False,
        )

    engine_files = tuple(sorted(engine_path.glob("*.engine")))
    profile_files = tuple(sorted(engine_path.glob("*.profile")))
    engine_stems = {path.stem for path in engine_files}
    profile_stems = {path.stem for path in profile_files}
    return TensorRTEngineCacheStatus(
        model_sha256=cache_paths.model_sha256,
        engine_cache_path=engine_path,
        engine_files=engine_files,
        profile_files=profile_files,
        complete=bool(engine_stems) and engine_stems == profile_stems,
    )


def preload_onnxruntime_gpu_dlls() -> None:
    try:
        ort = _import_onnxruntime()
    except ImportError:
        return

    preload = getattr(ort, "preload_dlls", None)
    if preload is None:
        logger.info("onnxruntime.preload_dlls is unavailable; skipping packaged GPU DLL preload")
        return
    try:
        preload(cuda=True, cudnn=True, msvc=True, directory="")
        logger.info("Preloaded ONNX Runtime GPU DLLs from packaged dependencies")
    except Exception as exc:
        logger.warning("Failed to preload ONNX Runtime GPU DLLs: %s", exc)


def _resolve_provider_configuration(
    model_path: Path,
    config: OrtRuntimeConfig,
    profile: TensorRTShapeProfile | None,
) -> tuple[list[Any], _TensorRTCachePaths | None, bool]:
    if config.preferred_provider == "cpu":
        return ["CPUExecutionProvider"], None, False

    preload_onnxruntime_gpu_dlls()
    ort = _import_onnxruntime()
    available = list(ort.get_available_providers())
    if config.preferred_provider == "cuda":
        return _cuda_cpu_providers(available, config), None, False

    try:
        _prepare_tensorrt_runtime()
    except Exception as exc:
        logger.warning("TensorRT runtime preparation failed; using CUDA/CPU: %s", exc)
        return _cuda_cpu_providers(available, config), None, False

    if "TensorrtExecutionProvider" not in available:
        logger.warning(
            "TensorrtExecutionProvider is unavailable; using CUDA/CPU. available=%s",
            available,
        )
        return _cuda_cpu_providers(available, config), None, False

    cache_paths = _resolve_tensorrt_cache_paths(model_path, config, profile)
    if cache_paths.engine is not None:
        cache_paths.engine.mkdir(parents=True, exist_ok=True)
    if cache_paths.timing is not None:
        cache_paths.timing.mkdir(parents=True, exist_ok=True)
    providers: list[Any] = [
        (
            "TensorrtExecutionProvider",
            _build_tensorrt_provider_options(config, cache_paths, profile),
        )
    ]
    providers.extend(_cuda_cpu_providers(available, config))
    return providers, cache_paths, True


def _ensure_requested_provider_or_fallback(
    *,
    session: Any,
    providers: list[Any],
    cache_paths: _TensorRTCachePaths | None,
    requested_tensorrt: bool,
    config: OrtRuntimeConfig,
) -> tuple[Any, _TensorRTCachePaths | None]:
    active = list(session.get_providers())
    if requested_tensorrt and (not active or active[0] != "TensorrtExecutionProvider"):
        logger.warning(
            "TensorRT was requested but ORT activated %s; rebinding to CUDA/CPU",
            active,
        )
        ort = _import_onnxruntime()
        fallback = _cuda_cpu_providers(ort.get_available_providers(), config)
        session.set_providers(fallback)
        cache_paths = None
        active = list(session.get_providers())
    logger.info("ORT session providers for %s: %s", providers[0], active)
    return session, cache_paths


def _binding_from_session(
    session: Any,
    model_path: Path,
    cache_paths: _TensorRTCachePaths | None,
) -> OrtSessionBinding:
    model_sha256 = cache_paths.model_sha256 if cache_paths else _sha256_file(model_path)
    return OrtSessionBinding(
        session=session,
        model_path=model_path,
        model_sha256=model_sha256,
        active_providers=tuple(session.get_providers()),
        engine_cache_path=cache_paths.engine if cache_paths else None,
        timing_cache_path=cache_paths.timing if cache_paths else None,
    )


def _cuda_cpu_providers(
    available_providers: Sequence[str],
    config: OrtRuntimeConfig,
) -> list[Any]:
    providers: list[Any] = []
    if "CUDAExecutionProvider" in available_providers:
        providers.append(
            ("CUDAExecutionProvider", {"device_id": str(config.cuda_device_id)})
        )
    else:
        logger.warning(
            "CUDAExecutionProvider is unavailable; using CPU. available=%s",
            list(available_providers),
        )
    providers.append("CPUExecutionProvider")
    return providers


def _resolve_tensorrt_cache_paths(
    model_path: Path,
    config: OrtRuntimeConfig,
    profile: TensorRTShapeProfile | None,
) -> _TensorRTCachePaths:
    model_sha256 = _sha256_file(model_path)
    runtime_payload = {
        "ort": _distribution_version("onnxruntime-gpu"),
        "tensorrt": _distribution_version("tensorrt-cu12"),
        "cuda_runtime": _distribution_version("nvidia-cuda-runtime-cu12"),
        "device": config.cuda_device_id,
        "fp16": config.fp16,
    }
    runtime_hash = _hash_json(runtime_payload)[:16]
    profile_hash = profile.fingerprint() if profile is not None else "default-profile"
    config_hash = _hash_json(
        {
            **runtime_payload,
            "engine_cache": config.engine_cache_enable,
            "timing_cache": config.timing_cache_enable,
            "profile": profile_hash,
        }
    )[:16]
    root = config.cache_root.expanduser().resolve()
    return _TensorRTCachePaths(
        model_sha256=model_sha256,
        engine=(
            root / "engines" / f"model-{model_sha256[:16]}" / config_hash
            if config.engine_cache_enable
            else None
        ),
        timing=(
            root / "timing" / runtime_hash if config.timing_cache_enable else None
        ),
    )


def _build_tensorrt_provider_options(
    config: OrtRuntimeConfig,
    cache_paths: _TensorRTCachePaths,
    profile: TensorRTShapeProfile | None,
) -> dict[str, str]:
    options = {
        "device_id": str(config.cuda_device_id),
        "trt_engine_cache_enable": str(config.engine_cache_enable),
        "trt_timing_cache_enable": str(config.timing_cache_enable),
        "trt_fp16_enable": str(config.fp16),
    }
    if cache_paths.engine is not None:
        options["trt_engine_cache_path"] = str(cache_paths.engine)
    if cache_paths.timing is not None:
        options["trt_timing_cache_path"] = str(cache_paths.timing)
    if profile is not None:
        options.update(profile.provider_options())
    return options


def _prepare_tensorrt_runtime() -> None:
    preload_onnxruntime_gpu_dlls()
    if os.name != "nt":
        return

    try:
        tensorrt_dist = metadata.distribution("tensorrt-cu12-libs")
    except metadata.PackageNotFoundError as exc:
        raise RuntimeError("tensorrt-cu12-libs is required for TensorRT inference") from exc

    site_packages = Path(tensorrt_dist.locate_file(""))
    tensorrt_libs = Path(tensorrt_dist.locate_file("tensorrt_libs"))
    dll_directories = [tensorrt_libs]
    nvidia_root = site_packages / "nvidia"
    if nvidia_root.is_dir():
        dll_directories.extend(
            path for path in sorted(nvidia_root.glob("*/bin")) if path.is_dir()
        )

    existing_path_entries = os.environ.get("PATH", "").split(os.pathsep)
    new_path_entries = [
        str(path) for path in dll_directories if str(path) not in existing_path_entries
    ]
    if new_path_entries:
        os.environ["PATH"] = os.pathsep.join((*new_path_entries, *existing_path_entries))

    add_dll_directory = getattr(os, "add_dll_directory", None)
    if add_dll_directory is not None:
        for path in dll_directories:
            path_str = str(path)
            if path_str in _WINDOWS_DLL_DIRECTORIES:
                continue
            _WINDOWS_DLL_DIRECTORY_HANDLES.append(add_dll_directory(path_str))
            _WINDOWS_DLL_DIRECTORIES.add(path_str)

    import ctypes

    if not _WINDOWS_TENSORRT_DLL_HANDLES:
        for dll_name in ("nvinfer_10.dll", "nvinfer_plugin_10.dll", "nvonnxparser_10.dll"):
            dll_path = tensorrt_libs / dll_name
            if dll_path.is_file():
                _WINDOWS_TENSORRT_DLL_HANDLES.append(ctypes.WinDLL(str(dll_path)))


def _normalize_shape_map(value: ShapeMap, field_name: str) -> dict[str, tuple[int, ...]]:
    normalized: dict[str, tuple[int, ...]] = {}
    for raw_name, raw_shape in value.items():
        name = str(raw_name)
        if not name or "," in name or ":" in name:
            raise ValueError(f"Invalid TensorRT profile input name in {field_name}: {name!r}")
        shape = tuple(int(dimension) for dimension in raw_shape)
        if not shape or any(dimension <= 0 for dimension in shape):
            raise ValueError(
                f"TensorRT profile dimensions must be positive for {name!r}: {shape}"
            )
        normalized[name] = shape
    return normalized


def _serialize_shape_map(value: ShapeMap) -> str:
    return ",".join(
        f"{name}:{'x'.join(str(dimension) for dimension in value[name])}"
        for name in sorted(value)
    )


def _require_model_path(model_path: str | Path) -> Path:
    resolved = Path(model_path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"ONNX model not found: {resolved}")
    return resolved


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _hash_json(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), default=list)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _distribution_version(distribution_name: str) -> str:
    try:
        return metadata.version(distribution_name)
    except metadata.PackageNotFoundError:
        return "unknown"


def _import_onnxruntime() -> Any:
    import onnxruntime as ort

    return ort


__all__ = [
    "OrtRuntimeConfig",
    "OrtSessionBinding",
    "TensorRTEngineCacheStatus",
    "TensorRTShapeProfile",
    "bind_ort_session",
    "create_ort_session",
    "get_available_providers",
    "inspect_tensorrt_engine_cache",
    "preload_onnxruntime_gpu_dlls",
]
