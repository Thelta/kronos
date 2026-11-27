from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
import hashlib
from importlib import metadata
import json
import logging
import os
from pathlib import Path
import threading
from typing import Any, Literal, Mapping, Sequence


PreferredProvider = Literal["tensorrt", "cuda", "cpu"]
CudaDeviceSchedule = Literal["auto", "blocking"]
ShapeMap = Mapping[str, Sequence[int]]
logger = logging.getLogger(__name__)

_CUDA_DEVICE_SCHEDULE_BLOCKING_SYNC = 0x04
_CUDA_DEVICE_SCHEDULE_MASK = 0x07

_WINDOWS_DLL_DIRECTORY_HANDLES: list[Any] = []
_WINDOWS_DLL_DIRECTORIES: set[str] = set()
_WINDOWS_TENSORRT_DLL_HANDLES: list[Any] = []
_GPU_DLL_PRELOAD_LOCK = threading.Lock()
_GPU_DLL_PRELOAD_COMPLETE = False
_TENSORRT_RUNTIME_LOCK = threading.Lock()
_TENSORRT_RUNTIME_PREPARED = False
_TENSORRT_LIBRARY_DISTRIBUTIONS: tuple[str, ...] = (
    "tensorrt-cu13-libs",
    "tensorrt-cu12-libs",
)


@dataclass(frozen=True)
class OrtRuntimeConfig:
    """Provider and persistent-cache policy shared by all ONNX runtime models."""

    preferred_provider: PreferredProvider = "tensorrt"
    cuda_device_id: int = 0
    cache_root: Path = Path(".cache/kronos/ort-tensorrt")
    fp16: bool = False
    engine_cache_enable: bool = True
    timing_cache_enable: bool = True
    # TensorRT builder effort, 0-5. ``None`` leaves the TensorRT default (3)
    # untouched; a set level selects its own engine-cache namespace.
    trt_builder_optimization_level: int | None = None
    # Opt-in TensorRT CUDA graph replay; no runtime path enables it today.
    # ORT only replays correctly for IO-bound, fixed-shape runs on stable
    # device addresses, and a plain ``session.run`` on a graph-enabled session
    # fails after the first call, so never set it on a config shared with
    # numpy-fed layers. It leaves the built engines unchanged, so it does not
    # affect the cache namespace.
    trt_cuda_graph_enable: bool = False

    def __post_init__(self) -> None:
        if self.preferred_provider not in ("tensorrt", "cuda", "cpu"):
            raise ValueError(f"Unsupported ORT provider: {self.preferred_provider}")
        if self.cuda_device_id < 0:
            raise ValueError("cuda_device_id must be non-negative")
        level = self.trt_builder_optimization_level
        if level is not None and (
            isinstance(level, bool) or not isinstance(level, int) or not 0 <= level <= 5
        ):
            raise ValueError("trt_builder_optimization_level must be an integer from 0 to 5")
        object.__setattr__(self, "cache_root", Path(self.cache_root))


def configure_cuda_device_schedule(
    schedule: CudaDeviceSchedule,
    *,
    device_ids: Sequence[int] = (0,),
) -> None:
    """Select how host threads wait at CUDA synchronization points.

    This must run before TorchCodec, PyTorch, ORT, or TensorRT creates CUDA
    work. ``auto`` deliberately leaves the CUDA runtime default untouched.
    """

    if schedule not in ("auto", "blocking"):
        raise ValueError(f"Unsupported CUDA device schedule: {schedule}")
    if schedule == "auto":
        logger.info("Using CUDA automatic device scheduling")
        return

    normalized_device_ids = tuple(dict.fromkeys(int(value) for value in device_ids))
    if not normalized_device_ids or any(value < 0 for value in normalized_device_ids):
        raise ValueError("CUDA schedule device IDs must be non-negative")

    import ctypes

    cudart = _load_packaged_cuda_runtime()
    previous_device = ctypes.c_int()
    _check_cuda_runtime_call(
        cudart,
        "cudaGetDevice",
        ctypes.byref(previous_device),
    )
    try:
        for device_id in normalized_device_ids:
            _check_cuda_runtime_call(cudart, "cudaSetDevice", device_id)
            _check_cuda_runtime_call(
                cudart,
                "cudaSetDeviceFlags",
                _CUDA_DEVICE_SCHEDULE_BLOCKING_SYNC,
            )
            active_flags = ctypes.c_uint()
            _check_cuda_runtime_call(
                cudart,
                "cudaGetDeviceFlags",
                ctypes.byref(active_flags),
            )
            if active_flags.value & _CUDA_DEVICE_SCHEDULE_MASK != (
                _CUDA_DEVICE_SCHEDULE_BLOCKING_SYNC
            ):
                raise RuntimeError(
                    "CUDA rejected blocking synchronization for "
                    f"device {device_id}: flags=0x{active_flags.value:x}"
                )
    finally:
        _check_cuda_runtime_call(
            cudart,
            "cudaSetDevice",
            previous_device.value,
        )

    logger.info(
        "Enabled CUDA blocking synchronization devices=%s",
        normalized_device_ids,
    )


def _load_packaged_cuda_runtime() -> Any:
    """Load the CUDA runtime shipped beside the installed PyTorch wheel."""

    import ctypes

    _, torch = _lazy_tensor_runtime()
    torch_lib = Path(torch.__file__).resolve().parent / "lib"
    candidates = (
        sorted(torch_lib.glob("cudart64_*.dll"))
        if os.name == "nt"
        else sorted(torch_lib.glob("libcudart.so*"))
    )
    if not candidates:
        raise RuntimeError(f"Packaged CUDA runtime is missing from {torch_lib}")
    cudart = ctypes.CDLL(str(candidates[-1]))
    cudart.cudaGetDevice.argtypes = [ctypes.POINTER(ctypes.c_int)]
    cudart.cudaGetDevice.restype = ctypes.c_int
    cudart.cudaSetDevice.argtypes = [ctypes.c_int]
    cudart.cudaSetDevice.restype = ctypes.c_int
    cudart.cudaSetDeviceFlags.argtypes = [ctypes.c_uint]
    cudart.cudaSetDeviceFlags.restype = ctypes.c_int
    cudart.cudaGetDeviceFlags.argtypes = [ctypes.POINTER(ctypes.c_uint)]
    cudart.cudaGetDeviceFlags.restype = ctypes.c_int
    cudart.cudaGetErrorString.argtypes = [ctypes.c_int]
    cudart.cudaGetErrorString.restype = ctypes.c_char_p
    return cudart


def _check_cuda_runtime_call(cudart: Any, name: str, *args: Any) -> None:
    status = int(getattr(cudart, name)(*args))
    if status == 0:
        return
    raw_message = cudart.cudaGetErrorString(status)
    message = (
        raw_message.decode("utf-8", errors="replace")
        if isinstance(raw_message, bytes)
        else str(raw_message or "unknown CUDA error")
    )
    raise RuntimeError(f"{name} failed with CUDA status {status}: {message}")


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


class OrtCudaOutputLease:
    """Exclusive lifetime owner for CUDA-resident ORT outputs.

    The returned output objects are deliberately opaque ``OrtValue`` instances.
    Consumers may inspect or adapt them while this lease is alive, but must not
    retain aliases after :meth:`release`.  A future Torch/DLPack adapter belongs
    at this boundary once its ownership contract is verified against the pinned
    ONNX Runtime and PyTorch versions.

    The input tensor and I/O binding are retained because ORT's device buffers
    and any aliases derived from them are only valid for the lease lifetime.
    ``release`` is explicit and strict: double release and output access after
    release raise ``RuntimeError``.  The lease can also be used as a context
    manager.
    """

    def __init__(
        self,
        *,
        outputs: Sequence[Any],
        output_names: Sequence[str],
        device_id: int,
        input_tensor: Any,
        binding: Any,
        on_release: Any | None = None,
    ) -> None:
        self._outputs: tuple[Any, ...] | None = tuple(outputs)
        self._input_tensor: Any | None = input_tensor
        self._binding: Any | None = binding
        self._on_release: Any | None = on_release
        self.output_names = tuple(output_names)
        self.device_id = int(device_id)
        self.estimated_bytes = sum(_estimate_ort_value_bytes(value) for value in outputs)

    @property
    def released(self) -> bool:
        return self._outputs is None

    @property
    def outputs(self) -> tuple[Any, ...]:
        """Opaque CUDA ``OrtValue`` outputs, valid only until release."""
        if self._outputs is None:
            raise RuntimeError("CUDA output lease has been released")
        return self._outputs

    def release(self) -> None:
        """Invalidate outputs and drop all objects that own their storage."""
        if self._outputs is None:
            raise RuntimeError("CUDA output lease has already been released")
        self._outputs = None
        self._binding = None
        self._input_tensor = None
        callback, self._on_release = self._on_release, None
        if callback is not None:
            callback()

    def compact(self, compactor: Any) -> Any:
        """Compact leased outputs and always release their full device buffers.

        ``compactor`` is the deliberately narrow adaptation boundary.  It must
        finish any device work and return storage independent of the leased ORT
        outputs.  This keeps fake runtimes testable without claiming that their
        opaque values can be zero-copy aliased by Torch.
        """
        if self._outputs is None:
            raise RuntimeError("CUDA output lease has been released")
        try:
            return compactor(self.outputs, self.device_id)
        finally:
            self.release()

    def __enter__(self) -> OrtCudaOutputLease:
        if self.released:
            raise RuntimeError("CUDA output lease has been released")
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _traceback: Any) -> None:
        self.release()


_ORT_ELEMENT_BYTES: dict[str, int] = {
    "bool": 1,
    "int8": 1,
    "uint8": 1,
    "float16": 2,
    "bfloat16": 2,
    "int16": 2,
    "uint16": 2,
    "float": 4,
    "float32": 4,
    "int32": 4,
    "uint32": 4,
    "double": 8,
    "float64": 8,
    "int64": 8,
    "uint64": 8,
    "complex64": 8,
    "complex128": 16,
}


def _estimate_ort_value_bytes(value: Any) -> int:
    """Estimate dense tensor storage without copying an OrtValue to the host."""
    shape_member = getattr(value, "shape", None)
    shape = shape_member() if callable(shape_member) else shape_member
    type_member = getattr(value, "data_type", None)
    data_type = type_member() if callable(type_member) else type_member
    if shape is None or data_type is None:
        return 0
    normalized_type = str(data_type).strip().lower()
    if normalized_type.startswith("tensor(") and normalized_type.endswith(")"):
        normalized_type = normalized_type[7:-1]
    element_bytes = _ORT_ELEMENT_BYTES.get(normalized_type)
    if element_bytes is None:
        return 0
    elements = 1
    try:
        for dimension in shape:
            dimension = int(dimension)
            if dimension < 0:
                return 0
            elements *= dimension
    except (TypeError, ValueError):
        return 0
    return elements * element_bytes


@dataclass(frozen=True)
class OrtSessionBinding:
    """An owned ORT session plus the resolved provider and cache diagnostics."""

    session: Any
    model_path: Path
    model_sha256: str
    active_providers: tuple[str, ...]
    engine_cache_path: Path | None
    timing_cache_path: Path | None
    _cuda_lease_state: list[bool] = field(
        default_factory=lambda: [False], compare=False, repr=False
    )
    _cuda_lease_lock: Any = field(
        default_factory=threading.Lock, compare=False, repr=False
    )
    _cuda_lease_semaphore: Any = field(
        default_factory=lambda: threading.BoundedSemaphore(1),
        compare=False,
        repr=False,
    )

    def warmup(
        self,
        feeds: Mapping[str, Any],
        output_names: Sequence[str] | None = None,
    ) -> list[Any]:
        """Run representative inputs once, allowing TensorRT to build its engine cache."""
        return list(self.session.run(output_names, dict(feeds)))

    def run_torch_input(
        self,
        input_tensor: Any,
        *,
        input_name: str | None = None,
        output_names: Sequence[str] | None = None,
    ) -> list[Any]:
        """Run one contiguous CUDA torch tensor without staging it through NumPy."""
        np, torch = _lazy_tensor_runtime()

        if not isinstance(input_tensor, torch.Tensor) or not input_tensor.is_cuda:
            raise TypeError("run_torch_input requires a CUDA torch.Tensor")
        if input_tensor.dtype is not torch.float32:
            raise TypeError("ORT CUDA-bound input must have dtype torch.float32")
        if not input_tensor.is_contiguous():
            raise ValueError("ORT CUDA-bound input must be contiguous")

        native_session = self.session
        # OCR shape logging wraps the native session but deliberately proxies
        # all ORT methods. Unwrap when available so fake/native IOBinding both
        # see the real session object.
        native_session = getattr(native_session, "_session", native_session)
        inputs = list(native_session.get_inputs())
        resolved_input_name = input_name or (
            str(inputs[0].name) if len(inputs) == 1 else None
        )
        if not resolved_input_name:
            raise ValueError("input_name is required for a multi-input ORT session")
        resolved_outputs = list(output_names) if output_names is not None else [
            str(output.name) for output in native_session.get_outputs()
        ]

        device_index = input_tensor.device.index
        if device_index is None:
            device_index = 0
        # PyTorch preprocessing may have been enqueued on a non-ORT stream.
        # Completing it before handing ORT the raw pointer makes ownership and
        # readiness explicit; the tensor remains strongly referenced below.
        torch.cuda.current_stream(input_tensor.device).synchronize()
        binding = native_session.io_binding()
        binding.bind_input(
            name=resolved_input_name,
            device_type="cuda",
            device_id=device_index,
            element_type=np.float32,
            shape=tuple(input_tensor.shape),
            buffer_ptr=input_tensor.data_ptr(),
        )
        for output_name in resolved_outputs:
            binding.bind_output(output_name, "cpu")
        binding.synchronize_inputs()
        native_session.run_with_iobinding(binding)
        binding.synchronize_outputs()
        # Detector postprocessing is NumPy/OpenCV based, so only outputs cross
        # to host. `input_tensor` is still alive until the call completes.
        return list(binding.copy_outputs_to_cpu())

    def run_torch_input_cuda_outputs(
        self,
        input_tensor: Any,
        *,
        input_name: str | None = None,
        output_names: Sequence[str] | None = None,
        wait_for_output_lease: bool = False,
    ) -> OrtCudaOutputLease:
        """Run a CUDA tensor and lease CUDA-resident opaque ORT outputs.

        This is additive to :meth:`run_torch_input`, whose host-copy behavior is
        intentionally unchanged.  Callers must release the result (or use it as
        a context manager) before discarding it.
        """
        np, torch = _lazy_tensor_runtime()

        if not self._cuda_lease_semaphore.acquire(blocking=wait_for_output_lease):
            raise RuntimeError(
                "only one in-flight CUDA output lease is allowed per ORT session"
            )
        with self._cuda_lease_lock:
            self._cuda_lease_state[0] = True

        def release_slot() -> None:
            with self._cuda_lease_lock:
                self._cuda_lease_state[0] = False
            self._cuda_lease_semaphore.release()

        try:
            if not isinstance(input_tensor, torch.Tensor) or not input_tensor.is_cuda:
                raise TypeError("run_torch_input_cuda_outputs requires a CUDA torch.Tensor")
            if input_tensor.dtype is not torch.float32:
                raise TypeError("ORT CUDA-bound input must have dtype torch.float32")
            if not input_tensor.is_contiguous():
                raise ValueError("ORT CUDA-bound input must be contiguous")
            if not any(
                provider in ("CUDAExecutionProvider", "TensorrtExecutionProvider")
                for provider in self.active_providers
            ):
                raise RuntimeError("CUDA-resident outputs require an active CUDA or TensorRT provider")

            native_session = getattr(self.session, "_session", self.session)
            inputs = list(native_session.get_inputs())
            resolved_input_name = input_name or (
                str(inputs[0].name) if len(inputs) == 1 else None
            )
            if not resolved_input_name:
                raise ValueError("input_name is required for a multi-input ORT session")
            resolved_outputs = list(output_names) if output_names is not None else [
                str(output.name) for output in native_session.get_outputs()
            ]

            device_index = input_tensor.device.index
            if device_index is None:
                device_index = 0
            torch.cuda.current_stream(input_tensor.device).synchronize()
            binding = native_session.io_binding()
            binding.bind_input(
                name=resolved_input_name,
                device_type="cuda",
                device_id=device_index,
                element_type=np.float32,
                shape=tuple(input_tensor.shape),
                buffer_ptr=input_tensor.data_ptr(),
            )
            for output_name in resolved_outputs:
                binding.bind_output(output_name, "cuda", device_index)
            binding.synchronize_inputs()
            native_session.run_with_iobinding(binding)
            binding.synchronize_outputs()
            outputs = list(binding.get_outputs())
            return OrtCudaOutputLease(
                outputs=outputs,
                output_names=resolved_outputs,
                device_id=device_index,
                input_tensor=input_tensor,
                binding=binding,
                on_release=release_slot,
            )
        except BaseException:
            release_slot()
            raise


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


@dataclass(frozen=True, slots=True)
class OnnxInputSignature:
    """Name, declared shape, and custom metadata of a single-input ONNX model."""

    name: str
    shape: tuple[int | str | None, ...]
    metadata: Mapping[str, str]


def inspect_onnx_input(model_path: str | Path) -> OnnxInputSignature:
    """Read a model's only input through an unoptimized CPU session.

    Used to size a TensorRT profile before the real session exists; it never
    builds or touches TensorRT engines.
    """
    resolved_path = _require_model_path(model_path)
    # Keep the GPU DLL setup ahead of the first ORT import, as in create_ort_session.
    preload_onnxruntime_gpu_dlls()
    ort = _import_onnxruntime()
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = ort.InferenceSession(
        str(resolved_path),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )
    inputs = list(session.get_inputs())
    if len(inputs) != 1:
        raise ValueError(f"{resolved_path} must expose exactly one input, found {len(inputs)}")
    return OnnxInputSignature(
        name=str(inputs[0].name),
        shape=tuple(inputs[0].shape),
        metadata=dict(session.get_modelmeta().custom_metadata_map),
    )


def batch_range_profile(
    input_name: str,
    item_shape: Sequence[int],
    max_batch_size: int,
) -> TensorRTShapeProfile:
    """Cover every batch size from 1 to ``max_batch_size`` with one engine.

    Without an explicit profile ORT records only the batch sizes seen so far
    and rebuilds the engine whenever a call falls outside them. TensorRT's
    tactic timing during such a rebuild deadlocks against concurrent
    pageable device-to-host copies until its wait kernel times out (~6.8 s per
    tactic), which stalled the burst post-pass for hours.
    """
    if max_batch_size < 1:
        raise ValueError("max_batch_size must be at least 1")
    item = tuple(int(value) for value in item_shape)
    if not item or any(value <= 0 for value in item):
        raise ValueError(f"item_shape must contain positive dimensions: {item}")
    return TensorRTShapeProfile(
        min_shapes={input_name: (1, *item)},
        opt_shapes={input_name: (max_batch_size, *item)},
        max_shapes={input_name: (max_batch_size, *item)},
    )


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
    if resolved_config.preferred_provider != "cpu":
        # On Windows ORT documents that PyTorch must be imported before ORT so
        # its CUDA/cuDNN DLLs are discoverable by CUDA and TensorRT EPs.
        preload_onnxruntime_gpu_dlls()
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
        preload_onnxruntime_gpu_dlls()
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
    """Prepare the process-local GPU DLL search path before importing ORT.

    PyTorch's CUDA 13 wheels package CUDA, cuDNN, and other NVIDIA DLLs in
    ``torch/lib``.  Windows does not discover those DLLs for ORT worker
    processes automatically.  Keep the ``add_dll_directory`` handles alive
    for the process rather than mutating ``PATH``; spawned workers run this
    function independently before constructing an ORT session.
    """
    global _GPU_DLL_PRELOAD_COMPLETE
    if _GPU_DLL_PRELOAD_COMPLETE:
        return
    with _GPU_DLL_PRELOAD_LOCK:
        if _GPU_DLL_PRELOAD_COMPLETE:
            return
        if os.name == "nt":
            try:
                _prepare_windows_pytorch_dlls()
            except RuntimeError as exc:
                # Keep the CPU path usable in deliberately CPU-only installs. A
                # GPU request will subsequently resolve to ORT's available
                # providers and report its normal CUDA/CPU fallback.
                logger.warning("Unable to prepare PyTorch GPU DLLs: %s", exc)
        try:
            ort = _import_onnxruntime()
        except ImportError:
            _GPU_DLL_PRELOAD_COMPLETE = True
            return

        preload = getattr(ort, "preload_dlls", None)
        if preload is None:
            logger.info("onnxruntime.preload_dlls is unavailable; skipping packaged GPU DLL preload")
            _GPU_DLL_PRELOAD_COMPLETE = True
            return
        try:
            preload(cuda=True, cudnn=True, msvc=True, directory="")
            logger.info("Preloaded ONNX Runtime GPU DLLs from packaged dependencies")
        except Exception as exc:
            logger.warning("Failed to preload ONNX Runtime GPU DLLs: %s", exc)
        _GPU_DLL_PRELOAD_COMPLETE = True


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
        **_tensorrt_runtime_identity(),
        "device": config.cuda_device_id,
        "fp16": config.fp16,
    }
    runtime_hash = _hash_json(runtime_payload)[:16]
    profile_hash = profile.fingerprint() if profile is not None else "default-profile"
    config_payload = {
        **runtime_payload,
        "engine_cache": config.engine_cache_enable,
        "timing_cache": config.timing_cache_enable,
        "profile": profile_hash,
    }
    if config.trt_builder_optimization_level is not None:
        # Only a set level joins the hash, so existing default-level engine
        # caches keep their namespace.
        config_payload["builder_optimization_level"] = config.trt_builder_optimization_level
    config_hash = _hash_json(config_payload)[:16]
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
    if config.trt_builder_optimization_level is not None:
        options["trt_builder_optimization_level"] = str(config.trt_builder_optimization_level)
    if config.trt_cuda_graph_enable:
        options["trt_cuda_graph_enable"] = "True"
    if cache_paths.engine is not None:
        options["trt_engine_cache_path"] = str(cache_paths.engine)
    if cache_paths.timing is not None:
        options["trt_timing_cache_path"] = str(cache_paths.timing)
    if profile is not None:
        options.update(profile.provider_options())
    return options


def _prepare_tensorrt_runtime() -> None:
    global _TENSORRT_RUNTIME_PREPARED
    if _TENSORRT_RUNTIME_PREPARED:
        return
    with _TENSORRT_RUNTIME_LOCK:
        if _TENSORRT_RUNTIME_PREPARED:
            return
        _prepare_tensorrt_runtime_once()
        _TENSORRT_RUNTIME_PREPARED = True


def _prepare_tensorrt_runtime_once() -> None:
    preload_onnxruntime_gpu_dlls()
    if os.name != "nt":
        return

    resolved_distribution = _find_tensorrt_library_distribution()
    if resolved_distribution is None:
        candidates = ", ".join(_TENSORRT_LIBRARY_DISTRIBUTIONS)
        raise RuntimeError(
            "A TensorRT library distribution is required for TensorRT inference; "
            f"looked for: {candidates}"
        )
    distribution_name, tensorrt_dist = resolved_distribution

    site_packages = Path(tensorrt_dist.locate_file(""))
    tensorrt_libs = Path(tensorrt_dist.locate_file("tensorrt_libs"))
    dll_directories = [tensorrt_libs]
    nvidia_root = site_packages / "nvidia"
    if nvidia_root.is_dir():
        for bin_directory in sorted(nvidia_root.rglob("bin")):
            if not bin_directory.is_dir():
                continue
            dll_directories.append(bin_directory)
            # CUDA 13's Windows wheel stores cudart in bin/x86_64.
            dll_directories.extend(
                path for path in sorted(bin_directory.iterdir()) if path.is_dir()
            )
    _add_windows_dll_directories(dll_directories)
    logger.info(
        "Prepared TensorRT Windows DLL directories distribution=%s directories=%s",
        distribution_name,
        [str(path) for path in dll_directories],
    )

    import ctypes

    if not _WINDOWS_TENSORRT_DLL_HANDLES:
        dll_names = [
            "nvinfer_10.dll",
            "nvinfer_plugin_10.dll",
            "nvonnxparser_10.dll",
            *(
                path.name
                for path in sorted(tensorrt_libs.glob("nvinfer_builder_resource_*.dll"))
            ),
        ]
        for dll_name in dll_names:
            dll_path = tensorrt_libs / dll_name
            if dll_path.is_file():
                _WINDOWS_TENSORRT_DLL_HANDLES.append(ctypes.WinDLL(str(dll_path)))


def _prepare_windows_pytorch_dlls() -> None:
    """Load PyTorch first and register its bundled CUDA 13 DLL directory."""
    try:
        _, torch = _lazy_tensor_runtime()
    except Exception as exc:
        raise RuntimeError(
            "PyTorch must be importable before ONNX Runtime GPU initialization on Windows"
        ) from exc

    torch_lib = Path(torch.__file__).resolve().parent / "lib"
    if not torch_lib.is_dir():
        raise RuntimeError(f"PyTorch DLL directory is missing: {torch_lib}")
    _add_windows_dll_directories([torch_lib])


def _add_windows_dll_directories(directories: Sequence[Path]) -> None:
    """Register existing DLL directories and retain their Windows handles."""
    add_dll_directory = getattr(os, "add_dll_directory", None)
    if add_dll_directory is None:
        return
    for directory in directories:
        if not directory.is_dir():
            continue
        directory_str = str(directory.resolve())
        if directory_str in _WINDOWS_DLL_DIRECTORIES:
            continue
        _WINDOWS_DLL_DIRECTORY_HANDLES.append(add_dll_directory(directory_str))
        _WINDOWS_DLL_DIRECTORIES.add(directory_str)


def _find_tensorrt_library_distribution() -> tuple[str, Any] | None:
    """Return the installed TensorRT CUDA library package, preferring CUDA 13."""
    for distribution_name in _TENSORRT_LIBRARY_DISTRIBUTIONS:
        try:
            return distribution_name, metadata.distribution(distribution_name)
        except metadata.PackageNotFoundError:
            continue
    return None


def _tensorrt_runtime_identity() -> dict[str, str]:
    """Include the actual installed TensorRT CUDA package in cache identities."""
    resolved_distribution = _find_tensorrt_library_distribution()
    if resolved_distribution is None:
        return {
            "tensorrt_distribution": "unknown",
            "tensorrt": "unknown",
            "cuda_runtime": "unknown",
        }
    distribution_name, distribution = resolved_distribution
    return {
        "tensorrt_distribution": distribution_name,
        "tensorrt": distribution.version,
        "torch": _distribution_version("torch"),
        "cuda_runtime": _distribution_version(
            "nvidia-cuda-runtime-cu13"
            if "cu13" in distribution_name
            else "nvidia-cuda-runtime-cu12"
        ),
    }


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


@lru_cache(maxsize=1)
def _lazy_tensor_runtime() -> tuple[Any, Any]:
    """Import NumPy and Torch once for process-local tensor interoperability."""

    import numpy as np
    import torch

    return np, torch


__all__ = [
    "OnnxInputSignature",
    "OrtCudaOutputLease",
    "OrtRuntimeConfig",
    "OrtSessionBinding",
    "TensorRTEngineCacheStatus",
    "TensorRTShapeProfile",
    "batch_range_profile",
    "bind_ort_session",
    "create_ort_session",
    "get_available_providers",
    "inspect_onnx_input",
    "inspect_tensorrt_engine_cache",
    "preload_onnxruntime_gpu_dlls",
]
