from __future__ import annotations

from dataclasses import dataclass, field
import gc
import json
from pathlib import Path
import threading
from typing import TYPE_CHECKING, Any, Mapping, Sequence, TypeVar

from kronos_shared.skill_state import NATIVE_SKILL_STATES, NATIVE_SKILL_STATE_COUNT, EMPTY_SKILL_STATE_INDEX, SKILL_STATE_CONTRACT_VERSION

from .ort_runtime import (
    OrtRuntimeConfig,
    OrtSessionBinding,
    TensorRTShapeProfile,
    batch_range_profile,
    bind_ort_session,
    create_ort_session,
    inspect_onnx_input,
)
from .pipeline_profiler import PipelineProfiler, profile_span

if TYPE_CHECKING:
    import numpy as np

    from .ocr_engine import OCRBackendConfig, OCREngine, OCRModelPreset, OCRRun
    from .schemas import OCRLine


LayerT = TypeVar("LayerT", bound="OrtModelLayer")


class OrtModelLayer:
    """Named-input/output adapter around one globally configured ORT session."""

    def __init__(
        self,
        binding: OrtSessionBinding,
        *,
        profiler: PipelineProfiler | None = None,
        profile_model_name: str | None = None,
    ):
        self.binding = binding
        self._profiler = profiler
        self._profile_model_name = profile_model_name
        self._runtime_owner_thread_id: int | None = None
        self.input_names = tuple(item.name for item in binding.session.get_inputs())
        self.output_names = tuple(item.name for item in binding.session.get_outputs())
        if not self.input_names:
            raise ValueError(f"ONNX model has no inputs: {binding.model_path}")
        if not self.output_names:
            raise ValueError(f"ONNX model has no outputs: {binding.model_path}")

    @property
    def session(self) -> Any:
        return self.binding.session

    @property
    def active_providers(self) -> tuple[str, ...]:
        return self.binding.active_providers

    @classmethod
    def create(
        cls: type[LayerT],
        model_path: str | Path,
        runtime: OrtRuntimeConfig | None = None,
        profile: TensorRTShapeProfile | None = None,
    ) -> LayerT:
        return cls(create_ort_session(model_path, runtime, profile))

    @classmethod
    def bind_existing(
        cls: type[LayerT],
        session: Any,
        model_path: str | Path,
        runtime: OrtRuntimeConfig | None = None,
        profile: TensorRTShapeProfile | None = None,
    ) -> LayerT:
        return cls(bind_ort_session(session, model_path, runtime, profile))

    def run(
        self,
        feeds: Mapping[str, Any],
        output_names: Sequence[str] | None = None,
        *,
        profile_args: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        self._assert_runtime_owner()
        self._validate_feeds(feeds)
        requested_outputs = tuple(output_names or self.output_names)
        unknown_outputs = [name for name in requested_outputs if name not in self.output_names]
        if unknown_outputs:
            raise ValueError(f"Unknown ONNX model outputs: {unknown_outputs}")
        if self._profiler is None or self._profile_model_name is None:
            values = self.session.run(list(requested_outputs), dict(feeds))
        else:
            with profile_span(
                self._profiler,
                "model",
                f"model.{self._profile_model_name}.session_run",
                _model_run_args(feeds, self.active_providers, profile_args),
            ):
                values = self.session.run(list(requested_outputs), dict(feeds))
        if len(values) != len(requested_outputs):
            raise RuntimeError(
                f"ORT returned {len(values)} outputs for {len(requested_outputs)} names"
            )
        return dict(zip(requested_outputs, values, strict=True))

    def run_input(
        self,
        value: Any,
        output_names: Sequence[str] | None = None,
        *,
        profile_args: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        if len(self.input_names) != 1:
            raise ValueError(
                f"run_input() requires one model input, found {self.input_names}"
            )
        return self.run(
            {self.input_names[0]: value}, output_names, profile_args=profile_args
        )

    def run_torch_input(
        self,
        tensor: Any,
        output_names: Sequence[str] | None = None,
        *,
        profile_args: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Run one contiguous CUDA float32 tensor through IO binding, outputs on host."""

        if len(self.input_names) != 1:
            raise ValueError(
                f"run_torch_input() requires one model input, found {self.input_names}"
            )
        self._assert_runtime_owner()
        requested_outputs = tuple(output_names or self.output_names)
        unknown_outputs = [name for name in requested_outputs if name not in self.output_names]
        if unknown_outputs:
            raise ValueError(f"Unknown ONNX model outputs: {unknown_outputs}")

        def execute() -> list[Any]:
            return self.binding.run_torch_input(
                tensor,
                input_name=self.input_names[0],
                output_names=requested_outputs,
            )

        if self._profiler is None or self._profile_model_name is None:
            values = execute()
        else:
            with profile_span(
                self._profiler,
                "model",
                f"model.{self._profile_model_name}.session_run",
                _model_run_args(
                    {self.input_names[0]: tensor}, self.active_providers, profile_args
                ),
            ):
                values = execute()
        if len(values) != len(requested_outputs):
            raise RuntimeError(
                f"ORT returned {len(values)} outputs for {len(requested_outputs)} names"
            )
        return dict(zip(requested_outputs, values, strict=True))

    def warmup(
        self,
        feeds: Mapping[str, Any],
        output_names: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        self._assert_runtime_owner()
        self._validate_feeds(feeds)
        requested_outputs = tuple(output_names or self.output_names)
        values = self.binding.warmup(feeds, requested_outputs)
        return dict(zip(requested_outputs, values, strict=True))

    def release_runtime_session(self) -> None:
        """Drop the ORT session from its claimed, quiescent owner thread."""

        self._assert_runtime_owner()
        binding = self.binding
        self.binding = None
        del binding
        gc.collect()

    def release_runtime_owner(self) -> None:
        """Hand the loaded session to a later owner thread, from the current owner."""

        self._assert_runtime_owner()
        self._runtime_owner_thread_id = None

    def claim_runtime_owner(self) -> None:
        """Bind all future inference and cleanup to this thread."""

        thread_id = threading.get_ident()
        owner_thread_id = self._runtime_owner_thread_id
        if owner_thread_id is None:
            self._runtime_owner_thread_id = thread_id
        elif owner_thread_id != thread_id:
            raise RuntimeError(
                "ORT model runtime is owned by a different thread: "
                f"owner={owner_thread_id} current={thread_id}"
            )

    def _assert_runtime_owner(self) -> None:
        owner_thread_id = self._runtime_owner_thread_id
        if owner_thread_id is not None and owner_thread_id != threading.get_ident():
            raise RuntimeError(
                "ORT model runtime is owned by a different thread: "
                f"owner={owner_thread_id} current={threading.get_ident()}"
            )

    def _validate_feeds(self, feeds: Mapping[str, Any]) -> None:
        missing = [name for name in self.input_names if name not in feeds]
        if missing:
            raise ValueError(f"Missing ONNX model inputs: {missing}")


class OCRModelLayer:
    """Complete OCR layer backed by the configured OCREngine."""

    def __init__(
        self,
        config: OCRBackendConfig | None = None,
        *,
        model_preset: OCRModelPreset | None = None,
        engine: OCREngine | None = None,
    ) -> None:
        if config is None:
            from .ocr_engine import OCRBackendConfig

            config = OCRBackendConfig()
        if engine is None:
            from .ocr_engine import create_ocr_engine

            engine = create_ocr_engine(config, model_preset=model_preset)
        self.config = config
        self.model_preset = model_preset
        self.engine = engine

    def predict(self, image: Any, image_name: str = "image") -> OCRRun:
        _validate_bgr_image(image)
        return self.engine.run(image, image_name, model_preset=self.model_preset)

    def detect_text(self, image: Any) -> list[list[list[float]]]:
        _validate_bgr_image(image)
        return self.engine.detect_text(image, model_preset=self.model_preset)

    def recognize_crops(
        self,
        crops: list[Any],
        profile: str = "default",
    ) -> list[OCRLine]:
        for crop in crops:
            _validate_bgr_image(crop)
        return self.engine.recognize_crops(
            crops,
            profile=profile,  # type: ignore[arg-type]
            model_preset=self.model_preset,
        )


@dataclass(frozen=True)
class YOLOModelConfig:
    model_path: Path
    runtime: OrtRuntimeConfig = field(default_factory=OrtRuntimeConfig)
    profile: TensorRTShapeProfile | None = None
    input_size: tuple[int, int] | None = None
    confidence_threshold: float = 0.25
    class_names: tuple[str, ...] = ()
    letterbox_value: int = 114
    # Letterbox on the GPU when the ORT session runs on CUDA/TensorRT; the
    # cv2 path stays as the fallback and as the parity reference.
    gpu_preprocess: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "model_path", Path(self.model_path))
        if self.input_size is not None:
            size = tuple(int(value) for value in self.input_size)
            if len(size) != 2 or any(value <= 0 for value in size):
                raise ValueError(f"YOLO input_size must be two positive integers: {size}")
            object.__setattr__(self, "input_size", size)
        if not 0.0 <= self.confidence_threshold <= 1.0:
            raise ValueError("YOLO confidence_threshold must be between 0 and 1")
        if not 0 <= self.letterbox_value <= 255:
            raise ValueError("YOLO letterbox_value must be between 0 and 255")
        object.__setattr__(self, "class_names", tuple(str(name) for name in self.class_names))


@dataclass(frozen=True)
class Detection:
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    class_id: int
    class_name: str

    @property
    def box(self) -> tuple[float, float, float, float]:
        return self.x1, self.y1, self.x2, self.y2


@dataclass(frozen=True)
class _LetterboxTransform:
    original_height: int
    original_width: int
    scale: float
    pad_x: int
    pad_y: int


class YOLOModelLayer(OrtModelLayer):
    """YOLO26 end-to-end portrait detector using an ORT session."""

    REQUIRED_OUTPUT_FORMAT = "yolo26_end2end"

    def __init__(
        self,
        config: YOLOModelConfig,
        *,
        binding: OrtSessionBinding | None = None,
        profiler: PipelineProfiler | None = None,
    ) -> None:
        self.config = config
        super().__init__(
            binding
            or create_ort_session(config.model_path, config.runtime, config.profile),
            profiler=profiler,
            profile_model_name="raid_skill.yolo",
        )
        self.metadata = _model_metadata(self.session)
        _require_metadata_value(self.metadata, "model_kind", "yolo")
        _require_metadata_value(self.metadata, "input_layout", "NCHW")
        _require_metadata_value(self.metadata, "input_color", "RGB")
        _require_metadata_value(
            self.metadata,
            "output_format",
            self.REQUIRED_OUTPUT_FORMAT,
        )
        if len(self.input_names) != 1:
            raise ValueError(f"YOLO model must expose one input, found {self.input_names}")
        if len(self.output_names) != 1:
            raise ValueError(
                f"YOLO26 end-to-end model must expose one output, found {self.output_names}"
            )

        self.input_size = _resolve_yolo_input_size(
            config.input_size,
            self.metadata,
            tuple(self.session.get_inputs()[0].shape),
        )
        metadata_names = tuple(
            str(value) for value in _optional_json_list(self.metadata, "class_names")
        )
        self.class_names = config.class_names or metadata_names
        if not self.class_names:
            raise ValueError("YOLO class_names must be provided by config or ONNX metadata")

    def predict(self, image: Any) -> list[Detection]:
        return self.predict_batch([image])[0]

    def predict_batch(
        self,
        images: Sequence[Any],
        *,
        profile_args: Mapping[str, Any] | None = None,
    ) -> tuple[list[Detection], ...]:
        """Run real cross-image YOLO inference in one ORT invocation."""

        import numpy as np

        if not images:
            raise ValueError("YOLO predict_batch() requires at least one image")
        use_cuda = self._use_cuda_preprocess()
        with profile_span(self._profiler, "model", "model.raid_skill.yolo.preprocess", {
            "items": len(images), "input_height": self.input_size[0], "input_width": self.input_size[1],
            "device": "cuda" if use_cuda else "cpu",
        }):
            if use_cuda:
                tensor, transforms = self.preprocess_cuda(images)
            else:
                prepared = [self.preprocess(image) for image in images]
                tensor = np.concatenate([item[0] for item in prepared], axis=0)
                transforms = [item[1] for item in prepared]
        run = self.run_torch_input if use_cuda else self.run_input
        raw = np.asarray(
            run(tensor, self.output_names, profile_args=profile_args)[self.output_names[0]]
        )
        if raw.ndim != 3 or raw.shape[0] != len(images) or raw.shape[2] != 6:
            raise ValueError(
                "YOLO26 batched output must have shape "
                f"(batch, detections, 6), got {raw.shape}"
            )
        with profile_span(self._profiler, "model", "model.raid_skill.yolo.postprocess", {"items": len(images)}):
            return tuple(
                self.postprocess(rows, transform)
                for rows, transform in zip(raw, transforms, strict=True)
            )

    def preprocess(self, image: Any) -> tuple[np.ndarray, _LetterboxTransform]:
        import cv2
        import numpy as np

        image = _validate_bgr_image(image)
        original_height, original_width = image.shape[:2]
        target_height, target_width = self.input_size
        scale, resized_width, resized_height, left, top = self._letterbox_layout(
            original_height, original_width
        )
        resized = cv2.resize(
            image,
            (resized_width, resized_height),
            interpolation=cv2.INTER_LINEAR,
        )
        right = target_width - resized_width - left
        bottom = target_height - resized_height - top
        padded = cv2.copyMakeBorder(
            resized,
            top,
            bottom,
            left,
            right,
            cv2.BORDER_CONSTANT,
            value=(self.config.letterbox_value,) * 3,
        )
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        tensor = np.ascontiguousarray(
            rgb.transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        )
        return tensor, _LetterboxTransform(
            original_height=original_height,
            original_width=original_width,
            scale=scale,
            pad_x=left,
            pad_y=top,
        )

    def preprocess_cuda(
        self,
        images: Sequence[Any],
    ) -> tuple[Any, list[_LetterboxTransform]]:
        """Letterbox a batch on the GPU, mirroring :meth:`preprocess` step for step.

        Each uint8 BGR image is uploaded once; bilinear resize (no antialias,
        half-pixel centres like ``cv2.INTER_LINEAR``), uint8 rounding, constant
        padding, BGR->RGB, ``/255`` and NCHW layout all happen on the device.
        """

        import numpy as np
        import torch
        import torch.nn.functional as functional

        target_height, target_width = self.input_size
        device = torch.device("cuda", self.config.runtime.cuda_device_id)
        pad_value = float(np.float32(self.config.letterbox_value))
        transforms: list[_LetterboxTransform] = []
        with torch.cuda.device(device):
            batch = torch.full(
                (len(images), 3, target_height, target_width),
                pad_value,
                dtype=torch.float32,
                device=device,
            )
            for index, image in enumerate(images):
                image = _validate_bgr_image(image)
                original_height, original_width = image.shape[:2]
                scale, resized_width, resized_height, left, top = self._letterbox_layout(
                    original_height, original_width
                )
                source = torch.from_numpy(np.ascontiguousarray(image)).to(device)
                # HWC BGR -> 1CHW RGB float, still on the 0..255 scale.
                source = source.permute(2, 0, 1)[None].flip(1).float()
                if (resized_height, resized_width) != (original_height, original_width):
                    source = functional.interpolate(
                        source,
                        size=(resized_height, resized_width),
                        mode="bilinear",
                        align_corners=False,
                    ).round_().clamp_(0.0, 255.0)
                batch[
                    index : index + 1,
                    :,
                    top : top + resized_height,
                    left : left + resized_width,
                ] = source
                transforms.append(
                    _LetterboxTransform(
                        original_height=original_height,
                        original_width=original_width,
                        scale=scale,
                        pad_x=left,
                        pad_y=top,
                    )
                )
            # Pad cells hold the raw pad value; scale the whole batch once.
            batch.div_(255.0)
            # Make the profiled span cover the device work, not just the enqueue.
            torch.cuda.current_stream(device).synchronize()
        return batch, transforms

    def _letterbox_layout(
        self,
        original_height: int,
        original_width: int,
    ) -> tuple[float, int, int, int, int]:
        """Return ``(scale, resized_width, resized_height, left, top)`` for the letterbox."""

        target_height, target_width = self.input_size
        scale = min(target_width / original_width, target_height / original_height)
        resized_width = max(1, min(target_width, int(round(original_width * scale))))
        resized_height = max(1, min(target_height, int(round(original_height * scale))))
        return (
            scale,
            resized_width,
            resized_height,
            (target_width - resized_width) // 2,
            (target_height - resized_height) // 2,
        )

    def _use_cuda_preprocess(self) -> bool:
        if not self.config.gpu_preprocess:
            return False
        if not any(
            provider in ("CUDAExecutionProvider", "TensorrtExecutionProvider")
            for provider in self.active_providers
        ):
            return False
        try:
            import torch
        except ImportError:
            return False
        return bool(torch.cuda.is_available())

    def postprocess(
        self,
        raw_output: Any,
        transform: _LetterboxTransform,
    ) -> list[Detection]:
        import numpy as np

        rows = np.asarray(raw_output)
        if rows.ndim == 3:
            if rows.shape[0] != 1:
                raise ValueError(
                    f"YOLO predict() expected batch size 1, got output shape {rows.shape}"
                )
            rows = rows[0]
        if rows.ndim != 2 or rows.shape[1] != 6:
            raise ValueError(
                "YOLO26 end-to-end output must have shape (1, detections, 6) "
                f"or (detections, 6), got {rows.shape}"
            )

        detections: list[Detection] = []
        for row in rows:
            if not np.isfinite(row).all():
                raise ValueError("YOLO output contains non-finite values")
            confidence = float(row[4])
            if confidence < self.config.confidence_threshold:
                continue
            class_id = int(row[5])
            if class_id < 0 or class_id >= len(self.class_names):
                raise ValueError(
                    f"YOLO returned class_id={class_id}, but {len(self.class_names)} classes are configured"
                )
            x1 = _clip(
                (float(row[0]) - transform.pad_x) / transform.scale,
                0.0,
                float(transform.original_width),
            )
            y1 = _clip(
                (float(row[1]) - transform.pad_y) / transform.scale,
                0.0,
                float(transform.original_height),
            )
            x2 = _clip(
                (float(row[2]) - transform.pad_x) / transform.scale,
                0.0,
                float(transform.original_width),
            )
            y2 = _clip(
                (float(row[3]) - transform.pad_y) / transform.scale,
                0.0,
                float(transform.original_height),
            )
            if x2 <= x1 or y2 <= y1:
                continue
            detections.append(
                Detection(
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                    confidence=confidence,
                    class_id=class_id,
                    class_name=self.class_names[class_id],
                )
            )
        return detections


@dataclass(frozen=True)
class ArcFaceModelConfig:
    model_path: Path
    runtime: OrtRuntimeConfig = field(default_factory=OrtRuntimeConfig)
    profile: TensorRTShapeProfile | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "model_path", Path(self.model_path))


@dataclass(frozen=True)
class SkillArcFaceBatchOutput:
    embeddings: Any
    state_probabilities: Any
    native_states: tuple[str, ...]
    copy_probabilities: Any
    copy_flags: Any

    @property
    def empty_probabilities(self) -> Any:
        return self.state_probabilities[:, EMPTY_SKILL_STATE_INDEX]


class _ArcFaceEmbeddingLayer(OrtModelLayer):
    MODEL_KIND = ""
    REQUIRED_OUTPUTS: tuple[str, ...] = ()

    def __init__(
        self,
        config: ArcFaceModelConfig,
        *,
        binding: OrtSessionBinding | None = None,
        profiler: PipelineProfiler | None = None,
    ) -> None:
        self.config = config
        super().__init__(
            binding
            or create_ort_session(config.model_path, config.runtime, config.profile),
            profiler=profiler,
            profile_model_name=f"{self.MODEL_KIND}.arcface",
        )
        if len(self.input_names) != 1:
            raise ValueError(
                f"ArcFace model must expose one image input, found {self.input_names}"
            )
        if self.output_names != self.REQUIRED_OUTPUTS:
            raise ValueError(
                f"{self.MODEL_KIND} ArcFace outputs must be {self.REQUIRED_OUTPUTS}, "
                f"found {self.output_names}. Re-export the current model and regenerate caches and analysis artifacts."
            )

        self.metadata = _model_metadata(self.session)
        _require_metadata_value(self.metadata, "model_kind", self.MODEL_KIND)
        _require_metadata_value(self.metadata, "input_layout", "NCHW")
        _require_metadata_value(self.metadata, "input_color", "RGB")
        self.image_size = _required_int_metadata(self.metadata, "image_size")
        self.input_mean = _required_float_triplet(self.metadata, "input_mean")
        self.input_std = _required_float_triplet(self.metadata, "input_std")
        if any(value <= 0.0 for value in self.input_std):
            raise ValueError("ArcFace input_std values must be positive")
        _validate_arcface_input_shape(
            tuple(self.session.get_inputs()[0].shape),
            self.image_size,
        )

    def embed(self, image: Any) -> np.ndarray:
        return self.embed_batch([image])[0]

    def embed_batch(self, images: Sequence[Any]) -> np.ndarray:
        with profile_span(self._profiler, "model", f"model.{self.MODEL_KIND}.arcface.preprocess", {"items": len(images), "image_size": self.image_size}):
            tensor = self.preprocess(images)
        raw_embedding = self.run_input(tensor, ("embedding",))["embedding"]
        with profile_span(self._profiler, "model", f"model.{self.MODEL_KIND}.arcface.output_normalize", {"items": len(images)}):
            return self._normalize_embedding_batch(raw_embedding, len(images))

    def _normalize_embedding_batch(self, raw_embedding: Any, batch_size: int) -> np.ndarray:
        import numpy as np

        embeddings = np.asarray(raw_embedding, dtype=np.float32)
        if embeddings.ndim != 2 or embeddings.shape[0] != batch_size:
            raise ValueError(
                "ArcFace embedding output must have shape (batch, dimension), "
                f"got {embeddings.shape}"
            )
        if not np.isfinite(embeddings).all():
            raise ValueError("ArcFace embedding output contains non-finite values")
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        if np.any(norms <= 0.0):
            raise ValueError("ArcFace embedding output contains a zero-length vector")
        return np.ascontiguousarray(embeddings / norms, dtype=np.float32)

    def preprocess(self, images: Sequence[Any]) -> np.ndarray:
        import cv2
        import numpy as np

        if not images:
            raise ValueError("ArcFace embed_batch() requires at least one image")
        mean = np.asarray(self.input_mean, dtype=np.float32).reshape(1, 1, 3)
        std = np.asarray(self.input_std, dtype=np.float32).reshape(1, 1, 3)
        tensors: list[np.ndarray] = []
        for image in images:
            image = _validate_bgr_image(image)
            interpolation = (
                cv2.INTER_AREA
                if image.shape[0] > self.image_size or image.shape[1] > self.image_size
                else cv2.INTER_LINEAR
            )
            resized = cv2.resize(
                image,
                (self.image_size, self.image_size),
                interpolation=interpolation,
            )
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
            normalized = (rgb.astype(np.float32) / 255.0 - mean) / std
            tensors.append(normalized.transpose(2, 0, 1))
        return np.ascontiguousarray(np.stack(tensors), dtype=np.float32)


class CharacterArcFaceLayer(_ArcFaceEmbeddingLayer):
    """Character-card ArcFace layer exposing normalized embeddings only."""

    MODEL_KIND = "character"
    REQUIRED_OUTPUTS = (
        "embedding",
        "identity_logits",
        "empty_logits",
        "star_state_logits",
        "assist_logits",
    )


class SkillArcFaceLayer(_ArcFaceEmbeddingLayer):
    """Skill-card ArcFace layer exposing embeddings and empty probabilities."""

    MODEL_KIND = "skill"
    REQUIRED_OUTPUTS = ("embedding", "identity_logits", "state_logits", "copy_logits")

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        from kronos_shared.skill_state import NATIVE_SKILL_STATES, SKILL_STATE_CONTRACT_VERSION
        try:
            state_names = json.loads(self.metadata.get("native_skill_states", "null"))
        except (ValueError, TypeError) as exc:
            raise ValueError("Invalid skill state metadata. Re-export the native-state model and regenerate caches.") from exc
        if self.metadata.get("skill_state_contract_version") != str(SKILL_STATE_CONTRACT_VERSION) or state_names != list(NATIVE_SKILL_STATES):
            raise ValueError("Obsolete or invalid skill state ONNX metadata. Retrain and re-export the native-state model, then regenerate canonical caches and analysis artifacts.")
        outputs = {item.name: item for item in self.session.get_outputs()}
        state_shape = outputs["state_logits"].shape
        copy_shape = outputs["copy_logits"].shape
        if len(state_shape) != 2 or state_shape[1] != NATIVE_SKILL_STATE_COUNT or len(copy_shape) != 1:
            raise ValueError("Skill ONNX requires state_logits (batch,5) and copy_logits (batch,). Re-export the native-state model.")

    def predict_batch(
        self,
        images: Sequence[Any],
        *,
        profile_args: Mapping[str, Any] | None = None,
        copy_probability_threshold: float = 0.5,
    ) -> SkillArcFaceBatchOutput:
        import numpy as np

        if not 0 <= copy_probability_threshold <= 1:
            raise ValueError("Skill copy threshold must be between zero and one")
        with profile_span(self._profiler, "model", "model.skill.arcface.preprocess", {"items": len(images), "image_size": self.image_size}):
            tensor = self.preprocess(images)
        outputs = self.run_input(
            tensor, ("embedding", "state_logits", "copy_logits"), profile_args=profile_args
        )
        with profile_span(self._profiler, "model", "model.skill.arcface.output_normalize", {"items": len(images)}):
            embeddings = self._normalize_embedding_batch(outputs["embedding"], len(images))
            from kronos_shared.skill_state import NATIVE_SKILL_STATES
            state_logits = np.asarray(outputs["state_logits"], dtype=np.float32)
            copy_logits = np.asarray(outputs["copy_logits"], dtype=np.float32)
            if state_logits.shape != (len(images), NATIVE_SKILL_STATE_COUNT) or copy_logits.shape != (len(images),):
                raise ValueError("Skill state/copy output shapes must be (batch,5) and (batch,)")
            if not np.isfinite(state_logits).all() or not np.isfinite(copy_logits).all():
                raise ValueError("Skill state/copy logits contain non-finite values")
            exps = np.exp(state_logits - state_logits.max(axis=1, keepdims=True))
            probabilities = exps / exps.sum(axis=1, keepdims=True)
            copy_probabilities = np.ascontiguousarray(1.0 / (1.0 + np.exp(-np.clip(copy_logits, -80.0, 80.0))), dtype=np.float32)
            copy_flags = (copy_probabilities >= copy_probability_threshold) & (probabilities.argmax(axis=1) != EMPTY_SKILL_STATE_INDEX)
            return SkillArcFaceBatchOutput(
                embeddings=embeddings,
                state_probabilities=np.ascontiguousarray(probabilities, dtype=np.float32),
                native_states=tuple(NATIVE_SKILL_STATES[int(i)] for i in probabilities.argmax(axis=1)),
                copy_probabilities=copy_probabilities,
                copy_flags=copy_flags,
            )



def _model_run_args(
    feeds: Mapping[str, Any],
    providers: Sequence[str],
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return compact, scalar-only metadata for an ORT boundary."""

    first_value = next(iter(feeds.values()), None)
    shape = tuple(getattr(first_value, "shape", ()))
    args = {
        "batch_size": int(shape[0]) if shape else 0,
        "input_shape": [int(value) for value in shape[:4]],
        "provider": str(providers[0]) if providers else "unknown",
    }
    if extra:
        args.update(extra)
    return args


def _validate_bgr_image(image: Any) -> Any:
    import numpy as np

    if not isinstance(image, np.ndarray):
        raise TypeError("Model input must be an OpenCV BGR numpy array")
    if image.dtype != np.uint8:
        raise ValueError(f"Model input dtype must be uint8, got {image.dtype}")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(
            f"Model input must have shape (height, width, 3), got {image.shape}"
        )
    if image.shape[0] <= 0 or image.shape[1] <= 0:
        raise ValueError("Model input dimensions must be positive")
    return image


def _model_metadata(session: Any) -> dict[str, str]:
    model_meta = session.get_modelmeta()
    return dict(getattr(model_meta, "custom_metadata_map", {}) or {})


def _require_metadata_value(
    metadata: Mapping[str, str],
    key: str,
    expected: str,
) -> None:
    actual = metadata.get(key)
    if actual != expected:
        raise ValueError(
            f"ONNX metadata {key!r} must be {expected!r}, got {actual!r}"
        )


def _required_int_metadata(metadata: Mapping[str, str], key: str) -> int:
    if key not in metadata:
        raise ValueError(f"ONNX metadata is missing {key!r}")
    value = int(metadata[key])
    if value <= 0:
        raise ValueError(f"ONNX metadata {key!r} must be positive, got {value}")
    return value


def _optional_json_list(metadata: Mapping[str, str], key: str) -> list[Any]:
    if key not in metadata:
        return []
    value = json.loads(metadata[key])
    if not isinstance(value, list):
        raise ValueError(f"ONNX metadata {key!r} must contain a JSON list")
    return value


def _required_float_triplet(
    metadata: Mapping[str, str],
    key: str,
) -> tuple[float, float, float]:
    values = _optional_json_list(metadata, key)
    if len(values) != 3:
        raise ValueError(f"ONNX metadata {key!r} must contain three values")
    return float(values[0]), float(values[1]), float(values[2])


def yolo_batch_profile(
    model_path: str | Path,
    max_batch_size: int,
    input_size: tuple[int, int] | None = None,
) -> TensorRTShapeProfile:
    """TensorRT profile for YOLO batches of 1..max at the model's input size."""

    signature = inspect_onnx_input(model_path)
    height, width = _resolve_yolo_input_size(input_size, signature.metadata, signature.shape)
    channels = signature.shape[1] if len(signature.shape) == 4 else None
    if not isinstance(channels, int) or channels <= 0:
        raise ValueError(f"YOLO input must have a static channel count, got {signature.shape}")
    return batch_range_profile(signature.name, (channels, height, width), max_batch_size)


def static_image_batch_profile(model_path: str | Path, max_batch_size: int) -> TensorRTShapeProfile:
    """TensorRT profile for batches of 1..max of a model with static item dims."""

    signature = inspect_onnx_input(model_path)
    item_shape = signature.shape[1:]
    if not item_shape or not all(isinstance(value, int) and value > 0 for value in item_shape):
        raise ValueError(
            f"{model_path} input {signature.name!r} must be static apart from the batch axis, "
            f"got {signature.shape}"
        )
    return batch_range_profile(signature.name, item_shape, max_batch_size)


def _resolve_yolo_input_size(
    configured: tuple[int, int] | None,
    metadata: Mapping[str, str],
    input_shape: tuple[Any, ...],
) -> tuple[int, int]:
    if configured is not None:
        return configured
    for metadata_key in ("input_size", "imgsz"):
        metadata_size = _parse_image_size_metadata(metadata, metadata_key)
        if metadata_size is not None:
            return metadata_size
    if len(input_shape) == 4:
        height, width = input_shape[2], input_shape[3]
        if isinstance(height, int) and height > 0 and isinstance(width, int) and width > 0:
            return height, width
    raise ValueError(
        "YOLO input size is dynamic or missing; provide YOLOModelConfig.input_size"
    )


def _parse_image_size_metadata(
    metadata: Mapping[str, str],
    key: str,
) -> tuple[int, int] | None:
    raw_value = metadata.get(key)
    if raw_value is None:
        return None
    try:
        value = json.loads(raw_value)
    except json.JSONDecodeError as exc:
        raise ValueError(f"YOLO {key} metadata must contain JSON") from exc
    if isinstance(value, int):
        resolved = value, value
    elif isinstance(value, list) and len(value) == 1:
        resolved = int(value[0]), int(value[0])
    elif isinstance(value, list) and len(value) == 2:
        resolved = int(value[0]), int(value[1])
    else:
        raise ValueError(
            f"YOLO {key} metadata must contain a size or [height, width]"
        )
    if any(dimension <= 0 for dimension in resolved):
        raise ValueError(f"YOLO {key} metadata must be positive: {resolved}")
    return resolved


def _validate_arcface_input_shape(
    input_shape: tuple[Any, ...],
    image_size: int,
) -> None:
    if len(input_shape) != 4:
        raise ValueError(f"ArcFace input must have rank 4, got {input_shape}")
    channel, height, width = input_shape[1:]
    if isinstance(channel, int) and channel != 3:
        raise ValueError(f"ArcFace input must have three channels, got {input_shape}")
    for name, value in (("height", height), ("width", width)):
        if isinstance(value, int) and value != image_size:
            raise ValueError(
                f"ArcFace input {name}={value} does not match metadata image_size={image_size}"
            )


def _clip(value: float, minimum: float, maximum: float) -> float:
    return max(minimum, min(maximum, value))


__all__ = [
    "ArcFaceModelConfig",
    "CharacterArcFaceLayer",
    "Detection",
    "OCRModelLayer",
    "OrtModelLayer",
    "SkillArcFaceLayer",
    "SkillArcFaceBatchOutput",
    "YOLOModelConfig",
    "YOLOModelLayer",
    "static_image_batch_profile",
    "yolo_batch_profile",
]
