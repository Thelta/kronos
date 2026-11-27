"""Direct 45-class battle-cost ONNX inference and color-aware decoding."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import gc
import math
from pathlib import Path
import threading
from typing import Any, Literal, Sequence

from .ort_runtime import OrtRuntimeConfig, OrtSessionBinding, TensorRTShapeProfile, create_ort_session
from .pipeline_profiler import PipelineProfiler, profile_span


CostColorState = Literal["negative", "nonnegative", "unknown"]


@dataclass(frozen=True)
class BattleCostAcceptancePolicy:
    min_value: int = -5
    max_value: int = 11
    # Provisional real-video gates.  They are deliberately surfaced by the
    # analyzer CLI because softmax confidence is not an OOD detector.
    known_color_magnitude_threshold: float | None = 0.70
    unknown_color_value_threshold: float | None = 0.70

    def __post_init__(self) -> None:
        if self.min_value > self.max_value:
            raise ValueError("battle-cost minimum must not exceed maximum")
        for value in (self.known_color_magnitude_threshold, self.unknown_color_value_threshold):
            if value is not None and not 0.0 <= value <= 1.0:
                raise ValueError("battle-cost acceptance thresholds must be between 0 and 1")


@dataclass(frozen=True)
class CostDecision:
    raw_class_id: int
    raw_value: int
    raw_confidence: float
    magnitude: int
    magnitude_confidence: float
    magnitude_margin: float
    magnitude_entropy: float
    color_state: CostColorState
    final_value: int | None
    accepted: bool
    issue: str | None
    color_changed_sign: bool

    def diagnostics(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CostBadgeROIConfig:
    """Badge-only crop geometry relative to the OCR COST label; tune from real probes."""

    # Calibrated from the complete user-designated -22 training scene.  The
    # crop includes the negative glyph left of the OCR value while excluding
    # adjacent card UI; it remains anchored solely to the COST label bbox.
    left_widths: float = -0.44
    top_heights: float = -0.15
    width_widths: float = 1.78
    aspect_ratio: float = 1.2

    def __post_init__(self) -> None:
        if self.width_widths <= 0 or self.aspect_ratio <= 0:
            raise ValueError("battle-cost ROI width and aspect ratio must be positive")


def resolve_cost_badge_roi(image: Any, label_box: Any, config: CostBadgeROIConfig) -> tuple[int, int, int, int] | None:
    height, width = image.shape[:2]
    label_width = max(1.0, float(label_box.right) - float(label_box.left))
    label_height = max(1.0, float(label_box.bottom) - float(label_box.top))
    left = int(round(float(label_box.left) + config.left_widths * label_width))
    # The OCR line is the COST word at the top of the badge.  Anchor to its
    # top, rather than its bottom, so the classifier sees the complete COST
    # composition that was used for training.
    top = int(round(float(label_box.top) + config.top_heights * label_height))
    roi_width = max(1, int(round(config.width_widths * label_width)))
    roi_height = max(1, int(round(roi_width / config.aspect_ratio)))
    right, bottom = left + roi_width, top + roi_height
    # Do not silently change the badge geometry at frame boundaries: padding
    # was not part of the training contract, and a clipped ROI breaks its
    # 1.2 aspect ratio.  Reject it for the caller to diagnose instead.
    if left < 0 or top < 0 or right > width or bottom > height:
        return None
    return (left, top, right, bottom)


def decode_battle_cost_probabilities(
    probabilities: Any,
    *,
    color_state: CostColorState,
    policy: BattleCostAcceptancePolicy,
) -> CostDecision:
    import numpy as np

    scores = np.asarray(probabilities, dtype=np.float64).reshape(-1)
    if scores.shape != (45,) or not np.isfinite(scores).all() or (scores < 0).any():
        raise ValueError("battle-cost probabilities must be a finite nonnegative vector of length 45")
    total = float(scores.sum())
    if not math.isclose(total, 1.0, rel_tol=1e-4, abs_tol=1e-5):
        raise ValueError(f"battle-cost probabilities must sum to one, got {total}")
    raw_class = int(scores.argmax())
    raw_value = raw_class - 22
    raw_confidence = float(scores[raw_class])
    magnitudes = np.empty(23, dtype=np.float64)
    magnitudes[0] = scores[22]
    for magnitude in range(1, 23):
        magnitudes[magnitude] = scores[22 + magnitude] + scores[22 - magnitude]
    magnitude = int(magnitudes.argmax())
    ordered = np.sort(magnitudes)
    magnitude_confidence = float(magnitudes[magnitude])
    entropy = float(-(magnitudes[magnitudes > 0] * np.log(magnitudes[magnitudes > 0])).sum())
    final_value: int | None
    confidence: float
    if color_state == "negative":
        final_value = None if magnitude == 0 else -magnitude
        confidence = magnitude_confidence
        issue = "orange_zero_invalid" if magnitude == 0 else None
    elif color_state == "nonnegative":
        final_value, confidence, issue = magnitude, magnitude_confidence, None
    else:
        final_value, confidence, issue = raw_value, raw_confidence, None
    threshold = policy.known_color_magnitude_threshold if color_state != "unknown" else policy.unknown_color_value_threshold
    if issue is None and threshold is None:
        issue = "acceptance_threshold_unconfigured"
    elif issue is None and confidence < threshold:
        issue = "low_calibrated_confidence"
    elif issue is None and final_value is not None and not policy.min_value <= final_value <= policy.max_value:
        issue = "outside_game_mode_range"
    accepted = issue is None and final_value is not None
    return CostDecision(
        raw_class_id=raw_class, raw_value=raw_value, raw_confidence=raw_confidence,
        magnitude=magnitude, magnitude_confidence=magnitude_confidence,
        magnitude_margin=float(ordered[-1] - ordered[-2]), magnitude_entropy=entropy,
        color_state=color_state, final_value=final_value if accepted else None,
        accepted=accepted, issue=issue,
        color_changed_sign=accepted and final_value is not None and raw_value != 0 and (raw_value < 0) != (final_value < 0),
    )


@dataclass(frozen=True)
class BattleCostModelConfig:
    model_path: Path
    runtime: OrtRuntimeConfig = field(default_factory=OrtRuntimeConfig)
    profile: TensorRTShapeProfile | None = None
    policy: BattleCostAcceptancePolicy = field(default_factory=BattleCostAcceptancePolicy)


class BattleCostModelLayer:
    """Lazy-use ORT layer for one badge-only BGR ROI."""

    def __init__(
        self,
        config: BattleCostModelConfig,
        *,
        binding: OrtSessionBinding | None = None,
        profiler: PipelineProfiler | None = None,
    ) -> None:
        self.config = config
        self._profiler = profiler
        self._runtime_owner_thread_id: int | None = None
        self.binding = binding or create_ort_session(config.model_path, config.runtime, config.profile)
        self.session = self.binding.session
        self.input_names = tuple(item.name for item in self.session.get_inputs())
        self.output_names = tuple(item.name for item in self.session.get_outputs())
        self.metadata = dict(getattr(self.session.get_modelmeta(), "custom_metadata_map", {}) or {})
        if self.metadata.get("model_kind") != "battle_cost_direct":
            raise ValueError("ONNX model_kind must be battle_cost_direct")
        if self.metadata.get("input_layout") != "NCHW" or self.metadata.get("input_color") != "RGB":
            raise ValueError("battle-cost ONNX preprocessing metadata is incompatible")
        if len(self.input_names) != 1 or self.output_names != ("logits",):
            raise ValueError("battle-cost ONNX model must expose one images input and logits output")
        import json
        size = json.loads(self.metadata["input_size"])
        if size != [192, 160] or self.metadata.get("class_count") != "45":
            raise ValueError("battle-cost ONNX artifact must be 192x160 with 45 classes")
        self.temperature = float(self.metadata["temperature"])
        if not math.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError("battle-cost artifact temperature must be positive and finite")

    def preprocess(self, image: Any) -> Any:
        import cv2
        import numpy as np
        if not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("battle-cost input must be an OpenCV uint8 BGR image with three channels")
        if image.shape[:2] != (160, 192):
            interpolation = cv2.INTER_AREA if image.shape[0] > 160 or image.shape[1] > 192 else cv2.INTER_LINEAR
            image = cv2.resize(image, (192, 160), interpolation=interpolation)
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        return np.ascontiguousarray(((rgb - 0.5) / 0.5).transpose(2, 0, 1)[None], dtype=np.float32)

    def predict(self, image: Any, color_state: CostColorState) -> CostDecision:
        return self.predict_batch([image], [color_state])[0]

    def predict_batch(
        self,
        images: Sequence[Any],
        color_states: Sequence[CostColorState],
    ) -> tuple[CostDecision, ...]:
        import numpy as np

        self._assert_runtime_owner()
        if not images:
            raise ValueError("battle-cost predict_batch() requires at least one image")
        if len(images) != len(color_states):
            raise ValueError("battle-cost images and color states must have equal lengths")
        with profile_span(self._profiler, "model", "model.battle_cost.preprocess", {
            "items": len(images), "input_height": 160, "input_width": 192,
        }):
            tensor = np.concatenate([self.preprocess(image) for image in images], axis=0)
        with profile_span(self._profiler, "model", "model.battle_cost.session_run", {
            "batch_size": len(images), "input_shape": [int(value) for value in tensor.shape[:4]],
            "provider": self.binding.active_providers[0] if self.binding.active_providers else "unknown",
        }):
            raw_logits = self.session.run(["logits"], {self.input_names[0]: tensor})[0]
        with profile_span(self._profiler, "model", "model.battle_cost.postprocess", {"items": len(images)}):
            logits = np.asarray(raw_logits, dtype=np.float64)
            expected_shape = (len(images), 45)
            if logits.shape != expected_shape or not np.isfinite(logits).all():
                raise ValueError(
                    f"battle-cost ONNX logits must have shape {expected_shape}, got {logits.shape}"
                )
            scaled = logits / self.temperature
            scaled -= scaled.max(axis=1, keepdims=True)
            probabilities = np.exp(scaled)
            probabilities /= probabilities.sum(axis=1, keepdims=True)
            return tuple(
                decode_battle_cost_probabilities(
                    row,
                    color_state=color_state,
                    policy=self.config.policy,
                )
                for row, color_state in zip(probabilities, color_states, strict=True)
            )

    def artifact_metadata(self) -> dict[str, Any]:
        return {
            "model_path": str(self.binding.model_path),
            "model_sha256": self.binding.model_sha256,
            "active_providers": list(self.binding.active_providers),
            "onnx_metadata": self.metadata,
            "acceptance_policy": asdict(self.config.policy),
        }

    def release_runtime_session(self) -> None:
        """Release the ORT session from its claimed, quiescent owner thread."""

        self._assert_runtime_owner()
        session = self.session
        binding = self.binding
        self.session = None
        self.binding = None
        del session, binding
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
                "battle-cost model runtime is owned by a different thread: "
                f"owner={owner_thread_id} current={thread_id}"
            )

    def _assert_runtime_owner(self) -> None:
        owner_thread_id = self._runtime_owner_thread_id
        if owner_thread_id is not None and owner_thread_id != threading.get_ident():
            raise RuntimeError(
                "battle-cost model runtime is owned by a different thread: "
                f"owner={owner_thread_id} current={threading.get_ident()}"
            )
