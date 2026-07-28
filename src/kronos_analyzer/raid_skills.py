from __future__ import annotations

from dataclasses import asdict, dataclass
import logging
from pathlib import Path
import time
from typing import Any

from .config import RAID_SKILL_CONFIG, RaidSkillConfig
from .inference_layers import (
    ArcFaceModelConfig,
    Detection,
    SkillArcFaceLayer,
    YOLOModelConfig,
    YOLOModelLayer,
)
from .ort_runtime import OrtRuntimeConfig
from .raid import RaidSkillResult
from .skill_recognition import SkillRecognitionConfig, SkillRecognizer


logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class RaidSkillArtifactMetadata:
    yolo_model_sha256: str
    skill_model_sha256: str
    canonical_source_sha256: str
    canonical_cache_schema_version: int
    embedding_dim: int
    image_size: int
    input_layout: str
    input_color: str
    input_mean: tuple[float, float, float]
    input_std: tuple[float, float, float]
    yolo_active_providers: tuple[str, ...]
    skill_active_providers: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class RaidSkillFrameDetection:
    result: RaidSkillResult
    roi_xyxy: tuple[int, int, int, int]
    embedding: Any
    top_matches: tuple[dict[str, Any], ...]


class RaidSkillAnalyzer:
    """Detect and embed every skill card inside an anchor-derived raid ROI."""

    def __init__(
        self,
        detector: YOLOModelLayer,
        skill_layer: SkillArcFaceLayer,
        recognizer: SkillRecognizer,
        config: RaidSkillConfig = RAID_SKILL_CONFIG,
    ) -> None:
        if recognizer.layer is not skill_layer:
            raise ValueError("Raid skill recognizer must use the supplied skill layer")
        self.detector = detector
        self.skill_layer = skill_layer
        self.recognizer = recognizer
        self.config = config

    def artifact_metadata(self) -> RaidSkillArtifactMetadata:
        cache = self.recognizer.index.metadata
        return RaidSkillArtifactMetadata(
            yolo_model_sha256=self.detector.binding.model_sha256,
            skill_model_sha256=self.skill_layer.binding.model_sha256,
            canonical_source_sha256=cache.canonical_source_sha256,
            canonical_cache_schema_version=cache.schema_version,
            embedding_dim=cache.embedding_dim,
            image_size=self.skill_layer.image_size,
            input_layout=self.skill_layer.metadata["input_layout"],
            input_color=self.skill_layer.metadata["input_color"],
            input_mean=tuple(self.skill_layer.input_mean),
            input_std=tuple(self.skill_layer.input_std),
            yolo_active_providers=tuple(self.detector.active_providers),
            skill_active_providers=tuple(self.skill_layer.active_providers),
        )

    def analyze_frame(
        self,
        image: Any,
        roi_xyxy: tuple[int, int, int, int],
        *,
        frame_index: int | None = None,
        video_time_ms: int | None = None,
    ) -> tuple[RaidSkillFrameDetection, ...]:
        import numpy as np

        total_started = time.perf_counter()
        stage_started = time.perf_counter()
        left, top, right, bottom = roi_xyxy
        roi = np.ascontiguousarray(image[top:bottom, left:right])
        roi_crop_ms = _elapsed_ms(stage_started)
        if roi.size == 0:
            _log_skill_timing(
                frame_index, video_time_ms, 0, roi_crop_ms, 0.0, 0.0, 0.0, total_started
            )
            return ()
        stage_started = time.perf_counter()
        detector_roi, canvas_offset_x, canvas_offset_y = _place_roi_on_canvas(
            roi,
            scale=self.config.yolo_roi_canvas_scale,
            fill_value=self.config.yolo_roi_canvas_fill_value,
        )
        roi_crop_ms += _elapsed_ms(stage_started)
        stage_started = time.perf_counter()
        detections = _apply_nms(
            [
                mapped
                for detection in self.detector.predict(detector_roi)
                if detection.class_name == self.config.detector_class_name
                for mapped in (
                    _map_detection_from_canvas(
                        detection,
                        offset_x=canvas_offset_x,
                        offset_y=canvas_offset_y,
                        roi_width=roi.shape[1],
                        roi_height=roi.shape[0],
                    ),
                )
                if mapped is not None
            ],
            iou_threshold=self.config.yolo_nms_iou_threshold,
        )
        detections.sort(
            key=lambda item: ((item.x1 + item.x2) / 2.0, (item.y1 + item.y2) / 2.0)
        )
        yolo_ms = _elapsed_ms(stage_started)

        stage_started = time.perf_counter()
        valid: list[tuple[Detection, Any]] = []
        for detection in detections:
            crop = _crop_detection_for_recognition(
                roi,
                detection,
                self.config.canonical_card_aspect_ratio,
            )
            if crop is not None:
                valid.append((detection, crop))
        card_crop_ms = _elapsed_ms(stage_started)
        if not valid:
            _log_skill_timing(
                frame_index,
                video_time_ms,
                0,
                roi_crop_ms + card_crop_ms,
                yolo_ms,
                0.0,
                0.0,
                total_started,
            )
            return ()

        stage_started = time.perf_counter()
        model_output = self.skill_layer.predict_batch([crop for _, crop in valid])
        embedding_ms = _elapsed_ms(stage_started)
        stage_started = time.perf_counter()
        empty_flags = [
            float(probability) >= self.config.empty_probability_threshold
            for probability in model_output.empty_probabilities
        ]
        nonempty_indices = [
            index for index, empty_flag in enumerate(empty_flags) if not empty_flag
        ]
        recognition_by_index: dict[int, Any] = {}
        if nonempty_indices:
            recognized = self.recognizer.recognize_embeddings(
                model_output.embeddings[nonempty_indices]
            )
            recognition_by_index = dict(zip(nonempty_indices, recognized, strict=True))
        recognition_ms = _elapsed_ms(stage_started)
        frame_results: list[RaidSkillFrameDetection] = []
        for detection_index, ((detection, _), embedding, empty_probability, empty_flag) in enumerate(
            zip(
                valid,
                model_output.embeddings,
                model_output.empty_probabilities,
                empty_flags,
                strict=True,
            )
        ):
            global_box = (
                detection.x1 + left,
                detection.y1 + top,
                detection.x2 + left,
                detection.y2 + top,
            )
            probability = float(empty_probability)
            recognition = recognition_by_index.get(detection_index)
            compact = RaidSkillResult(
                detection_index=detection_index,
                box_xyxy=global_box,
                yolo_confidence=detection.confidence,
                class_id=detection.class_id,
                class_name=detection.class_name,
                empty_probability=probability,
                empty_flag=empty_flag,
                skill_card_id=recognition.skill_card_id if recognition is not None else None,
                character_id=recognition.character_id if recognition is not None else None,
                similarity=recognition.similarity if recognition is not None else None,
                similarity_margin=(
                    recognition.similarity_margin if recognition is not None else None
                ),
                rejection_reason="empty" if empty_flag else "pending_x_slot",
            )
            frame_results.append(
                RaidSkillFrameDetection(
                    result=compact,
                    roi_xyxy=roi_xyxy,
                    embedding=np.ascontiguousarray(embedding, dtype=np.float32),
                    top_matches=(
                        tuple(asdict(match) for match in recognition.top_matches)
                        if recognition is not None
                        else ()
                    ),
                )
            )
        _log_skill_timing(
            frame_index,
            video_time_ms,
            len(frame_results),
            roi_crop_ms + card_crop_ms,
            yolo_ms,
            embedding_ms,
            recognition_ms,
            total_started,
        )
        return tuple(frame_results)


def create_raid_skill_analyzer(
    *,
    yolo_model_path: str | Path,
    skill_model_path: str | Path,
    canonical_cache_path: str | Path,
    config: RaidSkillConfig = RAID_SKILL_CONFIG,
    runtime: OrtRuntimeConfig | None = None,
) -> RaidSkillAnalyzer:
    runtime = runtime or OrtRuntimeConfig()
    detector = YOLOModelLayer(
        YOLOModelConfig(
            model_path=Path(yolo_model_path),
            runtime=runtime,
            confidence_threshold=config.yolo_confidence_threshold,
        )
    )
    skill_layer = SkillArcFaceLayer(
        ArcFaceModelConfig(model_path=Path(skill_model_path), runtime=runtime)
    )
    recognizer = SkillRecognizer.from_cache(
        skill_layer,
        canonical_cache_path,
        SkillRecognitionConfig(top_k=config.top_k),
    )
    return RaidSkillAnalyzer(detector, skill_layer, recognizer, config)


def _crop_detection_for_recognition(
    roi: Any,
    detection: Detection,
    target_aspect_ratio: float,
) -> Any | None:
    import math
    import numpy as np

    height, width = roi.shape[:2]
    left = max(0, min(width, int(math.floor(detection.x1))))
    top = max(0, min(height, int(math.floor(detection.y1))))
    right = max(0, min(width, int(math.ceil(detection.x2))))
    bottom = max(0, min(height, int(math.ceil(detection.y2))))
    if right <= left or bottom <= top:
        return None
    target_height = int(round((right - left) / target_aspect_ratio))
    if 0 < target_height < (bottom - top):
        bottom = top + target_height
    if bottom <= top:
        return None
    return np.ascontiguousarray(roi[top:bottom, left:right])


def _place_roi_on_canvas(
    roi: Any,
    *,
    scale: float,
    fill_value: int,
) -> tuple[Any, int, int]:
    import numpy as np

    roi_height, roi_width = roi.shape[:2]
    canvas_width = max(roi_width, int(round(roi_width * scale)))
    canvas_height = max(roi_height, int(round(roi_height * scale)))
    offset_x = (canvas_width - roi_width) // 2
    offset_y = (canvas_height - roi_height) // 2
    canvas = np.full(
        (canvas_height, canvas_width, 3),
        fill_value,
        dtype=roi.dtype,
    )
    canvas[offset_y : offset_y + roi_height, offset_x : offset_x + roi_width] = roi
    return canvas, offset_x, offset_y


def _map_detection_from_canvas(
    detection: Detection,
    *,
    offset_x: int,
    offset_y: int,
    roi_width: int,
    roi_height: int,
) -> Detection | None:
    x1 = max(0.0, min(float(roi_width), detection.x1 - offset_x))
    y1 = max(0.0, min(float(roi_height), detection.y1 - offset_y))
    x2 = max(0.0, min(float(roi_width), detection.x2 - offset_x))
    y2 = max(0.0, min(float(roi_height), detection.y2 - offset_y))
    if x2 <= x1 or y2 <= y1:
        return None
    return Detection(
        x1=x1,
        y1=y1,
        x2=x2,
        y2=y2,
        confidence=detection.confidence,
        class_id=detection.class_id,
        class_name=detection.class_name,
    )


def _apply_nms(
    detections: list[Detection],
    *,
    iou_threshold: float,
) -> list[Detection]:
    kept: list[Detection] = []
    for candidate in sorted(detections, key=lambda item: item.confidence, reverse=True):
        if any(
            existing.class_id == candidate.class_id
            and _box_iou(existing, candidate) >= iou_threshold
            for existing in kept
        ):
            continue
        kept.append(candidate)
    return kept


def _box_iou(left: Detection, right: Detection) -> float:
    intersection_width = max(0.0, min(left.x2, right.x2) - max(left.x1, right.x1))
    intersection_height = max(0.0, min(left.y2, right.y2) - max(left.y1, right.y1))
    intersection = intersection_width * intersection_height
    left_area = (left.x2 - left.x1) * (left.y2 - left.y1)
    right_area = (right.x2 - right.x1) * (right.y2 - right.y1)
    union = left_area + right_area - intersection
    return intersection / union if union > 0.0 else 0.0


def _log_skill_timing(
    frame_index: int | None,
    video_time_ms: int | None,
    detection_count: int,
    crop_ms: float,
    yolo_ms: float,
    embedding_ms: float,
    recognition_ms: float,
    total_started: float,
) -> None:
    logger.info(
        "Raid skill inference timing frame=%s time_ms=%s detections=%d "
        "crop_ms=%.3f yolo_ms=%.3f embedding_ms=%.3f recognition_ms=%.3f total_ms=%.3f",
        frame_index if frame_index is not None else "unknown",
        video_time_ms if video_time_ms is not None else "unknown",
        detection_count,
        crop_ms,
        yolo_ms,
        embedding_ms,
        recognition_ms,
        _elapsed_ms(total_started),
    )


def _elapsed_ms(started: float) -> float:
    return (time.perf_counter() - started) * 1000.0


__all__ = [
    "RaidSkillAnalyzer",
    "RaidSkillArtifactMetadata",
    "RaidSkillFrameDetection",
    "create_raid_skill_analyzer",
]
