from __future__ import annotations

from dataclasses import asdict, dataclass
import logging
from pathlib import Path
import time
from typing import Any, Sequence

from .config import RAID_SKILL_CONFIG, RaidSkillConfig
from .inference_layers import (
    ArcFaceModelConfig,
    Detection,
    SkillArcFaceLayer,
    YOLOModelConfig,
    YOLOModelLayer,
    static_image_batch_profile,
    yolo_batch_profile,
)
from .ort_runtime import OrtRuntimeConfig
from .pipeline_profiler import PipelineProfiler, profile_span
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


@dataclass(frozen=True, slots=True)
class PreparedRaidSkillFrame:
    roi: Any
    roi_xyxy: tuple[int, int, int, int]
    detector_image: Any | None
    canvas_offset_x: int
    canvas_offset_y: int
    frame_index: int | None
    video_time_ms: int | None


@dataclass(frozen=True, slots=True)
class DetectedRaidSkillFrame:
    prepared: PreparedRaidSkillFrame
    cards: tuple[tuple[Detection, Any], ...]


class RaidSkillAnalyzer:
    """Detect and embed every skill card inside an anchor-derived raid ROI."""

    def __init__(
        self,
        detector: YOLOModelLayer,
        skill_layer: SkillArcFaceLayer,
        recognizer: SkillRecognizer,
        config: RaidSkillConfig = RAID_SKILL_CONFIG,
        *,
        profiler: PipelineProfiler | None = None,
    ) -> None:
        if recognizer.layer is not skill_layer:
            raise ValueError("Raid skill recognizer must use the supplied skill layer")
        self.detector = detector
        self.skill_layer = skill_layer
        self.recognizer = recognizer
        self.config = config
        self.configure_profiler(profiler)

    def configure_profiler(self, profiler: PipelineProfiler | None) -> None:
        """Attach optional tracing without changing model ownership or execution."""

        self._profiler = profiler
        self.detector._profiler = profiler
        self.skill_layer._profiler = profiler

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

    def release_runtime_sessions(self) -> None:
        """Release both sessions before either is transferred to an owner."""

        self.detector.release_runtime_session()
        self.skill_layer.release_runtime_session()

    def create_detection_owner(
        self,
        *,
        profiler: PipelineProfiler | None = None,
    ) -> "RaidSkillDetectionOwner":
        """Transfer the existing YOLO layer to its one inference owner.

        This intentionally returns a narrow stage façade instead of another
        ``RaidSkillAnalyzer``.  The YOLO owner neither references nor keeps
        the ArcFace session alive.
        """

        return RaidSkillDetectionOwner(
            self.detector,
            self.config,
            profiler=profiler,
        )

    def create_recognition_owner(
        self,
        *,
        profiler: PipelineProfiler | None = None,
    ) -> "RaidSkillRecognitionOwner":
        """Transfer the existing ArcFace layer to its one inference owner."""

        return RaidSkillRecognitionOwner(
            self.skill_layer,
            self.recognizer,
            self.config,
            profiler=profiler,
        )

    def prepare_frame(
        self,
        image: Any,
        roi_xyxy: tuple[int, int, int, int],
        *,
        frame_index: int | None = None,
        video_time_ms: int | None = None,
    ) -> PreparedRaidSkillFrame:
        """Copy the named raid ROI and prepare its detector canvas off-GPU."""

        import numpy as np

        left, top, right, bottom = roi_xyxy
        # Always own the ROI buffer. A full-width contiguous slice can make
        # ``ascontiguousarray`` return a view and accidentally retain the
        # decoded full frame through the model queues.
        with profile_span(self._profiler, "model", "model.raid_skill.frame_prepare", {
            "roi_width": right - left, "roi_height": bottom - top,
        }):
            roi = np.array(
                image[top:bottom, left:right],
                copy=True,
                order="C",
            )
        if roi.size == 0:
            return PreparedRaidSkillFrame(
                roi=roi,
                roi_xyxy=roi_xyxy,
                detector_image=None,
                canvas_offset_x=0,
                canvas_offset_y=0,
                frame_index=frame_index,
                video_time_ms=video_time_ms,
            )
        with profile_span(self._profiler, "model", "model.raid_skill.yolo.canvas_prepare", {
            "roi_width": int(roi.shape[1]), "roi_height": int(roi.shape[0]),
        }):
            detector_image, offset_x, offset_y = _place_roi_on_canvas(
                roi,
                scale=self.config.yolo_roi_canvas_scale,
                fill_value=self.config.yolo_roi_canvas_fill_value,
            )
        return PreparedRaidSkillFrame(
            roi=roi,
            roi_xyxy=roi_xyxy,
            detector_image=detector_image,
            canvas_offset_x=offset_x,
            canvas_offset_y=offset_y,
            frame_index=frame_index,
            video_time_ms=video_time_ms,
        )

    def detect_prepared_frames(
        self,
        frames: Sequence[PreparedRaidSkillFrame],
    ) -> tuple[DetectedRaidSkillFrame, ...]:
        """Batch YOLO for prepared frame ROIs and materialize card crops."""

        detector_inputs = [
            frame.detector_image
            for frame in frames
            if frame.detector_image is not None
        ]
        detections = (
            iter(self.detector.predict_batch(
                detector_inputs,
                profile_args={"candidate_frames": len(frames)},
            ))
            if detector_inputs
            else iter(())
        )
        results: list[DetectedRaidSkillFrame] = []
        with profile_span(self._profiler, "model", "model.raid_skill.yolo.postprocess_crop_materialize", {
            "candidate_frames": len(frames), "detector_inputs": len(detector_inputs),
        }):
            for frame in frames:
                if frame.detector_image is None:
                    results.append(DetectedRaidSkillFrame(frame, ()))
                    continue
                mapped = _apply_nms(
                    [
                        candidate
                        for detection in next(detections)
                        if detection.class_name == self.config.detector_class_name
                        for candidate in (
                            _map_detection_from_canvas(
                                detection,
                                offset_x=frame.canvas_offset_x,
                                offset_y=frame.canvas_offset_y,
                                roi_width=frame.roi.shape[1],
                                roi_height=frame.roi.shape[0],
                            ),
                        )
                        if candidate is not None
                    ],
                    iou_threshold=self.config.yolo_nms_iou_threshold,
                )
                mapped.sort(key=lambda item: ((item.x1 + item.x2) / 2.0, (item.y1 + item.y2) / 2.0))
                cards = tuple(
                    (detection, crop)
                    for detection in mapped
                    for crop in (_crop_detection_for_recognition(
                        frame.roi, detection, self.config.canonical_card_aspect_ratio,
                    ),)
                    if crop is not None
                )
                results.append(DetectedRaidSkillFrame(frame, cards))
        return tuple(results)

    def recognize_detected_frames(
        self,
        frames: Sequence[DetectedRaidSkillFrame],
        *,
        card_batch_size: int = 32,
    ) -> tuple[tuple[RaidSkillFrameDetection, ...], ...]:
        """Batch ArcFace crops across YOLO frames and regroup deterministically."""

        import numpy as np

        if card_batch_size <= 0:
            raise ValueError("skill ArcFace card batch size must be positive")
        with profile_span(self._profiler, "model", "model.skill.arcface.card_collection", {
            "candidate_frames": len(frames), "configured_max_batch_size": card_batch_size,
        }):
            all_cards = [card for frame in frames for card in frame.cards]
        if not all_cards:
            return tuple(() for _ in frames)

        embedding_parts: list[Any] = []
        probability_parts: list[Any] = []
        state_parts: list[Any] = []
        native_states: list[str] = []
        copy_parts: list[Any] = []
        crops = [crop for _, crop in all_cards]
        for chunk_index, start in enumerate(range(0, len(crops), card_batch_size)):
            chunk = crops[start : start + card_batch_size]
            output = self.skill_layer.predict_batch(
                chunk,
                profile_args={
                    "chunk_index": chunk_index, "chunk_size": len(chunk),
                    "configured_max_batch_size": card_batch_size, "card_count": len(crops),
                },
            )
            embedding_parts.append(output.embeddings)
            probability_parts.append(output.empty_probabilities)
            state_parts.append(output.state_probabilities)
            native_states.extend(output.native_states)
            copy_parts.append(output.copy_probabilities)
        with profile_span(self._profiler, "model", "model.skill.arcface.output_concat", {"card_count": len(crops)}):
            embeddings = np.concatenate(embedding_parts, axis=0)
            empty_probabilities = np.concatenate(probability_parts, axis=0)
            state_probabilities = np.concatenate(state_parts, axis=0)
            copy_probabilities = np.concatenate(copy_parts, axis=0)
        with profile_span(self._profiler, "model", "model.skill.arcface.empty_filter", {"card_count": len(crops)}):
            empty_flags = [state == "empty" for state in native_states]
            nonempty_indices = [index for index, empty_flag in enumerate(empty_flags) if not empty_flag]
        recognition_by_index: dict[int, Any] = {}
        if nonempty_indices:
            with profile_span(self._profiler, "model", "model.skill.arcface.canonical_match", {"card_count": len(crops), "nonempty_cards": len(nonempty_indices)}):
                recognized = self.recognizer.recognize_embeddings(embeddings[nonempty_indices])
                recognition_by_index = dict(zip(nonempty_indices, recognized, strict=True))

        results: list[tuple[RaidSkillFrameDetection, ...]] = []
        global_index = 0
        with profile_span(self._profiler, "model", "model.skill.arcface.result_materialize", {"candidate_frames": len(frames), "card_count": len(crops)}):
         for frame in frames:
            left, top, _, _ = frame.prepared.roi_xyxy
            frame_results: list[RaidSkillFrameDetection] = []
            for detection_index, (detection, crop) in enumerate(frame.cards):
                embedding = embeddings[global_index]
                probability = float(empty_probabilities[global_index])
                empty_flag = empty_flags[global_index]
                recognition = recognition_by_index.get(global_index)
                compact = RaidSkillResult(
                    detection_index=detection_index,
                    box_xyxy=(
                        detection.x1 + left,
                        detection.y1 + top,
                        detection.x2 + left,
                        detection.y2 + top,
                    ),
                    yolo_confidence=detection.confidence,
                    class_id=detection.class_id,
                    class_name=detection.class_name,
                    empty_probability=probability,
                    empty_flag=empty_flag,
                    native_state=native_states[global_index],
                    state_probabilities=tuple(float(v) for v in state_probabilities[global_index]),
                    copy_probability=float(copy_probabilities[global_index]),
                    copy_flag=bool(copy_probabilities[global_index] >= self.config.copy_probability_threshold) and not empty_flag,
                    card_luma=_card_luma(crop),
                    skill_card_id=(
                        recognition.skill_card_id if recognition is not None else None
                    ),
                    character_id=(
                        recognition.character_id if recognition is not None else None
                    ),
                    similarity=(
                        recognition.similarity if recognition is not None else None
                    ),
                    similarity_margin=(
                        recognition.similarity_margin
                        if recognition is not None
                        else None
                    ),
                    rejection_reason="empty" if empty_flag else "pending_x_slot",
                )
                frame_results.append(
                    RaidSkillFrameDetection(
                        result=compact,
                        roi_xyxy=frame.prepared.roi_xyxy,
                        embedding=np.ascontiguousarray(
                            embedding,
                            dtype=np.float32,
                        ),
                        top_matches=(
                            tuple(asdict(match) for match in recognition.top_matches)
                            if recognition is not None
                            else ()
                        ),
                    )
                )
                global_index += 1
            results.append(tuple(frame_results))
        return tuple(results)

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
        empty_flags = [state == "empty" for state in model_output.native_states]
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
        for detection_index, ((detection, crop), embedding, empty_probability, empty_flag) in enumerate(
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
                native_state=model_output.native_states[detection_index],
                state_probabilities=tuple(float(v) for v in model_output.state_probabilities[detection_index]),
                copy_probability=float(model_output.copy_probabilities[detection_index]),
                copy_flag=bool(model_output.copy_probabilities[detection_index] >= self.config.copy_probability_threshold) and not empty_flag,
                card_luma=_card_luma(crop),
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

    def analyze_frames(
        self,
        frames: Sequence[
            tuple[
                Any,
                tuple[int, int, int, int],
                int | None,
                int | None,
            ]
        ],
    ) -> tuple[tuple[RaidSkillFrameDetection, ...], ...]:
        """Compatibility wrapper around the split YOLO and ArcFace stages."""

        prepared = tuple(
            self.prepare_frame(
                image,
                roi_xyxy,
                frame_index=frame_index,
                video_time_ms=video_time_ms,
            )
            for image, roi_xyxy, frame_index, video_time_ms in frames
        )
        return self.recognize_detected_frames(
            self.detect_prepared_frames(prepared)
        )


class RaidSkillDetectionOwner:
    """The YOLO-only half of a raid-skill analyzer's runtime ownership.

    This holds the one original detector layer.  It deliberately has no
    ArcFace layer or recognizer attribute, making accidental cross-owner model
    retention impossible.
    """

    def __init__(
        self,
        detector: YOLOModelLayer,
        config: RaidSkillConfig,
        *,
        profiler: PipelineProfiler | None = None,
    ) -> None:
        self.detector = detector
        self.config = config
        self._profiler = profiler
        self.detector.claim_runtime_owner()
        self.detector._profiler = profiler

    def detect_prepared_frames(
        self,
        frames: Sequence[PreparedRaidSkillFrame],
    ) -> tuple[DetectedRaidSkillFrame, ...]:
        return RaidSkillAnalyzer.detect_prepared_frames(self, frames)  # type: ignore[arg-type]

    def release_runtime_session(self) -> None:
        self.detector.release_runtime_session()

    def release_runtime_owner(self) -> None:
        self.detector.release_runtime_owner()


class RaidSkillRecognitionOwner:
    """The ArcFace-only half of a raid-skill analyzer's runtime ownership."""

    def __init__(
        self,
        skill_layer: SkillArcFaceLayer,
        recognizer: SkillRecognizer,
        config: RaidSkillConfig,
        *,
        profiler: PipelineProfiler | None = None,
    ) -> None:
        if recognizer.layer is not skill_layer:
            raise ValueError("Raid skill recognizer must use the supplied skill layer")
        self.skill_layer = skill_layer
        self.recognizer = recognizer
        self.config = config
        self._profiler = profiler
        self.skill_layer.claim_runtime_owner()
        self.skill_layer._profiler = profiler

    def recognize_detected_frames(
        self,
        frames: Sequence[DetectedRaidSkillFrame],
        *,
        card_batch_size: int = 32,
    ) -> tuple[tuple[RaidSkillFrameDetection, ...], ...]:
        return RaidSkillAnalyzer.recognize_detected_frames(  # type: ignore[arg-type]
            self,
            frames,
            card_batch_size=card_batch_size,
        )

    def release_runtime_session(self) -> None:
        self.skill_layer.release_runtime_session()

    def release_runtime_owner(self) -> None:
        self.skill_layer.release_runtime_owner()


def create_raid_skill_analyzer(
    *,
    yolo_model_path: str | Path,
    skill_model_path: str | Path,
    canonical_cache_path: str | Path,
    config: RaidSkillConfig = RAID_SKILL_CONFIG,
    runtime: OrtRuntimeConfig | None = None,
    yolo_max_batch_size: int = 8,
    arcface_max_batch_size: int = 32,
) -> RaidSkillAnalyzer:
    runtime = runtime or OrtRuntimeConfig()
    # Fixed batch ranges keep TensorRT from rebuilding engines mid-analysis
    # when a pass produces batch sizes the earlier passes never used.
    use_tensorrt = runtime.preferred_provider == "tensorrt"
    detector = YOLOModelLayer(
        YOLOModelConfig(
            model_path=Path(yolo_model_path),
            runtime=runtime,
            profile=yolo_batch_profile(yolo_model_path, yolo_max_batch_size) if use_tensorrt else None,
            confidence_threshold=config.yolo_confidence_threshold,
        )
    )
    skill_layer = SkillArcFaceLayer(
        ArcFaceModelConfig(
            model_path=Path(skill_model_path),
            runtime=runtime,
            profile=(
                static_image_batch_profile(skill_model_path, arcface_max_batch_size)
                if use_tensorrt
                else None
            ),
        )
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


def _card_luma(crop: Any) -> float | None:
    """Mean Rec.601 luma of the card's centre (middle 60% each way), BGR like ``frame_luma``.

    The centre keeps the card art and leaves out its frame and the background,
    which dim with the screen whether or not the card is held.
    """
    import numpy as np

    array = np.asarray(crop)
    if array.ndim != 3 or array.shape[2] < 3:
        return None
    height, width = array.shape[:2]
    top, left = int(height * .2), int(width * .2)
    centre = array[top:max(int(height * .8), top + 1), left:max(int(width * .8), left + 1), :3]
    if centre.size == 0:
        return None
    centre = centre.astype(np.float32)
    return float((0.114 * centre[..., 0] + 0.587 * centre[..., 1] + 0.299 * centre[..., 2]).mean())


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
    "RaidSkillDetectionOwner",
    "RaidSkillFrameDetection",
    "RaidSkillRecognitionOwner",
    "create_raid_skill_analyzer",
]
