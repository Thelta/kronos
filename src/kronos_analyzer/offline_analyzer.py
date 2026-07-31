"""Offline, deterministic microbatch implementation behind ``analyze_video``."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, replace
import gc
import logging
from pathlib import Path
from collections import deque
import threading
import time
from typing import Any, Iterator

from .evidence_checkpoint import (
    AsyncCheckpointWriter,
    CheckpointIdentity,
    MobileEvidenceCheckpoint,
    policy_fingerprint,
)
from .ocr_engine import (
    OCRCropClassification,
    OCRRecognitionCrop,
    OCRRecognitionResult,
)
from .offline_runtime import (
    BoundedCloseableQueue,
    MessageKey,
    run_pipeline_tasks,
)
from .pipeline_profiler import (
    PipelineProfiler,
    profile_span,
    run_profiled_executor,
)
from .raid import bounds_from_box, find_timer_line
from .raid_skill_postprocessing import select_stable_raid_skill_x_slots
from .raid_timer_normalization import resolve_raid_timers
from .raid_tracker import RaidTracker
from .schemas import OCRDump, OCRLine
from .selective_server_pass import (
    ServerPassResult,
    apply_server_timer_evidence,
    select_tier1_timer_records,
)
from .session_aggregator import SceneObservation
from .timer_crop_arena import (
    AsyncTimerCropWriter,
    TimerCropArena,
    TimerCropWrite,
)


# Keep operational logs under the long-standing analyzer logger so existing
# deployments do not need logging configuration changes for the refactor.
logger = logging.getLogger("kronos_analyzer.video")
DECODE_QUEUE_SIZE = 8
MOBILE_OUTPUT_QUEUE_SIZE = 2
FRAME_PLAN_QUEUE_SIZE = 16
MODEL_RESULT_QUEUE_SIZE = 32
COST_BATCH_SIZE = 16
SKILL_YOLO_BATCH_SIZE = 8
SKILL_ARCFACE_BATCH_SIZE = 32
SKILL_ENVELOPE_QUEUE_SIZE = 4
COMPLETE_FRAME_QUEUE_SIZE = 2
MAX_RESIDENT_FRAMES = 32
OCR_RECOGNITION_BUCKET_WIDTHS = (
    96,
    128,
    192,
    256,
    320,
    512,
    768,
    1152,
    1664,
)
OCR_RECOGNITION_MAX_WAIT_FRAMES = 16
OCR_RECOGNITION_MAX_SOURCE_WIDTH_RATIO = 0.75


@dataclass(slots=True)
class _Frame:
    key: MessageKey
    frame_index: int
    video_time_ms: int
    image_name: str
    dump: OCRDump | None = None
    detection: Any = None
    ocr_provenance: dict[str, Any] | None = None


@dataclass(slots=True)
class _DecodedFrame:
    source: Any
    image: Any
    lease: "_FrameResidencyLease"


@dataclass(slots=True)
class _PrimaryFrame:
    metadata: _Frame
    image: Any
    lease: "_FrameResidencyLease"


@dataclass(frozen=True, slots=True)
class _MobileOCRBatch:
    batch_id: int
    frames: tuple[_DecodedFrame, ...]
    missing: tuple[_DecodedFrame, ...]


@dataclass(slots=True)
class _MobileOCRStageEnvelope:
    work: _MobileOCRBatch
    payload: Any


@dataclass(frozen=True, slots=True)
class _ScheduledRecognitionCrop:
    envelope_id: int
    crop_index: int
    arrival_frame: int
    bucket_width: int
    payload: OCRRecognitionCrop


@dataclass(slots=True)
class _PendingRecognitionEnvelope:
    envelope: _MobileOCRStageEnvelope
    results: list[OCRRecognitionResult | None]
    rec_seconds: float = 0.0


@dataclass(slots=True)
class _FramePlan:
    metadata: _Frame
    image: Any
    lease: "_FrameResidencyLease | None" = None
    frame_brightness: float | None = None


@dataclass(frozen=True, slots=True)
class _CostFrameWork:
    key: MessageKey
    payload: Any | None


@dataclass(frozen=True, slots=True)
class _SkillFrameWork:
    key: MessageKey
    payload: Any | None


@dataclass(frozen=True, slots=True)
class _ModelResult:
    key: MessageKey
    value: Any
    candidate: bool


@dataclass(frozen=True, slots=True)
class _SkillDetectionEnvelope:
    items: tuple[tuple[_SkillFrameWork, Any | None], ...]


@dataclass(slots=True)
class _CompleteFrame:
    plan: _FramePlan
    cost: _ModelResult
    skills: _ModelResult


@dataclass(slots=True)
class _FrameResidencyLease:
    """One permit held from materialization through ordered reduction."""

    tracker: "_FrameResidencyTracker"
    released: bool = False

    def release(self) -> None:
        if self.released:
            raise RuntimeError("raw-frame residency lease released twice")
        self.released = True
        self.tracker.release()


@dataclass(slots=True)
class _FrameResidencyTracker:
    capacity: int
    profiler: PipelineProfiler | None
    in_use: int = 0
    permits: asyncio.Semaphore = field(init=False)

    def __post_init__(self) -> None:
        self.permits = asyncio.Semaphore(self.capacity)

    async def acquire(self) -> _FrameResidencyLease:
        await self.permits.acquire()
        self.in_use += 1
        if self.profiler is not None:
            self.profiler.counter(
                "raw_frame.resident",
                {"count": self.in_use, "capacity": self.capacity},
            )
        return _FrameResidencyLease(self)

    def release(self) -> None:
        if self.in_use <= 0:
            raise RuntimeError("raw-frame residency tracker underflow")
        self.in_use -= 1
        self.permits.release()
        if self.profiler is not None:
            self.profiler.counter(
                "raw_frame.resident",
                {"count": self.in_use, "capacity": self.capacity},
            )


@dataclass(slots=True)
class _ServerReplayFrame:
    key: MessageKey
    image: Any


@dataclass(frozen=True, slots=True)
class _CompactOCRRun:
    """OCR evidence without RapidOCR's visualization/full-image closure."""

    dump: OCRDump


class _SingleOwnerModelExecutor:
    """Create, invoke, and destroy one model entirely on one worker thread."""

    def __init__(
        self,
        *,
        name: str,
        factory: Any,
        profiler: PipelineProfiler | None = None,
    ):
        self._factory = factory
        self._name = name
        self._profiler = profiler
        self._local = threading.local()
        self._started = False
        self._executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix=name,
            initializer=self._initialize,
        )

    def _initialize(self) -> None:
        self._local.model = self._factory()

    async def call(
        self,
        operation: Any,
        *,
        profile_name: str | None = None,
        profile_args: dict[str, Any] | None = None,
    ) -> Any:
        self._started = True
        return await run_profiled_executor(
            self._executor,
            lambda: operation(self._local.model),
            profiler=self._profiler,
            name=profile_name or self._name,
            args=profile_args,
        )

    async def close(self) -> None:
        if self._started:
            await asyncio.get_running_loop().run_in_executor(
                self._executor,
                self._release,
            )
        self._executor.shutdown(wait=True, cancel_futures=False)

    def _release(self) -> None:
        model = self._local.model
        del self._local.model
        del model
        gc.collect()


class _ConcurrentSharedModelExecutor:
    """Bound concurrent calls against one explicitly shared model/session."""

    def __init__(
        self,
        *,
        name: str,
        model: Any,
        max_in_flight: int,
        profiler: PipelineProfiler | None = None,
    ):
        if max_in_flight < 1:
            raise ValueError("max_in_flight must be positive")
        self._model = model
        self._name = name
        self._profiler = profiler
        self._executor = ThreadPoolExecutor(
            max_workers=max_in_flight,
            thread_name_prefix=name,
        )

    async def call(
        self,
        operation: Any,
        *,
        profile_name: str | None = None,
        profile_args: dict[str, Any] | None = None,
    ) -> Any:
        return await run_profiled_executor(
            self._executor,
            lambda: operation(self._model),
            profiler=self._profiler,
            name=profile_name or self._name,
            args=profile_args,
        )

    async def close(self) -> None:
        self._executor.shutdown(wait=True, cancel_futures=False)


@dataclass(slots=True)
class _LegacyCropClassification:
    images: list[Any]


class _LegacyStagedOCREngineAdapter:
    """Compatibility only; production RapidOCR implements the staged API."""

    def __init__(self, engine: Any):
        self.engine = engine

    def prepare_detection_batch(
        self,
        images: list[Any],
        names: list[str],
        **_: Any,
    ) -> tuple[list[Any], list[str]]:
        return images, names

    def infer_detection_batch(self, prepared: Any, **_: Any) -> Any:
        return prepared

    def postprocess_detection_batch(self, detected: Any, **_: Any) -> Any:
        return detected

    def classify_crop_batch(self, crops: Any, **_: Any) -> Any:
        return crops

    def recognize_crop_batch(self, classified: Any, **_: Any) -> tuple[Any, ...]:
        images, names = classified
        run_batch = getattr(self.engine, "run_batch", None)
        if callable(run_batch):
            return tuple(
                run_batch(images, names, model_preset="mobile")
            )
        return tuple(
            self.engine.run(image, name, model_preset="mobile")
            for image, name in zip(images, names, strict=True)
        )

    def assemble_ocr_batch(self, recognized: Any, **_: Any) -> tuple[Any, ...]:
        return tuple(recognized)

    @property
    def classification_enabled(self) -> bool:
        # Delegate to the wrapped engine so the adapter never reports a state the
        # real engine does not have. Unknown engines are treated as enabled,
        # which keeps the original two-stage call path.
        enabled = getattr(self.engine, "classification_enabled", None)
        return True if enabled is None else bool(enabled)

    def classify_crops(self, crops: list[Any], **_: Any) -> _LegacyCropClassification:
        return _LegacyCropClassification(list(crops))

    def recognize_classified_crops(
        self,
        classified: _LegacyCropClassification,
        **_: Any,
    ) -> list[OCRLine]:
        return list(
            self.engine.recognize_crops(
                classified.images,
                profile="default",
                model_preset="mobile",
            )
        )

    def recognize_crops(
        self,
        crops: list[Any],
        profile: str = "default",
        **_: Any,
    ) -> list[OCRLine]:
        return list(
            self.engine.recognize_crops(
                crops,
                profile=profile,
                model_preset="mobile",
            )
        )

    def detect_text(self, image_array: Any, **_: Any) -> Any:
        return self.engine.detect_text(image_array, model_preset="mobile")


def _ensure_staged_ocr_engine(engine: Any) -> Any:
    required = (
        "prepare_detection_batch",
        "infer_detection_batch",
        "postprocess_detection_batch",
        "classify_crop_batch",
        "recognize_crop_batch",
        "assemble_ocr_batch",
    )
    if all(callable(getattr(engine, name, None)) for name in required):
        return engine
    return _LegacyStagedOCREngineAdapter(engine)


class _OwnerOCREngineProxy:
    """Synchronously expose auxiliary OCR through the async component owners."""

    def __init__(
        self,
        *,
        engine: Any,
        loop: asyncio.AbstractEventLoop,
        detector_owner: (
            _SingleOwnerModelExecutor | _ConcurrentSharedModelExecutor
        ),
        classification_owner: _SingleOwnerModelExecutor,
        recognition_owner: _SingleOwnerModelExecutor,
    ):
        self._engine = engine
        self._loop = loop
        self._detector_owner = detector_owner
        self._classification_owner = classification_owner
        self._recognition_owner = recognition_owner

    def _wait(self, coroutine: Any) -> Any:
        return asyncio.run_coroutine_threadsafe(
            coroutine,
            self._loop,
        ).result()

    def _classification_enabled(self) -> bool:
        """Read the engine's real classifier state, defaulting to enabled.

        ``_LegacyStagedOCREngineAdapter`` forwards this to the engine it wraps,
        so both shapes the proxy can hold answer from live engine state instead
        of a flag captured at construction time.
        """

        enabled = getattr(self._engine, "classification_enabled", None)
        return True if enabled is None else bool(enabled)

    def detect_text(self, image_array: Any, **_: Any) -> list[list[list[float]]]:
        return self._wait(self._detect_text(image_array))

    async def _detect_text(self, image_array: Any) -> list[list[list[float]]]:
        if isinstance(self._engine, _LegacyStagedOCREngineAdapter):
            return await self._detector_owner.call(
                lambda owner: owner.detect_text(
                    image_array,
                    model_preset="mobile",
                ),
            )
        prepared = await asyncio.to_thread(
            self._engine.prepare_detection_batch,
            [image_array],
            ["auxiliary_crop"],
            model_preset="mobile",
        )
        detected = await self._detector_owner.call(
            lambda owner: owner.infer_detection_batch(
                prepared,
                model_preset="mobile",
            ),
        )
        crops = await asyncio.to_thread(
            self._engine.postprocess_detection_batch,
            detected,
            model_preset="mobile",
        )
        boxes = crops.detected.prepared.frames[0]["det"].boxes
        if boxes is None:
            return []
        return [
            [[float(point[0]), float(point[1])] for point in box]
            for box in boxes
        ]

    def recognize_crops(
        self,
        crops: list[Any],
        profile: str = "default",
        **_: Any,
    ) -> list[OCRLine]:
        return self._wait(self._recognize_crops(crops, profile))

    async def _recognize_crops(
        self,
        crops: list[Any],
        profile: str,
    ) -> list[OCRLine]:
        if not crops:
            return []
        if profile == "digits":
            return await self._recognition_owner.call(
                lambda owner: owner.recognize_crops(
                    crops,
                    profile="digits",
                    model_preset="mobile",
                ),
            )
        if profile != "default":
            raise ValueError(f"Unsupported recognition profile: {profile}")
        if self._classification_enabled():
            classified: Any = await self._classification_owner.call(
                lambda owner: owner.classify_crops(
                    crops,
                    model_preset="mobile",
                ),
            )
        else:
            # With the 0/180 classifier off, ``classify_crops`` short-circuits and
            # hands the images straight back. Building that same result locally
            # avoids a full cross-thread owner acquisition that would do nothing.
            classified = OCRCropClassification(list(crops), None, 0.0)
        return await self._recognition_owner.call(
            lambda owner: owner.recognize_classified_crops(
                classified,
                model_preset="mobile",
            ),
        )


@dataclass(slots=True)
class _ReducedEvidence:
    observation: SceneObservation | None
    dump: OCRDump
    diagnostics: dict[str, Any]
    detections: tuple[Any, ...]


def analyze_offline_core(
    *,
    video_path: Path,
    engine: Any,
    raid_tracker: RaidTracker,
    analysis_store: Any,
    video_source: Any,
    analysis_frame_interval_ms: int,
    mobile_ocr_batch_size: int = 8,
    pipeline_profiler: PipelineProfiler | None = None,
) -> Any:
    """Run mobile evidence, batched models, selective server OCR, final reduce."""

    from .video import VideoAnalysisResult

    stream_id = video_path.stem
    checkpoint_dir = (
        analysis_store.output_path.parent
        / f".{analysis_store.output_path.name}.evidence"
    )
    checkpoint = MobileEvidenceCheckpoint(
        checkpoint_dir,
        CheckpointIdentity(
            stream_id=stream_id,
            source_video_path=str(video_path.expanduser().resolve()),
            policy_fingerprint=policy_fingerprint(
                {
                    "ocr_primary": "mobile",
                    "character_select_server": "mobile_positive_only",
                    "timer_server_tiers": [
                        "held_previous",
                        "pre_start_unresolved",
                    ],
                    "analysis_frame_interval_ms": analysis_frame_interval_ms,
                    "mobile_ocr_batch_size": mobile_ocr_batch_size,
                    "mobile_ocr_pipeline_version": 4,
                }
            ),
        ),
    )
    timer_arena = TimerCropArena(checkpoint_dir)
    with profile_span(pipeline_profiler, "phase", "mobile"):
        (
            frames,
            decoded_count,
            provisional_observations,
            reduced_by_key,
            skill_count,
        ) = _run_or_restore_mobile_pass(
            video_path,
            video_source,
            stream_id=stream_id,
            interval_ms=analysis_frame_interval_ms,
            engine=engine,
            checkpoint=checkpoint,
            raid_tracker=raid_tracker,
            timer_arena=timer_arena,
            mobile_ocr_batch_size=mobile_ocr_batch_size,
            pipeline_profiler=pipeline_profiler,
        )
    _release_torch_cuda_cache("after_mobile")

    with profile_span(pipeline_profiler, "service", "timer.provisional_normalize"):
        provisional = resolve_raid_timers(
            provisional_observations,
            timer_max_ms=raid_tracker.timer_max_ms,
        )
    timer_requests = select_tier1_timer_records(provisional, timer_arena)
    character_keys = [
        frame.key for frame in frames if getattr(frame.detection, "scene", None) == "character_select"
    ]
    if timer_requests or character_keys:
        try:
            with profile_span(pipeline_profiler, "phase", "server"):
                server = asyncio.run(
                    _run_async_selective_server_pass(
                        engine=engine,
                        timer_requests=timer_requests,
                        timer_arena=timer_arena,
                        character_select_keys=character_keys,
                        frames=frames,
                        video_path=video_path,
                        video_source=video_source,
                        process_character_select=_server_character_select_processor(
                            engine
                        ),
                        pipeline_profiler=pipeline_profiler,
                    )
                )
        finally:
            unload = getattr(engine, "unload", None)
            if callable(unload):
                logger.info("Unloading server OCR preset on orchestration thread")
                unload()
                logger.info("Unloaded server OCR preset")
            _release_torch_cuda_cache("after_server")
    else:
        server = ServerPassResult({}, {}, {}, {}, {})

    observations = _apply_server_character_evidence(
        provisional_observations,
        reduced_by_key,
        server.character_select_runs,
        server.character_select_results,
    )
    # The server candidate overlay is explicit evidence for final whole-timeline
    # normalization.  VideoAnalysisStore performs the canonical atomic
    # normalization after its writer closes.
    observations = list(
        apply_server_timer_evidence(
            observations, server.timer_lines, stream_id=stream_id
        )
    )
    with profile_span(pipeline_profiler, "phase", "final_persist"):
        _persist_reduced_evidence(
            frames,
            observations=observations,
            reduced_by_key=reduced_by_key,
            server_character_runs=server.character_select_runs,
            server_timer_lines=server.timer_lines,
            persist=analysis_store,
        )
    selection = select_stable_raid_skill_x_slots(
        observations,
        raid_tracker.skill_analyzer.config
        if raid_tracker.skill_analyzer is not None
        else None,
    )
    analysis_store.apply_selection(selection)
    return VideoAnalysisResult(
        analysis_path=None,
        decoded_frame_count=decoded_count,
        sampled_frame_count=len(frames),
        resolved_event_count=len(observations),
        skill_detection_count=skill_count,
    )


def _run_or_restore_mobile_pass(
    video_path: Path,
    video_source: Any,
    *,
    stream_id: str,
    interval_ms: int,
    engine: Any,
    checkpoint: MobileEvidenceCheckpoint,
    raid_tracker: RaidTracker,
    timer_arena: TimerCropArena,
    mobile_ocr_batch_size: int = 8,
    pipeline_profiler: PipelineProfiler | None = None,
) -> tuple[
    list[_Frame],
    int,
    list[SceneObservation],
    dict[MessageKey, _ReducedEvidence],
    int,
]:
    if not 1 <= mobile_ocr_batch_size <= 8:
        raise ValueError("mobile OCR batch size must be between 1 and 8")
    frames: list[_Frame] = []
    decoded_count = 0
    observations: list[SceneObservation] = []
    reduced_by_key: dict[MessageKey, _ReducedEvidence] = {}
    skill_count = 0

    async def run_pass() -> None:
        nonlocal decoded_count, skill_count
        from .cli import detect_scene_details

        staged_engine = _ensure_staged_ocr_engine(engine)
        restored = {
            int(record["frame_index"]): record for record in checkpoint.records()
        }
        writer = AsyncCheckpointWriter(
            checkpoint,
            profiler=pipeline_profiler,
        )
        timer_writer = AsyncTimerCropWriter(
            timer_arena,
            profiler=pipeline_profiler,
        )
        # The two lanes run the same extract on the same frames, so they are
        # given distinct profile categories; a shared one would average the
        # prepare-side inference-free path together with the reduce-side one.
        prepare_tracker = _fresh_tracker(
            raid_tracker,
            profiler=pipeline_profiler,
            profile_category="raid_extract.prepare",
        )
        reduce_tracker = _fresh_tracker(
            raid_tracker,
            profiler=pipeline_profiler,
            profile_category="raid_extract.reduce",
        )
        arena_frames = {record.frame_index for record in timer_arena.records}
        decoded_queue = BoundedCloseableQueue[_DecodedFrame](
            DECODE_QUEUE_SIZE, name="decoded", profiler=pipeline_profiler
        )
        ocr_batch_queue = BoundedCloseableQueue[_MobileOCRBatch](
            1, name="ocr_batch", profiler=pipeline_profiler
        )
        ocr_prepared_queue = BoundedCloseableQueue[_MobileOCRStageEnvelope](
            1, name="ocr_prepared", profiler=pipeline_profiler
        )
        ocr_detected_queue = BoundedCloseableQueue[_MobileOCRStageEnvelope](
            1, name="ocr_detected", profiler=pipeline_profiler
        )
        ocr_crop_queue = BoundedCloseableQueue[_MobileOCRStageEnvelope](
            1, name="ocr_crops", profiler=pipeline_profiler
        )
        ocr_classified_queue = BoundedCloseableQueue[
            _MobileOCRStageEnvelope
        ](1, name="ocr_classified", profiler=pipeline_profiler)
        ocr_recognized_queue = BoundedCloseableQueue[
            _MobileOCRStageEnvelope
        ](1, name="ocr_recognized", profiler=pipeline_profiler)
        primary_queue = BoundedCloseableQueue[_PrimaryFrame](
            MOBILE_OUTPUT_QUEUE_SIZE,
            name="primary",
            profiler=pipeline_profiler,
        )
        plan_queue = BoundedCloseableQueue[_FramePlan](
            FRAME_PLAN_QUEUE_SIZE, name="frame_plan", profiler=pipeline_profiler
        )
        cost_input = BoundedCloseableQueue[_CostFrameWork](
            COST_BATCH_SIZE * 2, name="cost_input", profiler=pipeline_profiler
        )
        cost_output = BoundedCloseableQueue[_ModelResult](
            MODEL_RESULT_QUEUE_SIZE, name="cost_output", profiler=pipeline_profiler
        )
        skill_input = BoundedCloseableQueue[_SkillFrameWork](
            SKILL_YOLO_BATCH_SIZE * 2,
            name="skill_input",
            profiler=pipeline_profiler,
        )
        skill_envelopes = BoundedCloseableQueue[_SkillDetectionEnvelope](
            SKILL_ENVELOPE_QUEUE_SIZE,
            name="skill_envelopes",
            profiler=pipeline_profiler,
        )
        skill_output = BoundedCloseableQueue[_ModelResult](
            MODEL_RESULT_QUEUE_SIZE, name="skill_output", profiler=pipeline_profiler
        )
        complete_queue = BoundedCloseableQueue[_CompleteFrame](
            COMPLETE_FRAME_QUEUE_SIZE, name="complete", profiler=pipeline_profiler
        )
        sampled_indices: set[int] = set()
        frame_residency = _FrameResidencyTracker(
            MAX_RESIDENT_FRAMES,
            pipeline_profiler,
        )
        ocr_prepare_executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="kronos-ocr-prepare",
        )
        ocr_postprocess_executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="kronos-ocr-postprocess",
        )
        ocr_assemble_executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="kronos-ocr-assemble",
        )
        detector_owner = _ConcurrentSharedModelExecutor(
            name="kronos-mobile-ocr-detector",
            model=staged_engine,
            max_in_flight=2,
            profiler=pipeline_profiler,
        )
        # The classifier gets its own owner thread rather than sharing the
        # recognizer's: classification is a cheap per-crop stage that would
        # otherwise sit queued behind whole recognition batches, stalling the
        # stage pipeline. The cls and rec ORT sessions are distinct objects, so
        # both owners can drive the one shared engine concurrently.
        classification_owner = _SingleOwnerModelExecutor(
            name="kronos-mobile-ocr-classification",
            factory=lambda: staged_engine,
            profiler=pipeline_profiler,
        )
        recognition_owner = _SingleOwnerModelExecutor(
            name="kronos-mobile-ocr-recognition",
            factory=lambda: staged_engine,
            profiler=pipeline_profiler,
        )
        preparation_engine = _OwnerOCREngineProxy(
            engine=staged_engine,
            loop=asyncio.get_running_loop(),
            detector_owner=detector_owner,
            classification_owner=classification_owner,
            recognition_owner=recognition_owner,
        )

        async def checked_ocr_stage(
            stage: str,
            work: _MobileOCRBatch,
            awaitable: Any,
        ) -> Any:
            try:
                return await awaitable
            except Exception as exc:
                source = work.missing[0].source if work.missing else work.frames[0].source
                raise RuntimeError(
                    f"Video analysis failed during mobile OCR stage={stage} "
                    f"frame={source.frame_index} time_ms={source.video_time_ms} "
                    f"image={source.image_name}"
                ) from exc

        async def decode() -> None:
            nonlocal decoded_count
            next_time: int | None = None
            try:
                reader = _AsyncVideoReader(
                    video_source,
                    video_path,
                    profiler=pipeline_profiler,
                )
                while True:
                    source_frame = await reader.next()
                    if source_frame is None:
                        break
                    decoded_count += 1
                    if next_time is None:
                        next_time = source_frame.video_time_ms
                    if source_frame.video_time_ms < next_time:
                        continue
                    next_time = source_frame.video_time_ms + interval_ms
                    sampled_indices.add(source_frame.frame_index)
                    lease = await frame_residency.acquire()
                    try:
                        await decoded_queue.put(
                            _DecodedFrame(
                                source_frame,
                                getattr(source_frame, "image_array", None),
                                lease,
                            )
                        )
                    except BaseException:
                        lease.release()
                        raise
            finally:
                if "reader" in locals():
                    await reader.close()
                await decoded_queue.close()

        async def collect_mobile_ocr_batches() -> None:
            batch: list[_DecodedFrame] = []
            batch_id = 0
            try:
                while True:
                    decoded = await decoded_queue.get()
                    if decoded is None:
                        break
                    if (
                        decoded.source.frame_index in restored
                        and decoded.image is None
                    ):
                        # Restored frames bypass detector preparation but still
                        # need CPU pixels downstream. Materialize them in stream
                        # order while inferred frames remain tensor-resident.
                        decoded.image = await asyncio.to_thread(
                            decoded.source.materialize_image
                        )
                    batch.append(decoded)
                    if len(batch) == mobile_ocr_batch_size:
                        await ocr_batch_queue.put(
                            _make_mobile_ocr_batch(
                                batch_id,
                                batch,
                                restored,
                            )
                        )
                        batch = []
                        batch_id += 1
                if batch:
                    await ocr_batch_queue.put(
                        _make_mobile_ocr_batch(
                            batch_id,
                            batch,
                            restored,
                        )
                    )
            finally:
                await ocr_batch_queue.close()

        async def prepare_ocr_batches() -> None:
            loop = asyncio.get_running_loop()
            try:
                while True:
                    work = await ocr_batch_queue.get()
                    if work is None:
                        return
                    payload = None
                    if work.missing:
                        started = loop.time()
                        payload = await checked_ocr_stage(
                            "prepare",
                            work,
                            run_profiled_executor(
                                ocr_prepare_executor,
                                lambda work=work: staged_engine.prepare_detection_batch(
                                    [
                                        _detector_input(decoded)
                                        for decoded in work.missing
                                    ],
                                    [
                                        decoded.source.image_name
                                        for decoded in work.missing
                                    ],
                                    model_preset="mobile",
                                ),
                                profiler=pipeline_profiler,
                                name="ocr.prepare",
                                args={
                                    "batch_id": work.batch_id,
                                    "frames": len(work.missing),
                                },
                            ),
                        )
                        _log_ocr_stage(
                            "prepare",
                            work,
                            loop.time() - started,
                        )
                    await ocr_prepared_queue.put(
                        _MobileOCRStageEnvelope(work, payload)
                    )
            finally:
                await ocr_prepared_queue.close()

        async def infer_ocr_detections() -> None:
            loop = asyncio.get_running_loop()
            pending: deque[asyncio.Task[_MobileOCRStageEnvelope]] = deque()

            async def infer_one(
                envelope: _MobileOCRStageEnvelope,
            ) -> _MobileOCRStageEnvelope:
                payload = None
                if envelope.payload is not None:
                    started = loop.time()
                    payload = await checked_ocr_stage(
                        "detect",
                        envelope.work,
                        detector_owner.call(
                            lambda owner, prepared=envelope.payload: (
                                owner.infer_detection_batch(
                                    prepared,
                                    model_preset="mobile",
                                )
                            ),
                            profile_name="ocr.detect",
                            profile_args={
                                "batch_id": envelope.work.batch_id,
                                "frames": len(envelope.work.missing),
                            },
                        ),
                    )
                    _log_ocr_stage(
                        "detect",
                        envelope.work,
                        loop.time() - started,
                    )
                return _MobileOCRStageEnvelope(envelope.work, payload)

            try:
                input_closed = False
                while not input_closed or pending:
                    while not input_closed and len(pending) < 2:
                        envelope = await ocr_prepared_queue.get()
                        if envelope is None:
                            input_closed = True
                            break
                        pending.append(asyncio.create_task(infer_one(envelope)))
                    if pending:
                        # Await and publish in input order even if the second
                        # ORT Run completes first.
                        await ocr_detected_queue.put(await pending.popleft())
            finally:
                for task in pending:
                    task.cancel()
                if pending:
                    await asyncio.gather(*pending, return_exceptions=True)
                await ocr_detected_queue.close()

        async def postprocess_ocr_detections() -> None:
            loop = asyncio.get_running_loop()
            try:
                while True:
                    envelope = await ocr_detected_queue.get()
                    if envelope is None:
                        return
                    payload = None
                    if envelope.payload is not None:
                        started = loop.time()
                        payload = await checked_ocr_stage(
                            "postprocess_crop",
                            envelope.work,
                            run_profiled_executor(
                                ocr_postprocess_executor,
                                lambda detected=envelope.payload, work=envelope.work: (
                                    _materialize_and_postprocess_detection_batch(
                                        staged_engine,
                                        detected,
                                        work.missing,
                                    )
                                ),
                                profiler=pipeline_profiler,
                                name="ocr.postprocess_crop",
                                args={
                                    "batch_id": envelope.work.batch_id,
                                    "frames": len(envelope.work.missing),
                                },
                            ),
                        )
                        _log_ocr_stage(
                            "postprocess_crop",
                            envelope.work,
                            loop.time() - started,
                        )
                    await ocr_crop_queue.put(
                        _MobileOCRStageEnvelope(envelope.work, payload)
                    )
            finally:
                await ocr_crop_queue.close()

        async def classify_ocr_crops() -> None:
            loop = asyncio.get_running_loop()
            try:
                while True:
                    envelope = await ocr_crop_queue.get()
                    if envelope is None:
                        return
                    payload = None
                    if envelope.payload is not None:
                        started = loop.time()
                        payload = await checked_ocr_stage(
                            "classify",
                            envelope.work,
                            classification_owner.call(
                                lambda owner, crops=envelope.payload: (
                                    owner.classify_crop_batch(
                                        crops,
                                        model_preset="mobile",
                                    )
                                ),
                                profile_name="ocr.classify",
                                profile_args={
                                    "batch_id": envelope.work.batch_id,
                                    "frames": len(envelope.work.missing),
                                },
                            ),
                        )
                        _log_ocr_stage(
                            "classify",
                            envelope.work,
                            loop.time() - started,
                        )
                    await ocr_classified_queue.put(
                        _MobileOCRStageEnvelope(envelope.work, payload)
                    )
            finally:
                await ocr_classified_queue.close()

        async def recognize_ocr_crops() -> None:
            loop = asyncio.get_running_loop()
            supports_scheduler = all(
                callable(getattr(staged_engine, name, None))
                for name in (
                    "split_recognition_batch",
                    "recognize_scheduled_crops",
                    "merge_recognition_batch",
                )
            )
            pending: dict[int, _PendingRecognitionEnvelope] = {}
            pending_order: deque[int] = deque()
            buckets: dict[int, deque[_ScheduledRecognitionCrop]] = {
                width: deque() for width in OCR_RECOGNITION_BUCKET_WIDTHS
            }
            next_envelope_id = 0
            seen_frames = 0
            limits = _recognition_bucket_limits(
                int(getattr(staged_engine, "recognition_batch_size", 16))
            )

            async def publish_completed() -> None:
                while pending_order:
                    envelope_id = pending_order[0]
                    state = pending[envelope_id]
                    if any(result is None for result in state.results):
                        return
                    pending_order.popleft()
                    del pending[envelope_id]
                    merged = await checked_ocr_stage(
                        "recognize_merge",
                        state.envelope.work,
                        recognition_owner.call(
                            lambda owner, state=state: owner.merge_recognition_batch(
                                state.envelope.payload,
                                [result for result in state.results if result is not None],
                                rec_seconds=state.rec_seconds,
                                model_preset="mobile",
                            ),
                        ),
                    )
                    await ocr_recognized_queue.put(
                        _MobileOCRStageEnvelope(state.envelope.work, merged)
                    )

            def next_dispatch(*, force: bool) -> tuple[int, list[_ScheduledRecognitionCrop], str] | None:
                candidates: list[tuple[tuple[Any, ...], int, str]] = []
                for width, queue in buckets.items():
                    if not queue:
                        continue
                    limit = limits[width]
                    age = seen_frames - queue[0].arrival_frame
                    overdue = age >= OCR_RECOGNITION_MAX_WAIT_FRAMES
                    full = len(queue) >= limit
                    if not (force or overdue or full):
                        continue
                    reason = "end_of_stream" if force else ("max_age" if overdue else "full")
                    # Aged work has priority so a continuously full common bucket
                    # cannot starve rare widths. Every tie-break is input-derived.
                    priority = (
                        0 if overdue else 1,
                        queue[0].arrival_frame,
                        0 if full else 1,
                        -(min(len(queue), limit) / limit),
                        width,
                    )
                    candidates.append((priority, width, reason))
                if not candidates:
                    return None
                _priority, width, reason = min(candidates)
                queue = buckets[width]
                count = min(len(queue), limits[width])
                return width, [queue.popleft() for _ in range(count)], reason

            async def dispatch_ready(*, force: bool) -> None:
                while True:
                    dispatch = next_dispatch(force=force)
                    if dispatch is None:
                        return
                    width, items, reason = dispatch
                    started = loop.time()
                    anchor = pending[items[0].envelope_id].envelope.work
                    results = await checked_ocr_stage(
                        "recognize",
                        anchor,
                        recognition_owner.call(
                            lambda owner, items=items, width=width: (
                                owner.recognize_scheduled_crops(
                                    [item.payload for item in items],
                                    bucket_width=width,
                                    model_preset="mobile",
                                )
                            ),
                            profile_name="ocr.recognize",
                            profile_args={
                                "bucket_width": width,
                                "crops": len(items),
                                "flush_reason": reason,
                                "occupancy": round(len(items) / limits[width], 4),
                                "useful_width": sum(item.payload.width for item in items),
                                "padded_width": width * len(items),
                                "oldest_age_frames": seen_frames - items[0].arrival_frame,
                            },
                        ),
                    )
                    if len(results) != len(items):
                        raise ValueError("OCR scheduler returned a different crop count")
                    elapsed = loop.time() - started
                    counts: dict[int, int] = {}
                    for item, result in zip(items, results, strict=True):
                        state = pending[item.envelope_id]
                        state.results[item.crop_index] = result
                        counts[item.envelope_id] = counts.get(item.envelope_id, 0) + 1
                    for envelope_id, count in counts.items():
                        pending[envelope_id].rec_seconds += elapsed * count / len(items)
                    logger.debug(
                        "OCR recognition dispatch width=%d crops=%d reason=%s age_frames=%d elapsed_ms=%.3f",
                        width,
                        len(items),
                        reason,
                        seen_frames - items[0].arrival_frame,
                        elapsed * 1000.0,
                    )
                    if pipeline_profiler is not None:
                        pipeline_profiler.counter(
                            "ocr.recognition.scheduler",
                            {
                                "pending_envelopes": len(pending),
                                "queued_crops": sum(len(queue) for queue in buckets.values()),
                                "bucket_width": width,
                                "batch_size": len(items),
                                "flush_reason": reason,
                            },
                        )
                    await publish_completed()

            try:
                while True:
                    envelope = await ocr_classified_queue.get()
                    if envelope is None:
                        if supports_scheduler:
                            await dispatch_ready(force=True)
                            await publish_completed()
                            if pending:
                                raise RuntimeError(
                                    f"OCR recognition scheduler ended with {len(pending)} incomplete envelopes"
                                )
                        return
                    payload = None
                    if envelope.payload is not None:
                        if supports_scheduler:
                            envelope_id = next_envelope_id
                            next_envelope_id += 1
                            crops = await checked_ocr_stage(
                                "recognize_split",
                                envelope.work,
                                recognition_owner.call(
                                    lambda owner, classified=envelope.payload: (
                                        owner.split_recognition_batch(
                                            classified,
                                            model_preset="mobile",
                                        )
                                    )
                                ),
                            )
                            state = _PendingRecognitionEnvelope(
                                envelope,
                                [None] * len(crops),
                            )
                            pending[envelope_id] = state
                            pending_order.append(envelope_id)
                            width_histogram: dict[str, int] = {}
                            rejected_count = 0
                            rejected_pixel_width = 0
                            rejected_content_width = 0
                            rejected_crops: list[dict[str, int]] = []
                            for crop_index, crop in enumerate(crops):
                                width_key = str(crop.width)
                                width_histogram[width_key] = (
                                    width_histogram.get(width_key, 0) + 1
                                )
                                if _recognition_crop_is_overwide(crop):
                                    state.results[crop_index] = OCRRecognitionResult(
                                        "",
                                        0.0,
                                        None,
                                    )
                                    rejected_count += 1
                                    rejected_pixel_width += int(crop.pixel_width or 0)
                                    rejected_content_width += crop.width
                                    rejected_crops.append(
                                        {
                                            "crop_index": crop_index,
                                            "source_width": int(crop.source_width or 0),
                                            "pixel_width": int(crop.pixel_width or 0),
                                            "content_width": crop.width,
                                        }
                                    )
                                    continue
                                bucket_width = _recognition_bucket_width(crop.width)
                                buckets[bucket_width].append(
                                    _ScheduledRecognitionCrop(
                                        envelope_id=envelope_id,
                                        crop_index=crop_index,
                                        arrival_frame=seen_frames,
                                        bucket_width=bucket_width,
                                        payload=crop,
                                    )
                                )
                            if pipeline_profiler is not None and crops:
                                pipeline_profiler.counter(
                                    "ocr.recognition.input_widths",
                                    {
                                        "width_histogram": width_histogram,
                                        "crop_count": len(crops),
                                        "rejected_overwide": rejected_count,
                                        "rejected_pixel_width": rejected_pixel_width,
                                        "rejected_content_width": rejected_content_width,
                                        "rejected_crops": rejected_crops,
                                    },
                                )
                            seen_frames += len(envelope.work.frames)
                            await publish_completed()
                            await dispatch_ready(force=False)
                            continue
                        started = loop.time()
                        payload = await checked_ocr_stage(
                            "recognize",
                            envelope.work,
                            recognition_owner.call(
                                lambda owner, classified=envelope.payload: (
                                    owner.recognize_crop_batch(
                                        classified,
                                        model_preset="mobile",
                                    )
                                ),
                                profile_name="ocr.recognize",
                                profile_args={
                                    "batch_id": envelope.work.batch_id,
                                    "frames": len(envelope.work.missing),
                                },
                            ),
                        )
                        _log_ocr_stage(
                            "recognize",
                            envelope.work,
                            loop.time() - started,
                        )
                    await ocr_recognized_queue.put(
                        _MobileOCRStageEnvelope(envelope.work, payload)
                    )
            finally:
                await ocr_recognized_queue.close()

        async def assemble_and_publish_mobile_ocr() -> None:
            loop = asyncio.get_running_loop()
            try:
                while True:
                    envelope = await ocr_recognized_queue.get()
                    if envelope is None:
                        break
                    runs: tuple[Any, ...] = ()
                    if envelope.payload is not None:
                        started = loop.time()
                        runs = await checked_ocr_stage(
                            "assemble",
                            envelope.work,
                            run_profiled_executor(
                                ocr_assemble_executor,
                                lambda recognized=envelope.payload: (
                                    staged_engine.assemble_ocr_batch(
                                        recognized,
                                        model_preset="mobile",
                                    )
                                ),
                                profiler=pipeline_profiler,
                                name="ocr.assemble",
                                args={
                                    "batch_id": envelope.work.batch_id,
                                    "frames": len(envelope.work.missing),
                                },
                            ),
                        )
                        _log_ocr_stage(
                            "assemble",
                            envelope.work,
                            loop.time() - started,
                        )
                    await _publish_mobile_ocr_batch(
                        envelope.work,
                        runs=runs,
                        restored=restored,
                        checkpoint_writer=writer,
                        detect_scene_details=detect_scene_details,
                        stream_id=stream_id,
                        frames=frames,
                        output_queue=primary_queue,
                        configured_batch_size=mobile_ocr_batch_size,
                    )
                unexpected = set(restored) - sampled_indices
                if unexpected:
                    raise RuntimeError(
                        "checkpoint contains frames absent from the sampled video: "
                        f"{sorted(unexpected)[:5]}"
                    )
            finally:
                await primary_queue.close()
                await writer.queue.close()

        async def prepare() -> None:
            executor = ThreadPoolExecutor(
                max_workers=1,
                thread_name_prefix="kronos-frame-prepare",
            )
            try:
                while True:
                    primary = await primary_queue.get()
                    if primary is None:
                        return
                    frame = primary.metadata
                    scene = getattr(frame.detection, "scene", None)
                    cost_payload = None
                    skill_payload = None
                    timer_write = None
                    frame_brightness = None
                    if scene in {"character_select", "result"}:
                        prepare_tracker.reset_scene_epoch()
                    if scene == "raid":
                        (
                            cost_payload,
                            skill_payload,
                            timer_write,
                            frame_brightness,
                        ) = (
                            await run_profiled_executor(
                                executor,
                                lambda frame=frame, image=primary.image: (
                                    _prepare_frame_model_work(
                                        frame,
                                        image,
                                        preparation_engine,
                                        prepare_tracker,
                                        arena_frames,
                                    )
                                ),
                                profiler=pipeline_profiler,
                                name="frame.prepare_crops",
                                args={
                                    "frame_index": frame.frame_index,
                                    "scene": scene,
                                },
                            )
                        )
                    if timer_write is not None:
                        await timer_writer.queue.put(timer_write)
                    await cost_input.put(_CostFrameWork(frame.key, cost_payload))
                    await skill_input.put(
                        _SkillFrameWork(frame.key, skill_payload)
                    )
                    await plan_queue.put(
                        _FramePlan(
                            frame,
                            primary.image,
                            primary.lease,
                            frame_brightness,
                        )
                    )
            finally:
                await cost_input.close()
                await skill_input.close()
                await plan_queue.close()
                await timer_writer.queue.close()
                executor.shutdown(wait=True, cancel_futures=False)

        async def reduce_complete_frames() -> None:
            nonlocal skill_count
            while True:
                complete = await complete_queue.get()
                if complete is None:
                    return
                try:
                    frame = complete.plan.metadata
                    cost_by_key = (
                        {frame.key: complete.cost.value}
                        if complete.cost.candidate
                        else {}
                    )
                    skills_by_key = (
                        {frame.key: complete.skills.value}
                        if complete.skills.candidate
                        else {}
                    )
                    with profile_span(
                        pipeline_profiler,
                        "service",
                        "frame.ordered_reduce",
                        {"frame_index": frame.frame_index},
                    ):
                        frame_observations, count = await asyncio.to_thread(
                            _ordered_reduce,
                            [frame],
                            video_path=None,
                            video_source=None,
                            engine=preparation_engine,
                            tracker=reduce_tracker,
                            cost_by_key=cost_by_key,
                            skills_by_key=skills_by_key,
                            server_character_runs={},
                            server_timer_lines={},
                            persist=None,
                            materialized_images={
                                frame.frame_index: complete.plan.image
                            },
                            frame_brightness_by_key={
                                frame.key: complete.plan.frame_brightness
                            },
                            capture=reduced_by_key,
                        )
                    observations.extend(frame_observations)
                    skill_count += count
                finally:
                    # This is the terminal owner of the sampled raw frame.
                    if complete.plan.lease is not None:
                        complete.plan.lease.release()
                    del complete

        try:
            await run_pipeline_tasks(
                decode(),
                collect_mobile_ocr_batches(),
                prepare_ocr_batches(),
                infer_ocr_detections(),
                postprocess_ocr_detections(),
                classify_ocr_crops(),
                recognize_ocr_crops(),
                assemble_and_publish_mobile_ocr(),
                prepare(),
                _run_cost_node(
                    cost_input,
                    cost_output,
                    raid_tracker.cost_classifier,
                    profiler=pipeline_profiler,
                ),
                _run_skill_yolo_node(
                    skill_input,
                    skill_envelopes,
                    raid_tracker.skill_analyzer,
                    profiler=pipeline_profiler,
                ),
                _run_skill_arcface_node(
                    skill_envelopes,
                    skill_output,
                    raid_tracker.skill_analyzer,
                    profiler=pipeline_profiler,
                ),
                _run_frame_join_node(
                    plan_queue,
                    cost_output,
                    skill_output,
                    complete_queue,
                ),
                reduce_complete_frames(),
                writer.run(),
                timer_writer.run(),
            )
        finally:
            await detector_owner.close()
            await classification_owner.close()
            await recognition_owner.close()
            ocr_prepare_executor.shutdown(wait=True, cancel_futures=False)
            ocr_postprocess_executor.shutdown(wait=True, cancel_futures=False)
            ocr_assemble_executor.shutdown(wait=True, cancel_futures=False)

    try:
        asyncio.run(run_pass())
    finally:
        unload = getattr(engine, "unload", None)
        if callable(unload):
            logger.info("Unloading mobile OCR preset on orchestration thread")
            unload()
            logger.info("Unloaded mobile OCR preset")
    previous_scene: str | None = None
    from .cli import format_scene_detection_reason, summarize_combined_text

    for frame in frames:
        assert frame.dump is not None
        scene = getattr(frame.detection, "scene", None)
        if scene != previous_scene:
            logger.info(
                "Scene changed at frame=%d time_ms=%d from=%s to=%s because %s text_excerpt=%r",
                frame.frame_index,
                frame.video_time_ms,
                previous_scene or "none",
                scene or "none",
                format_scene_detection_reason(frame.detection),
                summarize_combined_text(frame.dump.combined_text),
            )
            previous_scene = scene
        logger.debug(
            "Frame timing frame=%d time_ms=%d scene=%s status=mobile_evidence "
            "ocr_ms=deferred scene_detection_ms=deferred scene_processing_ms=deferred total_ms=deferred",
            frame.frame_index,
            frame.video_time_ms,
            scene or "none",
        )
    return frames, decoded_count, observations, reduced_by_key, skill_count


def _frame_from_record(stream_id: str, record: dict[str, Any]) -> _Frame:
    frame_index = int(record["frame_index"])
    return _Frame(
        key=MessageKey(stream_id, frame_index),
        frame_index=frame_index,
        video_time_ms=int(record["video_time_ms"]),
        image_name=str(record["image_name"]),
        dump=_dump_from_payload(record["dump"]),
        detection=_namespace(record["scene_detection"]),
        ocr_provenance=dict(record.get("ocr_provenance") or {}),
    )


def _make_mobile_ocr_batch(
    batch_id: int,
    frames: list[_DecodedFrame],
    restored: dict[int, dict[str, Any]],
) -> _MobileOCRBatch:
    return _MobileOCRBatch(
        batch_id=batch_id,
        frames=tuple(frames),
        missing=tuple(
            decoded
            for decoded in frames
            if decoded.source.frame_index not in restored
        ),
    )


def _log_ocr_stage(
    stage: str,
    work: _MobileOCRBatch,
    seconds: float,
) -> None:
    logger.debug(
        "OCR pipeline stage batch_id=%d stage=%s frames=%d inferred_frames=%d "
        "wall_ms=%.3f",
        work.batch_id,
        stage,
        len(work.frames),
        len(work.missing),
        seconds * 1000.0,
    )


def _release_torch_cuda_cache(stage: str) -> None:
    """Release unused PyTorch CUDA blocks between independently-owned phases."""
    try:
        import torch

        if not torch.cuda.is_available():
            return
        allocated_before = int(torch.cuda.memory_allocated())
        reserved_before = int(torch.cuda.memory_reserved())
        torch.cuda.synchronize()
        gc.collect()
        torch.cuda.empty_cache()
        allocated_after = int(torch.cuda.memory_allocated())
        reserved_after = int(torch.cuda.memory_reserved())
        logger.info(
            "Released PyTorch CUDA cache stage=%s "
            "allocated_before_mb=%.1f allocated_after_mb=%.1f "
            "reserved_before_mb=%.1f reserved_after_mb=%.1f",
            stage,
            allocated_before / (1024 * 1024),
            allocated_after / (1024 * 1024),
            reserved_before / (1024 * 1024),
            reserved_after / (1024 * 1024),
        )
    except Exception as exc:
        logger.warning(
            "Unable to release PyTorch CUDA cache stage=%s: %s",
            stage,
            exc,
        )


def _materialize_and_postprocess_detection_batch(
    engine: Any,
    detected: Any,
    decoded_frames: tuple[_DecodedFrame, ...],
) -> Any:
    """Cross sampled frames to CPU only after detector inference completed."""
    materialize = getattr(engine, "materialize_detection_batch", None)
    if callable(materialize):
        images = []
        for decoded in decoded_frames:
            if decoded.image is None:
                decoded.image = decoded.source.materialize_image()
            images.append(decoded.image)
        materialize(detected.prepared, images, model_preset="mobile")
    return engine.postprocess_detection_batch(
        detected,
        model_preset="mobile",
    )


def _detector_input(decoded: _DecodedFrame) -> Any:
    """Prefer a tensor-resident detector input and cache CPU fallbacks."""
    if decoded.image is not None:
        return decoded.image
    factory = getattr(decoded.source, "detector_input", None)
    value = (
        factory()
        if callable(factory)
        else decoded.source.materialize_image()
    )
    from .ocr_engine import OCRFrameTensor

    if not isinstance(value, OCRFrameTensor):
        decoded.image = value
    return value


def _recognition_bucket_width(content_width: int) -> int:
    for bucket_width in OCR_RECOGNITION_BUCKET_WIDTHS:
        if content_width <= bucket_width:
            return bucket_width
    return OCR_RECOGNITION_BUCKET_WIDTHS[-1]


def _recognition_crop_is_overwide(crop: OCRRecognitionCrop) -> bool:
    """Reject boxes wider than three quarters of their normalized source."""

    if crop.source_width is None or crop.pixel_width is None:
        return False
    return crop.pixel_width > crop.source_width * OCR_RECOGNITION_MAX_SOURCE_WIDTH_RATIO


def _recognition_bucket_limits(maximum_batch: int) -> dict[int, int]:
    """Scale the measured width/pixel budget to the configured TRT maximum."""

    if maximum_batch <= 0:
        raise ValueError("OCR recognition batch size must be positive")
    if maximum_batch >= 64:
        requested = (64, 64, 64, 64, 64, 48, 32, 24, 16)
    elif maximum_batch >= 32:
        requested = (32, 32, 32, 32, 32, 32, 24, 16, 8)
    else:
        requested = (16, 16, 16, 16, 16, 16, 12, 8, 4)
    return {
        width: min(maximum_batch, limit)
        for width, limit in zip(
            OCR_RECOGNITION_BUCKET_WIDTHS,
            requested,
            strict=True,
        )
    }


async def _publish_mobile_ocr_batch(
    work: _MobileOCRBatch,
    *,
    runs: tuple[Any, ...],
    restored: dict[int, dict[str, Any]],
    checkpoint_writer: AsyncCheckpointWriter,
    detect_scene_details: Any,
    stream_id: str,
    frames: list[_Frame],
    output_queue: BoundedCloseableQueue[_PrimaryFrame],
    configured_batch_size: int,
) -> None:
    if len(runs) != len(work.missing):
        raise ValueError("mobile OCR pipeline returned a different result count")
    inferred_by_index = {
        decoded.source.frame_index: run
        for decoded, run in zip(work.missing, runs, strict=True)
    }

    for decoded in work.frames:
        source = decoded.source
        if decoded.image is None:
            # Checkpoint-restored frames skip detector work but downstream scene
            # processing still needs BGR. This is intentionally after the
            # primary detector boundary.
            decoded.image = await asyncio.to_thread(source.materialize_image)
        record = restored.get(source.frame_index)
        if record is None:
            run = inferred_by_index[source.frame_index]
            detection = detect_scene_details(run.dump)
            record = {
                "frame_index": source.frame_index,
                "video_time_ms": source.video_time_ms,
                "image_name": source.image_name,
                "dump": _dump_payload(run.dump),
                "scene_detection": _object_payload(detection),
                "ocr_provenance": {
                    "backend": "rapidocr",
                    "preset": "mobile",
                    "pass": "primary",
                    "selection_reason": "all_sampled_frames",
                    "configured_batch_size": configured_batch_size,
                    "actual_batch_size": len(work.missing),
                    "pipeline": "staged_components",
                    "batch_id": work.batch_id,
                },
            }
            await checkpoint_writer.queue.put(record)
            restored[source.frame_index] = record
        elif (
            int(record["video_time_ms"]) != source.video_time_ms
            or str(record["image_name"]) != source.image_name
        ):
            raise ValueError(
                f"checkpoint frame metadata mismatch at frame={source.frame_index}"
            )
        frame = _frame_from_record(stream_id, record)
        frames.append(frame)
        await output_queue.put(
            _PrimaryFrame(frame, decoded.image, decoded.lease)
        )


def _cost_owner_factory(layer: Any):
    from .battle_cost_recognition import BattleCostModelLayer

    if isinstance(layer, BattleCostModelLayer):
        config = layer.config
        return lambda: BattleCostModelLayer(config)
    return lambda: layer


def _skill_yolo_owner_factory(analyzer: Any):
    from .inference_layers import YOLOModelLayer
    from .raid_skills import RaidSkillAnalyzer

    if not isinstance(analyzer, RaidSkillAnalyzer):
        return lambda: analyzer
    detector_config = analyzer.detector.config
    config = analyzer.config
    original_skill_layer = analyzer.skill_layer
    original_recognizer = analyzer.recognizer

    return lambda: RaidSkillAnalyzer(
        YOLOModelLayer(detector_config),
        original_skill_layer,
        original_recognizer,
        config,
    )


def _skill_arcface_owner_factory(analyzer: Any):
    from .inference_layers import SkillArcFaceLayer
    from .raid_skills import RaidSkillAnalyzer
    from .skill_recognition import SkillRecognizer

    if not isinstance(analyzer, RaidSkillAnalyzer):
        return lambda: analyzer
    skill_config = analyzer.skill_layer.config
    recognizer_index = analyzer.recognizer.index
    recognizer_config = analyzer.recognizer.config
    config = analyzer.config
    original_detector = analyzer.detector

    def create() -> RaidSkillAnalyzer:
        skill_layer = SkillArcFaceLayer(skill_config)
        recognizer = SkillRecognizer(
            skill_layer,
            recognizer_index,
            recognizer_config,
        )
        return RaidSkillAnalyzer(
            original_detector,
            skill_layer,
            recognizer,
            config,
        )

    return create


async def _run_cost_node(
    input_queue: BoundedCloseableQueue[_CostFrameWork],
    output_queue: BoundedCloseableQueue[_ModelResult],
    layer: Any,
    *,
    profiler: PipelineProfiler | None = None,
) -> None:
    owner = _SingleOwnerModelExecutor(
        name="kronos-cost-model",
        factory=_cost_owner_factory(layer),
        profiler=profiler,
    )
    batch: list[_CostFrameWork] = []

    async def flush(items: list[_CostFrameWork]) -> None:
        candidates = [item for item in items if item.payload is not None]
        values_by_key: dict[MessageKey, Any] = {}
        if candidates:
            if layer is None:
                raise AssertionError("cost work produced without a classifier")

            def predict(owner_layer: Any) -> list[Any]:
                images = [item.payload[0] for item in candidates]
                colors = [item.payload[1] for item in candidates]
                return list(owner_layer.predict_batch(images, colors))

            values = await owner.call(
                predict,
                profile_name="cost.infer",
                profile_args={
                    "frames": len(items),
                    "candidates": len(candidates),
                },
            )
            if len(values) != len(candidates):
                raise ValueError("cost batch returned a different result count")
            values_by_key = {
                item.key: value
                for item, value in zip(candidates, values, strict=True)
            }
        for item in items:
            await output_queue.put(
                _ModelResult(
                    item.key,
                    values_by_key.get(item.key),
                    item.payload is not None,
                )
            )

    try:
        while True:
            item = await input_queue.get()
            if item is None:
                if batch:
                    await flush(batch)
                return
            batch.append(item)
            if len(batch) == COST_BATCH_SIZE:
                await flush(batch)
                batch = []
    finally:
        await output_queue.close()
        await owner.close()


async def _run_skill_yolo_node(
    input_queue: BoundedCloseableQueue[_SkillFrameWork],
    output_queue: BoundedCloseableQueue[_SkillDetectionEnvelope],
    analyzer: Any,
    *,
    profiler: PipelineProfiler | None = None,
) -> None:
    owner = _SingleOwnerModelExecutor(
        name="kronos-skill-yolo",
        factory=_skill_yolo_owner_factory(analyzer),
        profiler=profiler,
    )
    batch: list[_SkillFrameWork] = []

    async def flush(items: list[_SkillFrameWork]) -> None:
        candidates = [item for item in items if item.payload is not None]
        detected_by_key: dict[MessageKey, Any] = {}
        if candidates:
            if analyzer is None:
                raise AssertionError("skill work produced without an analyzer")
            values = await owner.call(
                lambda owner_analyzer: owner_analyzer.detect_prepared_frames(
                    [item.payload for item in candidates]
                ),
                profile_name="skill.yolo",
                profile_args={
                    "frames": len(items),
                    "candidates": len(candidates),
                },
            )
            if len(values) != len(candidates):
                raise ValueError("skill YOLO batch returned a different result count")
            detected_by_key = {
                item.key: value
                for item, value in zip(candidates, values, strict=True)
            }
        await output_queue.put(
            _SkillDetectionEnvelope(
                tuple(
                    (item, detected_by_key.get(item.key))
                    for item in items
                )
            )
        )

    try:
        while True:
            item = await input_queue.get()
            if item is None:
                if batch:
                    await flush(batch)
                return
            batch.append(item)
            if len(batch) == SKILL_YOLO_BATCH_SIZE:
                await flush(batch)
                batch = []
    finally:
        await output_queue.close()
        await owner.close()


async def _run_skill_arcface_node(
    input_queue: BoundedCloseableQueue[_SkillDetectionEnvelope],
    output_queue: BoundedCloseableQueue[_ModelResult],
    analyzer: Any,
    *,
    profiler: PipelineProfiler | None = None,
) -> None:
    owner = _SingleOwnerModelExecutor(
        name="kronos-skill-arcface",
        factory=_skill_arcface_owner_factory(analyzer),
        profiler=profiler,
    )
    try:
        while True:
            envelope = await input_queue.get()
            if envelope is None:
                return
            candidates = [
                (item, detected)
                for item, detected in envelope.items
                if detected is not None
            ]
            values_by_key: dict[MessageKey, Any] = {}
            if candidates:
                if analyzer is None:
                    raise AssertionError("skill work produced without an analyzer")
                values = await owner.call(
                    lambda owner_analyzer: owner_analyzer.recognize_detected_frames(
                        [detected for _, detected in candidates],
                        card_batch_size=SKILL_ARCFACE_BATCH_SIZE,
                    ),
                    profile_name="skill.arcface",
                    profile_args={
                        "frames": len(envelope.items),
                        "candidates": len(candidates),
                    },
                )
                if len(values) != len(candidates):
                    raise ValueError(
                        "skill ArcFace batch returned a different result count"
                    )
                values_by_key = {
                    item.key: value
                    for (item, _), value in zip(candidates, values, strict=True)
                }
            for item, detected in envelope.items:
                await output_queue.put(
                    _ModelResult(
                        item.key,
                        values_by_key.get(item.key, ()),
                        detected is not None,
                    )
                )
    finally:
        await output_queue.close()
        await owner.close()


async def _run_frame_join_node(
    plan_queue: BoundedCloseableQueue[_FramePlan],
    cost_queue: BoundedCloseableQueue[_ModelResult],
    skill_queue: BoundedCloseableQueue[_ModelResult],
    output_queue: BoundedCloseableQueue[_CompleteFrame],
) -> None:
    queues = {
        "plan": plan_queue,
        "cost": cost_queue,
        "skill": skill_queue,
    }
    open_inputs = set(queues)
    getters: dict[str, asyncio.Task[Any]] = {}
    plans: dict[MessageKey, _FramePlan] = {}
    costs: dict[MessageKey, _ModelResult] = {}
    skills: dict[MessageKey, _ModelResult] = {}
    order: deque[MessageKey] = deque()
    seen_plans: set[MessageKey] = set()
    seen_costs: set[MessageKey] = set()
    seen_skills: set[MessageKey] = set()
    last_plan_key: MessageKey | None = None

    try:
        while open_inputs or order or costs or skills:
            if (
                "plan" in open_inputs
                and "plan" not in getters
                and len(order) < FRAME_PLAN_QUEUE_SIZE
            ):
                getters["plan"] = asyncio.create_task(plan_queue.get())
            for name in ("cost", "skill"):
                if name in open_inputs and name not in getters:
                    getters[name] = asyncio.create_task(queues[name].get())
            if not getters:
                break
            done, _ = await asyncio.wait(
                getters.values(),
                return_when=asyncio.FIRST_COMPLETED,
            )
            completed_names = sorted(
                name for name, task in getters.items() if task in done
            )
            for name in completed_names:
                item = getters.pop(name).result()
                if item is None:
                    open_inputs.remove(name)
                    continue
                if name == "plan":
                    assert isinstance(item, _FramePlan)
                    key = item.metadata.key
                    if key in seen_plans:
                        raise ValueError(f"duplicate frame plan key: {key}")
                    if last_plan_key is not None and key <= last_plan_key:
                        raise ValueError("frame plans must be strictly ordered")
                    last_plan_key = key
                    seen_plans.add(key)
                    plans[key] = item
                    order.append(key)
                else:
                    assert isinstance(item, _ModelResult)
                    target = costs if name == "cost" else skills
                    seen_results = seen_costs if name == "cost" else seen_skills
                    if item.key in seen_results:
                        raise ValueError(f"duplicate {name} result key: {item.key}")
                    seen_results.add(item.key)
                    target[item.key] = item

            while order and order[0] in costs and order[0] in skills:
                key = order.popleft()
                await output_queue.put(
                    _CompleteFrame(
                        plan=plans.pop(key),
                        cost=costs.pop(key),
                        skills=skills.pop(key),
                    )
                )

        if order:
            raise RuntimeError(
                f"result streams closed with {len(order)} incomplete frames"
            )
        orphaned = (set(costs) | set(skills)) - seen_plans
        if orphaned:
            raise KeyError(f"model results have no frame plan: {orphaned}")
    finally:
        for task in getters.values():
            task.cancel()
        if getters:
            await asyncio.gather(*getters.values(), return_exceptions=True)
        await output_queue.close()


def _prepare_frame_model_work(
    frame: _Frame,
    image: Any,
    engine: Any,
    tracker: RaidTracker,
    arena_frames: set[int],
) -> tuple[Any | None, Any | None, TimerCropWrite | None, float]:
    assert frame.dump is not None
    # The tracker owns the profiler handle so this lane and the ordered-reduce
    # lane report under distinct categories without another parameter.
    profiler = tracker.profiler
    category = tracker.profile_category
    with profile_span(profiler, category, "work.extract"):
        raid = tracker.extract(
            frame.dump,
            image,
            engine,
            frame_index=frame.frame_index,
            video_time_ms=frame.video_time_ms,
            cost_decision=None,
            skill_detections=(),
        )
    timer_diagnostic = tracker.last_field_diagnostics.get("timer", {})
    primary_issue = (timer_diagnostic.get("primary") or {}).get("issue")
    timer_write: TimerCropWrite | None = None
    with profile_span(profiler, category, "work.timer_crop"):
        timer_write = _prepare_timer_crop_write(
            frame,
            image,
            tracker,
            arena_frames,
            primary_issue=primary_issue,
        )
    with profile_span(profiler, category, "work.cost_crop"):
        prepared_cost = tracker.prepared_cost_classifier_input(image)
        if prepared_cost is not None:
            crop, color_state = prepared_cost
            prepared_cost = (crop.copy(), color_state)
    with profile_span(profiler, category, "work.skill_roi"):
        prepared_skill = tracker.prepared_skill_frame_input(image)
    if prepared_skill is not None:
        skill_image, roi = prepared_skill
        if tracker.skill_analyzer is None:
            raise AssertionError("skill ROI produced without an analyzer")
        with profile_span(profiler, category, "work.skill_prepare_frame"):
            prepared_skill = tracker.skill_analyzer.prepare_frame(
                skill_image,
                roi,
                frame_index=frame.frame_index,
                video_time_ms=frame.video_time_ms,
            )
    if raid.frame_brightness is None:
        raise RuntimeError("Raid preparation did not produce frame brightness")
    return prepared_cost, prepared_skill, timer_write, raid.frame_brightness


def _prepare_timer_crop_write(
    frame: _Frame,
    image: Any,
    tracker: RaidTracker,
    arena_frames: set[int],
    *,
    primary_issue: str | None,
) -> TimerCropWrite | None:
    """Cut the timer-anomaly arena crop, extracted only so it can be spanned."""

    assert frame.dump is not None
    timer_write: TimerCropWrite | None = None
    if frame.frame_index not in arena_frames and primary_issue is not None:
        line = find_timer_line(frame.dump.lines)
        if line is not None and line.box:
            left, top, right, bottom = bounds_from_box(line.box)
        elif tracker.timer_tracker.avg_box is not None:
            box = tracker.timer_tracker.avg_box
            left, top, right, bottom = box.left, box.top, box.right, box.bottom
        else:
            left = top = right = bottom = 0
        if right > left and bottom > top:
            crop = image[
                max(0, int(top)) : min(image.shape[0], int(bottom) + 1),
                max(0, int(left)) : min(image.shape[1], int(right) + 1),
            ]
            if crop.size:
                timer_write = TimerCropWrite(
                    stream_id=frame.key.stream_id,
                    frame_index=frame.frame_index,
                    crop=crop.copy(),
                    candidate_reason=f"local_timer_anomaly:{primary_issue}",
                )
                arena_frames.add(frame.frame_index)
    return timer_write


def _ordered_reduce(
    frames: list[_Frame],
    *,
    video_path: Path,
    video_source: Any,
    engine: Any,
    tracker: RaidTracker,
    cost_by_key: dict[MessageKey, Any],
    skills_by_key: dict[MessageKey, Any],
    server_character_runs: dict[MessageKey, Any],
    server_character_results: dict[MessageKey, Any] | None = None,
    server_timer_lines: dict[MessageKey, OCRLine],
    persist: Any | None,
    materialized_images: dict[int, Any] | None = None,
    frame_brightness_by_key: dict[MessageKey, float | None] | None = None,
    capture: dict[MessageKey, _ReducedEvidence] | None = None,
) -> tuple[list[SceneObservation], int]:
    from .video import build_scene_observation, build_video_analysis_event

    observations: list[SceneObservation] = []
    server_character_results = server_character_results or {}
    skill_count = 0
    if materialized_images is None:
        raise ValueError("ordered reduction requires bounded in-flight frame pixels")
    replayed = (
        (frame, materialized_images.get(frame.frame_index))
        for frame in sorted(frames, key=lambda item: item.key)
    )
    for frame, image in replayed:
        assert frame.dump is not None
        scene = getattr(frame.detection, "scene", None)
        dump = frame.dump
        model_preset = None
        server_character = server_character_runs.get(frame.key)
        if scene == "character_select" and server_character is not None:
            dump = server_character.dump
            model_preset = "server"
        server_timer = server_timer_lines.get(frame.key)
        if scene == "raid" and server_timer is not None:
            dump = _replace_timer_line(dump, server_timer)
        diagnostics: dict[str, Any] = {}
        if scene is None:
            observation = None
        elif scene == "character_select" and server_character is None:
            observation = SceneObservation(
                frame_index=frame.frame_index,
                video_time_ms=frame.video_time_ms,
                scene="character_select",
                students=[],
            )
        elif scene == "character_select":
            students, star_results = server_character_results[frame.key]
            observation = SceneObservation(
                frame_index=frame.frame_index,
                video_time_ms=frame.video_time_ms,
                scene="character_select",
                students=students,
            )
            from .analysis_diagnostics import build_character_select_diagnostics

            diagnostics.update(
                build_character_select_diagnostics(
                    dump, star_results=star_results
                )
            )
        else:
            if image is None:
                raise RuntimeError(
                    f"ordered reduction is missing frame pixels for {frame.key}"
                )
            observation = build_scene_observation(
                frame_index=frame.frame_index,
                video_time_ms=frame.video_time_ms,
                dump=dump,
                image_array=image,
                engine=engine,
                image_stem=Path(frame.image_name).stem,
                detected_scene=scene,
                raid_tracker=tracker,
                model_preset=model_preset,
                diagnostic_sink=diagnostics,
                cost_decision=cost_by_key.get(frame.key),
                skill_detections=skills_by_key.get(frame.key, ()),
                frame_brightness=(
                    frame_brightness_by_key.get(frame.key)
                    if frame_brightness_by_key is not None
                    else None
                ),
                precomputed_inference=True,
            )
        if scene == "raid":
            diagnostics["inference_provenance"] = {
                "battle_cost": {
                    "candidate": frame.key in cost_by_key,
                    "candidate_reason": "ordered_cost_badge_geometry",
                    "selection_reason": (
                        "offline_microbatch_candidate"
                        if frame.key in cost_by_key
                        else "no_valid_cost_badge_roi"
                    ),
                },
                "skill_yolo_arcface": {
                    "candidate": frame.key in skills_by_key,
                    "candidate_reason": "named_anchor_raid_skill_roi",
                    "selection_reason": (
                        "offline_cross_frame_microbatch"
                        if frame.key in skills_by_key
                        else "named_anchor_roi_unresolved"
                    ),
                },
                "server_timer": {
                    "candidate": server_timer is not None,
                    "candidate_reason": (
                        "tier1_provisional_timer_resolution"
                        if server_timer is not None
                        else "not_tier1_or_no_preserved_crop"
                    ),
                },
            }
        if observation is not None:
            observations.append(observation)
        detections = (
            tracker.last_frame_detections
            if observation is not None and observation.scene == "raid"
            else ()
        )
        skill_count += len(detections)
        if capture is not None:
            capture[frame.key] = _ReducedEvidence(
                observation=observation,
                dump=dump,
                diagnostics=diagnostics,
                detections=tuple(detections),
            )
        if persist is not None:
            payload = (
                build_video_analysis_event(
                    observation=observation,
                    combined_text=dump.combined_text,
                ).scene_payload
                if observation is not None
                else None
            )
            if payload is not None and observation is not None and observation.scene == "raid":
                payload = dict(payload)
                payload.pop("skills", None)
            detection_payload = _object_payload(frame.detection)
            detection_payload["ocr_provenance"] = {
                **(frame.ocr_provenance or {}),
                "primary_preset": "mobile",
                "server_selected": bool(server_character or server_timer),
                "server_selection_reason": (
                    "mobile_positive_character_select"
                    if server_character
                    else "tier1_provisional_timer_resolution"
                    if server_timer
                    else None
                ),
            }
            persist.append_event(
                frame_index=frame.frame_index,
                video_time_ms=frame.video_time_ms,
                image_name=frame.image_name,
                scene=observation.scene if observation is not None else None,
                scene_detection=detection_payload,
                combined_text=dump.combined_text,
                scene_payload=payload,
                ocr_lines=dump.lines,
                scene_diagnostics=diagnostics or None,
                detections=detections,
                frame_brightness=(
                    observation.raid.frame_brightness
                    if observation is not None and observation.raid is not None
                    else None
                ),
                brightness_state=(
                    observation.raid.brightness_state
                    if observation is not None and observation.raid is not None
                    else None
                ),
                brightness_darkened_triggered=bool(
                    observation
                    and observation.raid
                    and observation.raid.brightness_darkened_triggered
                ),
                brightness_recovery_triggered=bool(
                    observation
                    and observation.raid
                    and observation.raid.brightness_recovery_triggered
                ),
            )
    return observations, skill_count


async def _run_async_selective_server_pass(
    *,
    engine: Any,
    timer_requests: tuple[tuple[MessageKey, int, str], ...],
    timer_arena: TimerCropArena,
    character_select_keys: list[MessageKey],
    frames: list[_Frame],
    video_path: Path,
    video_source: Any,
    process_character_select: Any,
    pipeline_profiler: PipelineProfiler | None = None,
) -> ServerPassResult:
    """Bounded server timer/character pass with one server-preset owner."""

    replay_queue = BoundedCloseableQueue[_ServerReplayFrame](
        2, name="server_replay", profiler=pipeline_profiler
    )
    character_keys = tuple(sorted(set(character_select_keys)))
    metadata_by_index = {frame.frame_index: frame for frame in frames}
    timer_lines: dict[MessageKey, OCRLine] = {}
    character_runs: dict[MessageKey, Any] = {}
    character_results: dict[MessageKey, Any] = {}

    async def replay_selected_frames() -> None:
        wanted_keys = iter(character_keys)
        wanted = next(wanted_keys, None)
        if wanted is None:
            await replay_queue.close()
            return
        reader = _AsyncVideoReader(
            video_source,
            video_path,
            profiler=pipeline_profiler,
        )
        try:
            while wanted is not None:
                source = await reader.next()
                if source is None:
                    raise RuntimeError(
                        f"video replay ended before server frame {wanted}"
                    )
                if source.frame_index < wanted.frame_index:
                    continue
                if source.frame_index > wanted.frame_index:
                    raise RuntimeError(
                        f"video replay is missing sampled frame {wanted.frame_index}"
                    )
                metadata = metadata_by_index.get(wanted.frame_index)
                if metadata is None or metadata.key != wanted:
                    raise KeyError(f"server replay requested unknown frame {wanted}")
                if (
                    source.video_time_ms != metadata.video_time_ms
                    or source.image_name != metadata.image_name
                ):
                    raise ValueError(
                        f"video replay metadata mismatch at frame {wanted.frame_index}"
                    )
                image = await reader.materialize(source)
                await replay_queue.put(_ServerReplayFrame(wanted, image))
                wanted = next(wanted_keys, None)
        finally:
            await reader.close()
            await replay_queue.close()

    async def server_owner() -> None:
        executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="kronos-server-ocr",
        )
        try:
            for start in range(0, len(timer_requests), 16):
                request_batch = timer_requests[start : start + 16]

                def recognize_timer_batch() -> list[OCRLine]:
                    crops = [
                        timer_arena.read(record_id)
                        for _, record_id, _ in request_batch
                    ]
                    return list(
                        engine.recognize_crops(
                            crops,
                            profile="digits",
                            model_preset="server",
                        )
                    )

                lines = await run_profiled_executor(
                    executor,
                    recognize_timer_batch,
                    profiler=pipeline_profiler,
                    name="server.timer_recognition",
                    args={"crops": len(request_batch)},
                )
                if len(lines) != len(request_batch):
                    raise ValueError(
                        "server timer recognizer returned a different result count"
                    )
                timer_lines.update(
                    {
                        key: line
                        for (key, _, _), line in zip(
                            request_batch,
                            lines,
                            strict=True,
                        )
                    }
                )

            while True:
                replayed = await replay_queue.get()
                if replayed is None:
                    return

                def process_character() -> tuple[Any, Any]:
                    run = engine.run(
                        replayed.image,
                        (
                            f"{replayed.key.stream_id}.frame_"
                            f"{replayed.key.frame_index:06d}.png"
                        ),
                        model_preset="server",
                    )
                    result = process_character_select(
                        replayed.key,
                        replayed.image,
                        run,
                    )
                    # OCRRun's visualization callback closes over RapidOCR's
                    # full result, which includes the source frame and large
                    # intermediate arrays. Only the dump is staged.
                    compact_run = _CompactOCRRun(run.dump)
                    del run
                    return compact_run, result

                run, result = await run_profiled_executor(
                    executor,
                    process_character,
                    profiler=pipeline_profiler,
                    name="server.character_frame",
                    args={"frame_index": replayed.key.frame_index},
                )
                character_runs[replayed.key] = run
                character_results[replayed.key] = result
                del replayed
        finally:
            executor.shutdown(wait=True, cancel_futures=False)

    await run_pipeline_tasks(replay_selected_frames(), server_owner())
    return ServerPassResult(
        timer_lines=timer_lines,
        character_select_runs=character_runs,
        character_select_results=character_results,
        timer_selection_reasons={
            key: reason for key, _, reason in timer_requests
        },
        character_select_selection_reasons={
            key: "mobile_positive_character_select"
            for key in character_keys
        },
    )


def _server_character_select_processor(engine: Any):
    from .character_select import extract_students
    from .config import CHARACTER_SELECT_CONFIG

    def process(key: MessageKey, image: Any, run: Any):
        return extract_students(
            dump=run.dump,
            image_array=image,
            image_stem=f"{key.stream_id}.frame_{key.frame_index:06d}",
            output_dir=None,
            engine=engine,
            config=CHARACTER_SELECT_CONFIG,
            model_preset="server",
        )

    return process


def _apply_server_character_evidence(
    observations: list[SceneObservation],
    reduced_by_key: dict[MessageKey, _ReducedEvidence],
    server_runs: dict[MessageKey, Any],
    server_results: dict[MessageKey, Any],
) -> list[SceneObservation]:
    from .analysis_diagnostics import build_character_select_diagnostics

    by_frame = {observation.frame_index: observation for observation in observations}
    for key, run in server_runs.items():
        students, star_results = server_results[key]
        observation = SceneObservation(
            frame_index=key.frame_index,
            video_time_ms=reduced_by_key[key].observation.video_time_ms
            if reduced_by_key[key].observation is not None
            else 0,
            scene="character_select",
            students=students,
        )
        diagnostics = build_character_select_diagnostics(
            run.dump,
            star_results=star_results,
        )
        current = reduced_by_key[key]
        reduced_by_key[key] = _ReducedEvidence(
            observation=observation,
            dump=run.dump,
            diagnostics=diagnostics,
            detections=current.detections,
        )
        by_frame[key.frame_index] = observation
    return [by_frame[index] for index in sorted(by_frame)]


def _persist_reduced_evidence(
    frames: list[_Frame],
    *,
    observations: list[SceneObservation],
    reduced_by_key: dict[MessageKey, _ReducedEvidence],
    server_character_runs: dict[MessageKey, Any],
    server_timer_lines: dict[MessageKey, OCRLine],
    persist: Any,
) -> None:
    from .video import build_video_analysis_event

    observation_by_frame = {
        observation.frame_index: observation for observation in observations
    }
    for frame in sorted(frames, key=lambda item: item.key):
        reduced = reduced_by_key[frame.key]
        observation = observation_by_frame.get(frame.frame_index)
        dump = reduced.dump
        if frame.key in server_character_runs:
            dump = server_character_runs[frame.key].dump
        server_timer = server_timer_lines.get(frame.key)
        if server_timer is not None:
            dump = _replace_timer_line(dump, server_timer)
        diagnostics = dict(reduced.diagnostics)
        if getattr(frame.detection, "scene", None) == "raid":
            provenance = dict(diagnostics.get("inference_provenance") or {})
            provenance["server_timer"] = {
                "candidate": server_timer is not None,
                "candidate_reason": (
                    "tier1_provisional_timer_resolution"
                    if server_timer is not None
                    else "not_tier1_or_no_preserved_crop"
                ),
            }
            diagnostics["inference_provenance"] = provenance
        payload = (
            build_video_analysis_event(
                observation=observation,
                combined_text=dump.combined_text,
            ).scene_payload
            if observation is not None
            else None
        )
        if payload is not None and observation is not None and observation.scene == "raid":
            payload = dict(payload)
            payload.pop("skills", None)
        detection_payload = _object_payload(frame.detection)
        detection_payload["ocr_provenance"] = {
            **(frame.ocr_provenance or {}),
            "primary_preset": "mobile",
            "server_selected": bool(
                frame.key in server_character_runs or server_timer is not None
            ),
            "server_selection_reason": (
                "mobile_positive_character_select"
                if frame.key in server_character_runs
                else "tier1_provisional_timer_resolution"
                if server_timer is not None
                else None
            ),
        }
        persist.append_event(
            frame_index=frame.frame_index,
            video_time_ms=frame.video_time_ms,
            image_name=frame.image_name,
            scene=observation.scene if observation is not None else None,
            scene_detection=detection_payload,
            combined_text=dump.combined_text,
            scene_payload=payload,
            ocr_lines=dump.lines,
            scene_diagnostics=diagnostics or None,
            detections=reduced.detections,
            frame_brightness=(
                observation.raid.frame_brightness
                if observation is not None and observation.raid is not None
                else None
            ),
            brightness_state=(
                observation.raid.brightness_state
                if observation is not None and observation.raid is not None
                else None
            ),
            brightness_darkened_triggered=bool(
                observation
                and observation.raid
                and observation.raid.brightness_darkened_triggered
            ),
            brightness_recovery_triggered=bool(
                observation
                and observation.raid
                and observation.raid.brightness_recovery_triggered
            ),
        )


def _fresh_tracker(
    source: RaidTracker,
    *,
    profiler: PipelineProfiler | None = None,
    profile_category: str = "raid_extract",
) -> RaidTracker:
    return RaidTracker(
        skill_analyzer=source.skill_analyzer,
        cost_classifier=source.cost_classifier,
        cost_classifier_roi=source.cost_classifier_roi,
        cost_source=source.cost_source,
        timer_max_ms=source.timer_max_ms,
        profiler=profiler,
        profile_category=profile_category,
    )


def _replace_timer_line(dump: OCRDump, server: OCRLine) -> OCRDump:
    current = find_timer_line(dump.lines)
    if current is None:
        return dump
    lines = [
        OCRLine(server.text, server.score, line.box)
        if line is current
        else line
        for line in dump.lines
    ]
    return OCRDump(
        image=dump.image,
        line_count=len(lines),
        combined_text="\n".join(line.text for line in lines),
        lines=lines,
    )


def _iter_replayed_frames(
    frames: list[_Frame],
    *,
    video_path: Path,
    video_source: Any,
    materialize_indices: set[int],
    selected_indices: set[int] | None = None,
) -> Iterator[tuple[_Frame, Any | None]]:
    """Replay compact metadata in order while materializing selected pixels only."""

    by_index = {frame.frame_index: frame for frame in frames}
    if len(by_index) != len(frames):
        raise ValueError("sampled frame metadata contains duplicate frame indices")
    selected = set(by_index) if selected_indices is None else set(selected_indices)
    unknown = selected - set(by_index)
    if unknown:
        raise KeyError(f"replay requested unknown sampled frames: {sorted(unknown)[:5]}")
    expected = iter(sorted(selected))
    wanted = next(expected, None)
    yielded = 0
    for source_frame in video_source.iter_frames(video_path):
        if wanted is None:
            break
        if source_frame.frame_index < wanted:
            continue
        if source_frame.frame_index > wanted:
            raise RuntimeError(f"video replay is missing sampled frame {wanted}")
        metadata = by_index[wanted]
        if (
            source_frame.video_time_ms != metadata.video_time_ms
            or source_frame.image_name != metadata.image_name
        ):
            raise ValueError(f"video replay metadata mismatch at frame {wanted}")
        image = (
            source_frame.materialize_image()
            if wanted in materialize_indices
            else None
        )
        yield metadata, image
        yielded += 1
        wanted = next(expected, None)
    if wanted is not None:
        raise RuntimeError(f"video replay ended before sampled frame {wanted}")
    if yielded != len(selected):
        raise RuntimeError(
            f"video replay yielded {yielded} frames; expected {len(selected)}"
        )


class _AsyncVideoReader:
    """Keep a decoder iterator and materialization on one worker thread."""

    def __init__(
        self,
        video_source: Any,
        video_path: Path,
        *,
        profiler: PipelineProfiler | None = None,
    ):
        self._source = video_source
        self._path = video_path
        self._iterator: Iterator[Any] | None = None
        self._closed = False
        self._profiler = profiler
        self._decode_profile_events: list[
            tuple[str, str, int, int, str, dict[str, Any]]
        ] = []
        self._executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="kronos-video-decode",
        )

    async def next(self) -> Any | None:
        if self._profiler is not None:
            return await asyncio.get_running_loop().run_in_executor(
                self._executor,
                self._next_profiled_sync,
            )
        return await run_profiled_executor(
            self._executor,
            self._next_sync,
            profiler=self._profiler,
            name="video.decode_next",
        )

    async def materialize(self, frame: Any) -> Any:
        return await run_profiled_executor(
            self._executor,
            frame.materialize_image,
            profiler=self._profiler,
            name="video.materialize",
            args={
                "frame_index": int(frame.frame_index),
                "video_time_ms": int(frame.video_time_ms),
            },
        )

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        await run_profiled_executor(
            self._executor,
            self._close_sync,
            profiler=self._profiler,
            name="video.close",
        )
        if self._profiler is not None and self._decode_profile_events:
            self._profiler.complete_batch(self._decode_profile_events)
            self._decode_profile_events = []
        self._executor.shutdown(wait=True, cancel_futures=False)

    def _next_sync(self) -> Any | None:
        if self._iterator is None:
            self._iterator = iter(self._source.iter_frames(self._path))
        try:
            return next(self._iterator)
        except StopIteration:
            return None

    def _next_profiled_sync(self) -> Any | None:
        started_ns = time.perf_counter_ns()
        result = self._next_sync()
        self._decode_profile_events.append(
            (
                "service",
                "video.decode_next",
                started_ns,
                time.perf_counter_ns(),
                threading.current_thread().name,
                {},
            )
        )
        return result

    def _close_sync(self) -> None:
        close = getattr(self._iterator, "close", None)
        if callable(close):
            close()


class _ReplayCursor:
    """One-frame-at-a-time adapter for the server OCR callback boundary."""

    def __init__(self, frames: Iterator[tuple[_Frame, Any | None]]):
        self._frames = frames

    def get(self, key: MessageKey) -> Any:
        try:
            frame, image = next(self._frames)
        except StopIteration as exc:
            raise RuntimeError(f"video replay ended before server frame {key}") from exc
        if frame.key != key:
            raise RuntimeError(
                f"server replay order mismatch: expected {key}, received {frame.key}"
            )
        if image is None:
            raise RuntimeError(f"server replay did not materialize frame {key}")
        return image

    def require_exhausted(self) -> None:
        try:
            frame, _ = next(self._frames)
        except StopIteration:
            return
        raise RuntimeError(f"server replay contains unexpected frame {frame.key}")


def _dump_payload(dump: OCRDump) -> dict[str, Any]:
    return {
        "image": dump.image,
        "line_count": dump.line_count,
        "combined_text": dump.combined_text,
        "lines": [asdict(line) for line in dump.lines],
    }


def _dump_from_payload(payload: dict[str, Any]) -> OCRDump:
    return OCRDump(
        image=str(payload["image"]),
        line_count=int(payload["line_count"]),
        combined_text=str(payload["combined_text"]),
        lines=[OCRLine(**line) for line in payload["lines"]],
    )


def _object_payload(value: Any) -> dict[str, Any]:
    if hasattr(value, "__dataclass_fields__"):
        return asdict(value)
    return dict(vars(value))


def _namespace(payload: dict[str, Any]) -> Any:
    from types import SimpleNamespace

    return SimpleNamespace(**payload)


__all__ = ["analyze_offline_core"]
