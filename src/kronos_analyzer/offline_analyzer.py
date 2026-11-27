"""Offline, deterministic microbatch implementation behind ``analyze_video``."""

from __future__ import annotations

import asyncio
import concurrent.futures
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, replace
import gc
import logging
from pathlib import Path
from collections import deque
import threading
import time
from typing import Any, Callable, Iterable, Iterator, Mapping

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
    shutdown_executor,
)
from .pipeline_profiler import (
    PipelineProfiler,
    profile_span,
    run_profiled_executor,
)
from .burst_sampling import (
    BaseFrame,
    LumaSample,
    frame_auto_goldness,
    frame_luma,
    load_auto_button_config,
    plan_burst_frames,
    valid_timer_readings,
)
from .config import BurstSamplingConfig
from .hud_anchor import HudAnchorTracker
from .raid import bounds_from_box, find_timer_line
from .raid_skill_postprocessing import select_stable_raid_skill_x_slots
from .raid_timer_normalization import resolve_raid_timers
from .raid_tracker import RaidTracker
from .schemas import OCRDump, OCRLine
from .timer_ctc_policy import (
    accepted_mobile_timer_ctc_candidate,
    apply_mobile_timer_ctc_evidence,
    mobile_timer_ctc_decision,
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
COST_BATCH_SIZE = 8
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


async def _wait_for_recognition_input_or_decode(
    input_task: asyncio.Task[Any],
    decode_task: asyncio.Task[Any],
) -> None:
    """Wake recognition on either new GPU work or completed CPU progress."""

    await asyncio.wait(
        (input_task, decode_task),
        return_when=asyncio.FIRST_COMPLETED,
    )


@dataclass(slots=True)
class _Frame:
    key: MessageKey
    frame_index: int
    video_time_ms: int
    image_name: str
    dump: OCRDump | None = None
    detection: Any = None
    ocr_provenance: dict[str, Any] | None = None
    sampling_reason: str = "base"


@dataclass(slots=True)
class _DecodedFrame:
    source: Any
    image: Any
    lease: "_FrameResidencyLease"
    sampling_reason: str = "base"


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
    # A result from an earlier pass over the same frame; skips inference.
    cached: "_ModelResult | None" = None


@dataclass(frozen=True, slots=True)
class _SkillFrameWork:
    key: MessageKey
    payload: Any | None
    cached: "_ModelResult | None" = None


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


class _SingleOwnerModelExecutor:
    """Create a stage owner and serialize its inference/cleanup on one worker."""

    def __init__(
        self,
        *,
        name: str,
        factory: Any,
        profiler: PipelineProfiler | None = None,
        release_runtime_session: bool = False,
    ):
        self._factory = factory
        self._name = name
        self._profiler = profiler
        self._local = threading.local()
        self._initialized = False
        self._release_runtime_session = release_runtime_session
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
        await self.start()
        return await run_profiled_executor(
            self._executor,
            lambda: operation(self._local.model),
            profiler=self._profiler,
            name=profile_name or self._name,
            args=profile_args,
        )

    async def start(self) -> None:
        """Initialize the owner without performing model inference."""

        if self._initialized:
            return
        await asyncio.get_running_loop().run_in_executor(
            self._executor,
            lambda: self._local.model,
        )
        self._initialized = True

    async def close(self) -> None:
        if self._initialized:
            await asyncio.get_running_loop().run_in_executor(
                self._executor,
                self._release,
            )
        await shutdown_executor(self._executor, cancel_futures=False)

    def _release(self) -> None:
        model = getattr(self._local, "model", None)
        if model is None:
            return
        try:
            # The model object can remain reachable through configuration and
            # tracker state after its owner exits.  Deleting only this local
            # reference would therefore retain the ORT session and its GPU
            # allocations.  Release the session explicitly on its sole
            # inference thread before dropping the owner reference.
            if self._release_runtime_session:
                release_sessions = getattr(model, "release_runtime_sessions", None)
                release_session = getattr(model, "release_runtime_session", None)
                if callable(release_sessions):
                    release_sessions()
                elif callable(release_session):
                    release_session()
            else:
                # Keep the session loaded for a later pass, whose owner runs
                # on a different thread and must be able to claim it.
                release_owner = getattr(model, "release_runtime_owner", None)
                if callable(release_owner):
                    release_owner()
        finally:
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
        await shutdown_executor(self._executor, cancel_futures=False)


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


def _profile_model_work(
    profiler: PipelineProfiler | None,
    name: str,
    args: dict[str, Any],
    operation: Callable[[], Any],
) -> Any:
    """Keep detailed CPU model stages nested inside their existing service span."""

    with profile_span(profiler, "model", name, args):
        return operation()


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


def _ocr_postprocess_checkpoint_policy(engine: Any) -> dict[str, str]:
    """Separate experimental detector evidence from existing default caches."""
    mode = getattr(getattr(engine, "config", None), "det_postprocess", "rapidocr")
    return {"ocr_det_postprocess": mode} if mode != "rapidocr" else {}


def analyze_offline_core(
    *,
    video_path: Path,
    engine: Any,
    raid_tracker: RaidTracker,
    analysis_store: Any,
    video_source: Any,
    analysis_frame_interval_ms: int,
    mobile_ocr_batch_size: int = 8,
    raid_skill_yolo_batch_size: int = 8,
    raid_skill_arcface_batch_size: int = 32,
    timer_ctc_policy: str = "shadow",
    pipeline_profiler: PipelineProfiler | None = None,
    burst_sampling: BurstSamplingConfig | None = None,
) -> Any:
    """Run mobile evidence, batched models, and final ordered reduction."""

    from .downstream import require_supported_cost_boss
    stored_boss = getattr(analysis_store, "raid_boss", None)
    require_supported_cost_boss(getattr(stored_boss, "label", stored_boss)
                               if isinstance(stored_boss, str) or hasattr(stored_boss, "label") else None)
    from .video import VideoAnalysisResult

    stream_id = video_path.stem
    checkpoint_dir = (
        analysis_store.output_path.parent
        / f".{analysis_store.output_path.name}.evidence"
    )
    if timer_ctc_policy not in {"off", "shadow", "active"}:
        raise ValueError("timer_ctc_policy must be off, shadow, or active")
    checkpoint = MobileEvidenceCheckpoint(
        checkpoint_dir,
        CheckpointIdentity(
            stream_id=stream_id,
            source_video_path=str(video_path.expanduser().resolve()),
            policy_fingerprint=policy_fingerprint(
                {
                    "ocr_primary": "mobile_only",
                    "timer_ctc_policy": timer_ctc_policy,
                    "analysis_frame_interval_ms": analysis_frame_interval_ms,
                    "mobile_ocr_batch_size": mobile_ocr_batch_size,
                    "mobile_ocr_pipeline_version": 6,
                    **_ocr_postprocess_checkpoint_policy(engine),
                    "frame_geometry": "aspect_fit_1920x1080_v1",
                    **(
                        {"burst_sampling": asdict(burst_sampling)}
                        if burst_sampling is not None and burst_sampling.enabled
                        else {}
                    ),
                }
            ),
        ),
    )
    timer_arena = TimerCropArena(checkpoint_dir)
    mobile_timer_candidates: dict[MessageKey, Any] = {}
    post_pass = burst_sampling is not None and burst_sampling.enabled
    store_luma = getattr(analysis_store, "record_frame_luma", None)
    luma_samples: list[LumaSample] = []

    def record_luma(
        frame_index: int,
        video_time_ms: int,
        luma: float,
        *,
        auto_goldness: float | None = None,
        hud_luma: float | None = None,
    ) -> None:
        if post_pass:
            luma_samples.append(LumaSample(frame_index, video_time_ms, luma, hud_luma))
        if store_luma is not None:
            store_luma(frame_index, video_time_ms, luma, auto_goldness=auto_goldness, hud_luma=hud_luma)

    pass_options = dict(
        video_path=video_path,
        video_source=video_source,
        stream_id=stream_id,
        interval_ms=analysis_frame_interval_ms,
        engine=engine,
        checkpoint=checkpoint,
        raid_tracker=raid_tracker,
        timer_arena=timer_arena,
        mobile_ocr_batch_size=mobile_ocr_batch_size,
        raid_skill_yolo_batch_size=raid_skill_yolo_batch_size,
        raid_skill_arcface_batch_size=raid_skill_arcface_batch_size,
        timer_ctc_policy=timer_ctc_policy,
        timer_ctc_evidence=mobile_timer_candidates,
        pipeline_profiler=pipeline_profiler,
    )
    model_results: dict[MessageKey, tuple[_ModelResult, _ModelResult]] = {}
    with profile_span(pipeline_profiler, "phase", "mobile"):
        (
            frames,
            decoded_count,
            provisional_observations,
            reduced_by_key,
            skill_count,
        ) = _run_or_restore_mobile_pass(
            **pass_options,
            luma_sink=record_luma if post_pass or store_luma is not None else None,
            model_results=model_results if post_pass else None,
            # A post pass reuses the loaded models; the checkpoint may hold
            # its frames from an interrupted earlier run.
            release_models=not post_pass,
            refine_timers=not post_pass,
            allow_unsampled_checkpoint=post_pass,
        )
    if post_pass:
        assert burst_sampling is not None
        with profile_span(pipeline_profiler, "phase", "burst_plan"):
            plan = _plan_post_pass(
                frames,
                provisional_observations,
                luma_samples,
                timer_max_ms=raid_tracker.timer_max_ms,
                config=burst_sampling,
            )
        del luma_samples
        if plan.frame_indices:
            (
                frames,
                _burst_decoded,
                provisional_observations,
                reduced_by_key,
                skill_count,
            ) = _run_burst_post_pass(
                pass_options,
                base_selection={
                    frame.frame_index: frame.sampling_reason for frame in frames
                },
                burst_indices=plan.frame_indices,
                model_results=model_results,
                reusable_reduced=reduced_by_key,
                pipeline_profiler=pipeline_profiler,
            )
        _refine_mobile_timers(
            provisional_observations,
            engine=engine,
            raid_tracker=raid_tracker,
            timer_arena=timer_arena,
            timer_ctc_policy=timer_ctc_policy,
            timer_ctc_evidence=mobile_timer_candidates,
            pipeline_profiler=pipeline_profiler,
        )
        _unload_mobile_ocr(engine)
        _log_burst_scenes(frames)
    del model_results
    _release_torch_cuda_cache("after_mobile")

    accepted_timer_ctc = {
        key: accepted
        for key, candidates in mobile_timer_candidates.items()
        if (accepted := accepted_mobile_timer_ctc_candidate(candidates)) is not None
    }
    logger.info(
        "Mobile timer CTC policy=%s requested=%d accepted=%d",
        timer_ctc_policy,
        len(mobile_timer_candidates),
        len(accepted_timer_ctc),
    )
    for key, candidates in sorted(mobile_timer_candidates.items()):
        accepted, decision = mobile_timer_ctc_decision(candidates)
        logger.info(
            "Mobile timer CTC frame=%d policy=%s decision=%s candidate=%s "
            "mean_emission=%s log_margin=%s",
            key.frame_index,
            timer_ctc_policy,
            decision,
            accepted.text if accepted is not None else (
                candidates[0].text if candidates else None
            ),
            (
                round(candidates[0].mean_emission_probability, 6)
                if candidates
                else None
            ),
            (
                round(
                    candidates[0].log_probability
                    - candidates[1].log_probability,
                    6,
                )
                if len(candidates) > 1
                else None
            ),
        )
    if timer_ctc_policy == "active":
        provisional_observations = list(
            apply_mobile_timer_ctc_evidence(
                provisional_observations,
                mobile_timer_candidates,
                stream_id=stream_id,
            )
        )

    observations = provisional_observations
    # Timer evidence is mobile-only. VideoAnalysisStore performs the canonical
    # atomic normalization after its writer closes.
    with profile_span(pipeline_profiler, "phase", "final_persist"):
        _persist_reduced_evidence(
            frames,
            observations=observations,
            reduced_by_key=reduced_by_key,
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


class _BurstOCRHandoff:
    """Live handoff of burst-frame OCR records from the OCR thread.

    The dependency is one-way: the OCR thread only publishes, and the ordered
    pass only waits. Every planned frame ends in a result or an error, so a
    crashed or short OCR stream fails the ordered pass instead of hanging it.
    ``stop`` is the reverse signal: the ordered pass failed, stop decoding.
    """

    def __init__(self, frame_indices: Iterable[int]):
        self._futures: dict[int, concurrent.futures.Future[dict[str, Any]]] = {
            int(index): concurrent.futures.Future() for index in frame_indices
        }
        self.stop = threading.Event()

    def expects(self, frame_index: int) -> bool:
        return frame_index in self._futures

    def future(self, frame_index: int) -> concurrent.futures.Future[dict[str, Any]]:
        return self._futures[frame_index]

    def publish(self, frame_index: int, record: dict[str, Any]) -> None:
        future = self._futures.get(frame_index)
        if future is not None and not future.done():
            future.set_result(record)

    def fail(self, error: BaseException) -> None:
        for future in self._futures.values():
            if not future.done():
                future.set_exception(error)

    def finish(self) -> None:
        """Fail frames the OCR stream ended without producing."""

        for frame_index, future in self._futures.items():
            if not future.done():
                future.set_exception(
                    RuntimeError(f"burst OCR produced no result for frame {frame_index}")
                )


def _run_burst_post_pass(
    pass_options: dict[str, Any],
    *,
    base_selection: Mapping[int, str],
    burst_indices: Iterable[int],
    model_results: dict[MessageKey, tuple[_ModelResult, _ModelResult]],
    reusable_reduced: Mapping[MessageKey, _ReducedEvidence] | None,
    pipeline_profiler: PipelineProfiler | None,
) -> tuple[
    list[_Frame],
    int,
    list[SceneObservation],
    dict[MessageKey, _ReducedEvidence],
    int,
]:
    """Run burst OCR and the ordered pass concurrently.

    Burst frames sit in short windows between base frames, so their OCR runs
    as its own dense stream in a worker thread where batches fill. The
    ordered pass starts at once: base frames are restored from the base
    pass, and it waits only at a burst frame whose OCR has not arrived yet.
    """

    burst_selection = {int(index): "burst" for index in burst_indices}
    handoff = _BurstOCRHandoff(burst_selection)
    ocr_error: list[BaseException] = []

    def run_burst_ocr() -> None:
        try:
            with profile_span(pipeline_profiler, "phase", "burst_ocr"):
                _run_or_restore_mobile_pass(
                    **pass_options,
                    frame_selection=burst_selection,
                    release_models=False,
                    refine_timers=False,
                    allow_unsampled_checkpoint=True,
                    ocr_only=True,
                    ocr_record_sink=handoff.publish,
                    stop_event=handoff.stop,
                )
        except BaseException as exc:
            ocr_error.append(exc)
            handoff.fail(exc)
        finally:
            handoff.finish()

    worker = threading.Thread(target=run_burst_ocr, name="kronos-burst-ocr")
    worker.start()
    try:
        with profile_span(pipeline_profiler, "phase", "mobile_burst"):
            result = _run_or_restore_mobile_pass(
                **pass_options,
                frame_selection={**base_selection, **burst_selection},
                model_results=model_results,
                reusable_reduced=reusable_reduced,
                pending_ocr=handoff,
                # The OCR thread may still be using the OCR engine; the
                # caller refines timers and unloads after joining it.
                refine_timers=False,
                unload_ocr=False,
            )
    except BaseException:
        handoff.stop.set()
        raise
    finally:
        worker.join()
    if ocr_error:
        # The ordered pass finished without needing the failed frames only
        # if none were planned there; surface the OCR failure regardless.
        raise ocr_error[0]
    return result


def _plan_post_pass(
    frames: list[_Frame],
    observations: list[SceneObservation],
    luma_samples: list[LumaSample],
    *,
    timer_max_ms: int,
    config: BurstSamplingConfig,
) -> Any:
    """Plan burst frames from the finished base pass."""

    base_frames = [
        BaseFrame(
            frame.frame_index,
            frame.video_time_ms,
            getattr(frame.detection, "scene", None),
        )
        for frame in sorted(frames, key=lambda item: item.key)
    ]
    timer = valid_timer_readings(observations, timer_max_ms)
    luma_samples.sort(key=lambda sample: sample.frame_index)
    plan = plan_burst_frames(luma_samples, base_frames, timer, config)
    logger.info(
        "Burst post pass plan: luma_frames=%d eligible=%d pause_spans=%d "
        "timer_readings=%d dim_ends=%d burst_frames=%d",
        len(luma_samples),
        plan.eligible_frames,
        len(plan.pause_spans),
        len(timer),
        len(plan.dims),
        len(plan.frame_indices),
    )
    return plan


def _log_burst_scenes(frames: list[_Frame]) -> None:
    scenes: dict[str, int] = {}
    for frame in frames:
        if frame.sampling_reason == "burst":
            scene = str(getattr(frame.detection, "scene", None))
            scenes[scene] = scenes.get(scene, 0) + 1
    logger.info("Burst frames by detected scene: %s", dict(sorted(scenes.items())))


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
    raid_skill_yolo_batch_size: int = 8,
    raid_skill_arcface_batch_size: int = 32,
    timer_ctc_policy: str = "off",
    timer_ctc_evidence: dict[MessageKey, Any] | None = None,
    pipeline_profiler: PipelineProfiler | None = None,
    luma_sink: Any | None = None,
    frame_selection: Mapping[int, str] | None = None,
    model_results: dict[MessageKey, tuple[_ModelResult, _ModelResult]] | None = None,
    release_models: bool = True,
    refine_timers: bool = True,
    allow_unsampled_checkpoint: bool = False,
    reusable_reduced: Mapping[MessageKey, _ReducedEvidence] | None = None,
    ocr_only: bool = False,
    ocr_record_sink: Callable[[int, dict[str, Any]], None] | None = None,
    pending_ocr: _BurstOCRHandoff | None = None,
    stop_event: threading.Event | None = None,
    unload_ocr: bool = True,
) -> tuple[
    list[_Frame],
    int,
    list[SceneObservation],
    dict[MessageKey, _ReducedEvidence],
    int,
]:
    if not 1 <= mobile_ocr_batch_size <= 8:
        raise ValueError("mobile OCR batch size must be between 1 and 8")
    if not 1 <= raid_skill_yolo_batch_size <= 8:
        raise ValueError("raid skill YOLO batch size must be between 1 and 8")
    if not 1 <= raid_skill_arcface_batch_size <= 32:
        raise ValueError("raid skill ArcFace batch size must be between 1 and 32")
    frames: list[_Frame] = []
    decoded_count = 0
    observations: list[SceneObservation] = []
    reduced_by_key: dict[MessageKey, _ReducedEvidence] = {}
    skill_count = 0

    async def run_pass() -> None:
        nonlocal decoded_count, skill_count
        from .cli import detect_scene_details

        staged_engine = _ensure_staged_ocr_engine(engine)
        configure_ocr_profiler = getattr(staged_engine, "configure_profiler", None)
        if callable(configure_ocr_profiler):
            configure_ocr_profiler(pipeline_profiler)
        skill_analyzer = raid_tracker.skill_analyzer
        configure_skill_profiler = getattr(skill_analyzer, "configure_profiler", None)
        if callable(configure_skill_profiler):
            configure_skill_profiler(pipeline_profiler)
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
        ocr_recognition_decode_executor = ThreadPoolExecutor(
            max_workers=2,
            thread_name_prefix="kronos-ocr-ctc-decode",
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
            auto_button_config = load_auto_button_config() if luma_sink is not None else None
            # Pause-button brightness, the card-hold dim signal (hud_anchor.py).
            hud_anchor = HudAnchorTracker() if luma_sink is not None else None
            selected = sorted(frame_selection) if frame_selection is not None else None
            next_base_ms: int | None = None
            reasons: dict[str, int] = {}
            try:
                reader = _AsyncVideoReader(
                    video_source,
                    video_path,
                    profiler=pipeline_profiler,
                    frame_indices=selected,
                    auto_button_config=auto_button_config,
                    hud_tracker=hud_anchor,
                )
                while True:
                    if stop_event is not None and stop_event.is_set():
                        break
                    source_frame = await reader.next()
                    if source_frame is None:
                        break
                    decoded_count += 1
                    luma = frame_luma(source_frame) if luma_sink is not None else None
                    if luma is not None and luma_sink is not None:
                        # Sources that support it read AUTO/HUD in their batch
                        # sync on the decode thread; reading them here would
                        # block the event loop on a device sync per frame.
                        signals = getattr(source_frame, "signals", None)
                        # Plain in-memory append; the store writes at finalize().
                        luma_sink(
                            source_frame.frame_index,
                            source_frame.video_time_ms,
                            luma,
                            auto_goldness=(
                                signals.auto_goldness
                                if signals is not None
                                else frame_auto_goldness(source_frame, auto_button_config)
                            ),
                            hud_luma=(
                                signals.hud_luma
                                if signals is not None
                                else hud_anchor.read(source_frame)
                            ),
                        )
                    if frame_selection is not None:
                        reason = frame_selection.get(source_frame.frame_index)
                        if reason is None:
                            if selected and source_frame.frame_index > selected[-1]:
                                break
                            continue
                    else:
                        if (
                            next_base_ms is not None
                            and source_frame.video_time_ms < next_base_ms
                        ):
                            continue
                        next_base_ms = source_frame.video_time_ms + interval_ms
                        reason = "base"
                    reasons[reason] = reasons.get(reason, 0) + 1
                    sampled_indices.add(source_frame.frame_index)
                    lease = await frame_residency.acquire()
                    try:
                        await decoded_queue.put(
                            _DecodedFrame(
                                source_frame,
                                getattr(source_frame, "image_array", None),
                                lease,
                                reason,
                            )
                        )
                    except BaseException:
                        lease.release()
                        raise
            finally:
                logger.info(
                    "Frame sampling: decoded=%d sampled=%s",
                    decoded_count,
                    dict(sorted(reasons.items())),
                )
                if hud_anchor is not None:
                    logger.info("HUD anchor: last box=%s match_score=%s", hud_anchor.box, hud_anchor.match_score)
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
                    frame_index = decoded.source.frame_index
                    if (
                        pending_ocr is not None
                        and frame_index not in restored
                        and pending_ocr.expects(frame_index)
                    ):
                        # Burst OCR runs concurrently in its own stream. Only
                        # this stage waits; frames already admitted keep
                        # flowing downstream and release their residency.
                        with profile_span(
                            pipeline_profiler,
                            "queue_wait",
                            "burst_ocr_handoff.get",
                            {"frame_index": frame_index},
                        ):
                            restored[frame_index] = await asyncio.wrap_future(
                                pending_ocr.future(frame_index)
                            )
                    elif pending_ocr is not None and frame_index not in restored:
                        # The OCR thread owns the OCR engine during this pass.
                        raise RuntimeError(
                            f"frame {frame_index} has no base-pass OCR evidence "
                            "and is not a planned burst frame"
                        )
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
                                lambda work=work: _profile_model_work(
                                    pipeline_profiler,
                                    "model.ocr.detector.preprocess",
                                    {"source_frames": len(work.frames), "candidate_frames": len(work.missing)},
                                    lambda: staged_engine.prepare_detection_batch(
                                        [_detector_input(decoded) for decoded in work.missing],
                                        [decoded.source.image_name for decoded in work.missing],
                                        model_preset="mobile",
                                    ),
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
                                lambda detected=envelope.payload, work=envelope.work: _profile_model_work(
                                    pipeline_profiler,
                                    "model.ocr.detector.postprocess_crop_materialize",
                                    {"source_frames": len(work.frames), "candidate_frames": len(work.missing)},
                                    lambda: _materialize_and_postprocess_detection_batch(
                                        staged_engine, detected, work.missing,
                                    ),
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
                                lambda owner, crops=envelope.payload: _profile_model_work(
                                    pipeline_profiler,
                                    "model.ocr.classifier.preprocess_postprocess",
                                    {
                                        "crops": len(
                                            getattr(crops, "crops", crops)
                                        )
                                    },
                                    lambda: owner.classify_crop_batch(crops, model_preset="mobile"),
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
            supports_split_decode = supports_scheduler and all(
                callable(getattr(staged_engine, name, None))
                for name in (
                    "infer_scheduled_crops",
                    "decode_scheduled_recognition",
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
            decode_tasks: deque[
                tuple[asyncio.Task[Any], list[_ScheduledRecognitionCrop], float]
            ] = deque()
            classified_get_task: asyncio.Task[Any] | None = None

            async def collect_decoded(*, force: bool, one: bool = False) -> None:
                """Apply completed CPU decodes in GPU-submission order."""

                while decode_tasks:
                    task, items, started = decode_tasks[0]
                    if not force and not task.done():
                        return
                    decode_tasks.popleft()
                    results = await task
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
                    await publish_completed()
                    if one:
                        return

            async def publish_completed() -> None:
                while pending_order:
                    envelope_id = pending_order[0]
                    state = pending[envelope_id]
                    if any(result is None for result in state.results):
                        return
                    pending_order.popleft()
                    del pending[envelope_id]
                    if state.envelope.payload is None:
                        # Fully checkpoint-restored batch: nothing to merge.
                        await ocr_recognized_queue.put(state.envelope)
                        continue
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
                        break
                    width, items, reason = dispatch
                    started = loop.time()
                    anchor = pending[items[0].envelope_id].envelope.work
                    profile_args = {
                        "bucket_width": width,
                        "crops": len(items),
                        "flush_reason": reason,
                        "occupancy": round(len(items) / limits[width], 4),
                        "useful_width": sum(item.payload.width for item in items),
                        "padded_width": width * len(items),
                        "oldest_age_frames": seen_frames - items[0].arrival_frame,
                    }
                    if supports_split_decode:
                        # Two compact CPU decode submissions may be outstanding.
                        # Full CUDA logits have already been compacted and released
                        # before infer_scheduled_crops returns, so this limit bounds
                        # CPU work without retaining additional device outputs.
                        if len(decode_tasks) >= 2:
                            await collect_decoded(force=True, one=True)
                        inference = await checked_ocr_stage(
                            "recognize",
                            anchor,
                            recognition_owner.call(
                                lambda owner, items=items, width=width: _profile_model_work(
                                    pipeline_profiler,
                                    "model.ocr.recognizer.preprocess_output_transfer",
                                    {"crops": len(items), "width_bucket": width},
                                    lambda: owner.infer_scheduled_crops(
                                        [item.payload for item in items], bucket_width=width, model_preset="mobile",
                                    ),
                                ),
                                profile_name="ocr.recognize",
                                profile_args=profile_args,
                            ),
                        )
                        task = asyncio.create_task(
                            checked_ocr_stage(
                                "recognize_decode",
                                anchor,
                                run_profiled_executor(
                                    ocr_recognition_decode_executor,
                                    lambda inference=inference: _profile_model_work(
                                        pipeline_profiler,
                                        "model.ocr.recognizer.decode_postprocess",
                                        {"crops": len(items), "width_bucket": width},
                                        lambda: staged_engine.decode_scheduled_recognition(
                                            inference, model_preset="mobile",
                                        ),
                                    ),
                                    profiler=pipeline_profiler,
                                    name="ocr.recognize_decode",
                                    args=profile_args,
                                ),
                            )
                        )
                        decode_tasks.append((task, items, started))
                        continue
                    results = await checked_ocr_stage(
                        "recognize",
                        anchor,
                        recognition_owner.call(
                            lambda owner, items=items, width=width: _profile_model_work(
                                pipeline_profiler,
                                "model.ocr.recognizer.preprocess_decode",
                                {"crops": len(items), "width_bucket": width},
                                lambda: owner.recognize_scheduled_crops(
                                    [item.payload for item in items], bucket_width=width, model_preset="mobile",
                                ),
                            ),
                            profile_name="ocr.recognize",
                            profile_args=profile_args,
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
                await collect_decoded(force=False)

            try:
                while True:
                    if classified_get_task is None:
                        classified_get_task = asyncio.create_task(
                            ocr_classified_queue.get()
                        )
                    if decode_tasks:
                        # A completed compact decode is itself a source of
                        # downstream progress. Waiting only for another
                        # classified envelope can deadlock when frame residency
                        # is full and publishing this decode is what releases it.
                        await _wait_for_recognition_input_or_decode(
                            classified_get_task,
                            decode_tasks[0][0],
                        )
                        await collect_decoded(force=False)
                        if not classified_get_task.done():
                            continue
                    envelope = await classified_get_task
                    classified_get_task = None
                    if envelope is None:
                        if supports_scheduler:
                            await dispatch_ready(force=True)
                            await collect_decoded(force=True)
                            await publish_completed()
                            if pending:
                                raise RuntimeError(
                                    f"OCR recognition scheduler ended with {len(pending)} incomplete envelopes"
                                )
                        return
                    payload = None
                    if envelope.payload is None and supports_scheduler and pending_order:
                        # Keep batch order: a restored batch must not overtake
                        # earlier batches still waiting for recognition.
                        envelope_id = next_envelope_id
                        next_envelope_id += 1
                        pending[envelope_id] = _PendingRecognitionEnvelope(envelope, [])
                        pending_order.append(envelope_id)
                        seen_frames += len(envelope.work.frames)
                        # Flush now: the restored batch holds frame residency
                        # while it waits, which could otherwise starve the
                        # decoder of the newer frames that age-based flushing
                        # waits for.
                        await dispatch_ready(force=True)
                        await collect_decoded(force=True)
                        await publish_completed()
                        continue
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
                if classified_get_task is not None:
                    classified_get_task.cancel()
                    await asyncio.gather(
                        classified_get_task,
                        return_exceptions=True,
                    )
                for task, _items, _started in decode_tasks:
                    task.cancel()
                if decode_tasks:
                    await asyncio.gather(
                        *(task for task, _items, _started in decode_tasks),
                        return_exceptions=True,
                    )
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
                                lambda recognized=envelope.payload: _profile_model_work(
                                    pipeline_profiler,
                                    "model.ocr.assemble",
                                    {"source_frames": len(envelope.work.frames), "candidate_frames": len(envelope.work.missing)},
                                    lambda: staged_engine.assemble_ocr_batch(
                                        recognized, model_preset="mobile",
                                    ),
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
                        record_sink=ocr_record_sink,
                    )
                unexpected = set(restored) - sampled_indices
                if unexpected and not allow_unsampled_checkpoint:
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
                    # Preparation still runs for frames analyzed by an earlier
                    # pass: it advances the ordered tracker state that later
                    # frames' crops depend on. Only inference is reused.
                    cached = (
                        model_results.get(frame.key)
                        if model_results is not None
                        else None
                    )
                    if cached is not None:
                        await cost_input.put(
                            _CostFrameWork(frame.key, None, cached=cached[0])
                        )
                        await skill_input.put(
                            _SkillFrameWork(frame.key, None, cached=cached[1])
                        )
                    else:
                        await cost_input.put(
                            _CostFrameWork(frame.key, cost_payload)
                        )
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
                await shutdown_executor(executor, cancel_futures=False)

        async def reduce_complete_frames() -> None:
            nonlocal skill_count
            while True:
                complete = await complete_queue.get()
                if complete is None:
                    return
                try:
                    frame = complete.plan.metadata
                    if model_results is not None:
                        model_results[frame.key] = (complete.cost, complete.skills)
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
                            persist=None,
                            materialized_images={
                                frame.frame_index: complete.plan.image
                            },
                            frame_brightness_by_key={
                                frame.key: complete.plan.frame_brightness
                            },
                            capture=reduced_by_key,
                            reusable=reusable_reduced,
                        )
                    observations.extend(frame_observations)
                    skill_count += count
                finally:
                    # This is the terminal owner of the sampled raw frame.
                    if complete.plan.lease is not None:
                        complete.plan.lease.release()
                    del complete

        async def release_primary_frames() -> None:
            while True:
                primary = await primary_queue.get()
                if primary is None:
                    return
                primary.lease.release()

        try:
            ocr_stages = (
                decode(),
                collect_mobile_ocr_batches(),
                prepare_ocr_batches(),
                infer_ocr_detections(),
                postprocess_ocr_detections(),
                classify_ocr_crops(),
                recognize_ocr_crops(),
                assemble_and_publish_mobile_ocr(),
                writer.run(),
            )
            if ocr_only:
                # Only checkpoint the OCR evidence; a later pass restores it.
                await run_pipeline_tasks(*ocr_stages, release_primary_frames())
            else:
                await run_pipeline_tasks(
                    *ocr_stages,
                    prepare(),
                    _run_cost_node(
                        cost_input,
                        cost_output,
                        raid_tracker.cost_classifier,
                        profiler=pipeline_profiler,
                        release_runtime_session=release_models,
                    ),
                    _run_skill_yolo_node(
                        skill_input,
                        skill_envelopes,
                        raid_tracker.skill_analyzer,
                        batch_size=raid_skill_yolo_batch_size,
                        profiler=pipeline_profiler,
                        release_runtime_session=release_models,
                    ),
                    _run_skill_arcface_node(
                        skill_envelopes,
                        skill_output,
                        raid_tracker.skill_analyzer,
                        batch_size=raid_skill_arcface_batch_size,
                        profiler=pipeline_profiler,
                        release_runtime_session=release_models,
                    ),
                    _run_frame_join_node(
                        plan_queue,
                        cost_output,
                        skill_output,
                        complete_queue,
                    ),
                    reduce_complete_frames(),
                    timer_writer.run(),
                )
        finally:
            await detector_owner.close()
            await classification_owner.close()
            await recognition_owner.close()
            await shutdown_executor(ocr_prepare_executor, cancel_futures=False)
            await shutdown_executor(ocr_postprocess_executor, cancel_futures=False)
            await shutdown_executor(ocr_assemble_executor, cancel_futures=False)
            await shutdown_executor(
                ocr_recognition_decode_executor,
                cancel_futures=False,
            )

    try:
        asyncio.run(run_pass())
        if refine_timers:
            _refine_mobile_timers(
                observations,
                engine=engine,
                raid_tracker=raid_tracker,
                timer_arena=timer_arena,
                timer_ctc_policy=timer_ctc_policy,
                timer_ctc_evidence=timer_ctc_evidence,
                pipeline_profiler=pipeline_profiler,
            )
    finally:
        if release_models and unload_ocr:
            _unload_mobile_ocr(engine)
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


def _unload_mobile_ocr(engine: Any) -> None:
    unload = getattr(engine, "unload", None)
    if callable(unload):
        logger.info("Unloading mobile OCR preset on orchestration thread")
        unload()
        logger.info("Unloaded mobile OCR preset")


def _refine_mobile_timers(
    observations: list[SceneObservation],
    *,
    engine: Any,
    raid_tracker: RaidTracker,
    timer_arena: TimerCropArena,
    timer_ctc_policy: str,
    timer_ctc_evidence: dict[MessageKey, Any] | None,
    pipeline_profiler: PipelineProfiler | None,
) -> None:
    if timer_ctc_policy == "off" or timer_ctc_evidence is None:
        return
    with profile_span(
        pipeline_profiler,
        "service",
        "timer.mobile_ctc_refine",
    ):
        provisional = resolve_raid_timers(
            observations,
            timer_max_ms=raid_tracker.timer_max_ms,
        )
        requests = select_tier1_timer_records(provisional, timer_arena)
        recognize_timer = getattr(engine, "recognize_timer_crops", None)
        if requests and callable(recognize_timer):
            crops = [
                timer_arena.read(record_id)
                for _, record_id, _ in requests
            ]
            candidates = recognize_timer(
                crops,
                timer_max_ms=raid_tracker.timer_max_ms,
                model_preset="mobile",
            )
            if len(candidates) != len(requests):
                raise ValueError(
                    "mobile timer CTC recognizer returned a different result count"
                )
            timer_ctc_evidence.update(
                {
                    key: evidence
                    for (key, _record_id, _reason), evidence in zip(
                        requests, candidates, strict=True
                    )
                }
            )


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
    record_sink: Callable[[int, dict[str, Any]], None] | None = None,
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
        if record_sink is not None:
            record_sink(source.frame_index, record)
        frame = _frame_from_record(stream_id, record)
        frame.sampling_reason = decoded.sampling_reason
        frames.append(frame)
        await output_queue.put(
            _PrimaryFrame(frame, decoded.image, decoded.lease)
        )


def _cost_owner_factory(
    layer: Any,
    profiler: PipelineProfiler | None = None,
):
    from .battle_cost_recognition import BattleCostModelLayer

    if isinstance(layer, BattleCostModelLayer):
        # The CLI-created layer is transferred to this executor.  Recreating
        # it here would retain a second live ORT/TensorRT allocation until the
        # original object is collected.
        def create() -> BattleCostModelLayer:
            layer.claim_runtime_owner()
            layer._profiler = profiler
            return layer

        return create
    return lambda: layer


def _skill_yolo_owner_factory(
    analyzer: Any,
    profiler: PipelineProfiler | None = None,
):
    from .raid_skills import RaidSkillAnalyzer

    if not isinstance(analyzer, RaidSkillAnalyzer):
        return lambda: analyzer
    return lambda: analyzer.create_detection_owner(profiler=profiler)


def _skill_arcface_owner_factory(
    analyzer: Any,
    profiler: PipelineProfiler | None = None,
):
    from .raid_skills import RaidSkillAnalyzer

    if not isinstance(analyzer, RaidSkillAnalyzer):
        return lambda: analyzer
    return lambda: analyzer.create_recognition_owner(profiler=profiler)


async def _run_cost_node(
    input_queue: BoundedCloseableQueue[_CostFrameWork],
    output_queue: BoundedCloseableQueue[_ModelResult],
    layer: Any,
    *,
    profiler: PipelineProfiler | None = None,
    release_runtime_session: bool = True,
) -> None:
    owner = _SingleOwnerModelExecutor(
        name="kronos-cost-model",
        factory=_cost_owner_factory(layer, profiler),
        profiler=profiler,
        release_runtime_session=release_runtime_session,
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
                item.cached
                if item.cached is not None
                else _ModelResult(
                    item.key,
                    values_by_key.get(item.key),
                    item.payload is not None,
                )
            )

    try:
        await owner.start()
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
    batch_size: int = SKILL_YOLO_BATCH_SIZE,
    profiler: PipelineProfiler | None = None,
    release_runtime_session: bool = True,
) -> None:
    if not 1 <= batch_size <= 8:
        raise ValueError("invalid skill yolo batch size")
    owner = _SingleOwnerModelExecutor(
        name="kronos-skill-yolo",
        factory=_skill_yolo_owner_factory(analyzer, profiler),
        profiler=profiler,
        release_runtime_session=release_runtime_session,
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
        await owner.start()
        while True:
            item = await input_queue.get()
            if item is None:
                if batch:
                    await flush(batch)
                return
            batch.append(item)
            if len(batch) == batch_size:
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
    batch_size: int = SKILL_ARCFACE_BATCH_SIZE,
    profiler: PipelineProfiler | None = None,
    release_runtime_session: bool = True,
) -> None:
    if not 1 <= batch_size <= 32:
        raise ValueError("invalid skill arcface batch size")
    owner = _SingleOwnerModelExecutor(
        name="kronos-skill-arcface",
        factory=_skill_arcface_owner_factory(analyzer, profiler),
        profiler=profiler,
        release_runtime_session=release_runtime_session,
    )
    try:
        await owner.start()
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
                        card_batch_size=batch_size,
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
                    item.cached
                    if item.cached is not None
                    else _ModelResult(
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
    persist: Any | None,
    materialized_images: dict[int, Any] | None = None,
    frame_brightness_by_key: dict[MessageKey, float | None] | None = None,
    capture: dict[MessageKey, _ReducedEvidence] | None = None,
    reusable: Mapping[MessageKey, _ReducedEvidence] | None = None,
) -> tuple[list[SceneObservation], int]:
    from .video import build_scene_observation, build_video_analysis_event

    observations: list[SceneObservation] = []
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
        diagnostics: dict[str, Any] = {}
        reused = (
            reusable.get(frame.key)
            if reusable is not None and scene not in (None, "raid")
            else None
        )
        if reused is not None:
            # Non-raid scenes do not depend on raid tracker state, so an
            # earlier pass's result (including character-select crop OCR) is
            # reused. Only the scene-epoch reset affects later raid frames.
            if scene in {"character_select", "result"}:
                tracker.reset_scene_epoch()
            observation = reused.observation
            diagnostics = dict(reused.diagnostics)
        elif scene is None:
            observation = None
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
                model_preset="mobile",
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
                "server_selected": False,
                "server_selection_reason": None,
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
                sampling_reason=frame.sampling_reason,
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


def _persist_reduced_evidence(
    frames: list[_Frame],
    *,
    observations: list[SceneObservation],
    reduced_by_key: dict[MessageKey, _ReducedEvidence],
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
        diagnostics = dict(reduced.diagnostics)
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
            "server_selected": False,
            "server_selection_reason": None,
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
            sampling_reason=frame.sampling_reason,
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
        cost_gauge_tracker=(
            type(source.cost_gauge_tracker)(config=source.cost_gauge_tracker.config,
                                           layout=source.cost_gauge_tracker.layout,
                                           flash_experiment=source.cost_gauge_tracker.flash_experiment)
            if source.cost_gauge_tracker is not None and profile_category != "raid_extract.prepare"
            else None
        ),
        timer_max_ms=source.timer_max_ms,
        profiler=profiler,
        profile_category=profile_category,
    )


class _AsyncVideoReader:
    """Keep a decoder iterator and materialization on one worker thread."""

    def __init__(
        self,
        video_source: Any,
        video_path: Path,
        *,
        profiler: PipelineProfiler | None = None,
        frame_indices: list[int] | None = None,
        auto_button_config: Any | None = None,
        hud_tracker: Any | None = None,
    ):
        self._source = video_source
        self._path = video_path
        # Sources that can seek decode only these frames; others yield every
        # frame and the caller filters.
        self._frame_indices = frame_indices
        # Handed to sources that read AUTO/HUD signals in their batch sync.
        self._signal_readers = (
            {"auto_button_config": auto_button_config, "hud_tracker": hud_tracker}
            if auto_button_config is not None
            and hud_tracker is not None
            and getattr(video_source, "supports_frame_signals", False)
            else {}
        )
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
        def materialize() -> Any:
            with profile_span(
                self._profiler,
                "video",
                "video.materialize.copy_to_cpu",
                {
                    "frame_index": int(frame.frame_index),
                    "video_time_ms": int(frame.video_time_ms),
                },
            ):
                return frame.materialize_image()

        return await run_profiled_executor(
            self._executor,
            materialize,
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
        await shutdown_executor(self._executor, cancel_futures=False)

    def _next_sync(self) -> Any | None:
        if self._iterator is None:
            if self._frame_indices is not None and getattr(
                self._source, "supports_frame_selection", False
            ):
                frames = self._source.iter_frames(
                    self._path, frame_indices=self._frame_indices, **self._signal_readers
                )
            else:
                frames = self._source.iter_frames(self._path, **self._signal_readers)
            self._iterator = iter(frames)
        try:
            return next(self._iterator)
        except StopIteration:
            return None

    def _next_profiled_sync(self) -> Any | None:
        started_ns = time.perf_counter_ns()
        with profile_span(self._profiler, "video", "video.decode.iterator"):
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
    if callable(getattr(value, "to_dict", None)):
        return value.to_dict()
    if hasattr(value, "__dataclass_fields__"):
        return asdict(value)
    return dict(vars(value))


def _namespace(payload: dict[str, Any]) -> Any:
    from types import SimpleNamespace

    return SimpleNamespace(**payload)


__all__ = ["analyze_offline_core"]
