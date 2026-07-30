from __future__ import annotations

from dataclasses import asdict, dataclass, field
from fractions import Fraction
import logging
from pathlib import Path
import time
from typing import Any, Callable, Iterator, Literal

from .character_select import extract_students
from .battle_cost_recognition import BattleCostModelLayer
from .config import CHARACTER_SELECT_CONFIG
from .ocr_engine import OCREngine, OCRModelPreset
from .raid import extract_raid_fields
from .analysis_store import VideoAnalysisStore
from .raid_skill_postprocessing import (
    select_stable_raid_skill_x_slots,
)
from .raid_skills import RaidSkillAnalyzer
from .raid_tracker import RaidTracker
from .result import extract_result_fields
from .schemas import OCRDump
from .session_aggregator import SceneObservation

SceneName = Literal[
    "character_select",
    "raid",
    "raid_pause",
    "raid_notification",
    "result",
]
logger = logging.getLogger(__name__)
PROGRESS_LOG_INTERVAL = 100
ANALYSIS_FPS = 5
ANALYSIS_FRAME_INTERVAL_MS = int(round(1000 / ANALYSIS_FPS))


@dataclass(frozen=True)
class VideoFrame:
    frame_index: int
    video_time_ms: int
    image_name: str
    image_array: Any | None = None
    _image_loader: Callable[[], Any] | None = field(
        default=None,
        repr=False,
        compare=False,
    )

    def materialize_image(self) -> Any:
        if self.image_array is not None:
            return self.image_array
        if self._image_loader is None:
            raise ValueError(f"Video frame has no image data: {self.image_name}")
        return self._image_loader()


@dataclass
class VideoAnalysisEvent:
    frame_index: int
    video_time_ms: int
    scene: SceneName | None
    scene_payload: dict[str, Any] | None
    combined_text: str


@dataclass
class VideoAnalysisResult:
    analysis_path: str | None
    decoded_frame_count: int
    sampled_frame_count: int
    resolved_event_count: int
    skill_detection_count: int


class PyAVVideoSource:
    def __init__(self, opener: Callable[[str], Any] | None = None):
        self._opener = opener

    def iter_frames(self, video_path: Path) -> Iterator[VideoFrame]:
        if not video_path.is_file():
            raise FileNotFoundError(f"Video input not found: {video_path}")

        with self._open_container(video_path) as container:
            streams = getattr(container, "streams", None)
            video_streams = list(getattr(streams, "video", [])) if streams is not None else []
            if not video_streams:
                raise ValueError(f"No video stream found in {video_path}")
            stream = video_streams[0]
            frame_duration_ms = _frame_duration_ms_from_rate(getattr(stream, "average_rate", None))
            logger.info(
                "Opened video %s with PyAV: average_rate=%s, fallback_frame_duration_ms=%s",
                video_path,
                getattr(stream, "average_rate", None),
                frame_duration_ms,
            )

            previous_time_ms: int | None = None
            decoded_count = 0
            for frame_index, frame in enumerate(container.decode(video=0)):
                pts = getattr(frame, "pts", None)
                if pts is not None:
                    video_time_ms = _pts_to_ms(pts, getattr(frame, "time_base", None))
                elif frame_index == 0:
                    video_time_ms = 0
                    logger.info("Frame %d in %s has no pts; using 0ms", frame_index, video_path.name)
                else:
                    if frame_duration_ms is None or previous_time_ms is None:
                        raise ValueError(
                            f"Frame timestamp missing without recoverable frame-rate fallback in {video_path}"
                        )
                    video_time_ms = previous_time_ms + frame_duration_ms
                    logger.info(
                        "Frame %d in %s has no pts; using fallback timestamp %dms",
                        frame_index,
                        video_path.name,
                        video_time_ms,
                    )

                previous_time_ms = video_time_ms
                decoded_count += 1
                yield VideoFrame(
                    frame_index=frame_index,
                    video_time_ms=video_time_ms,
                    image_name=f"{video_path.stem}.frame_{frame_index:06d}.png",
                    _image_loader=lambda frame=frame: frame.to_ndarray(format="bgr24"),
                )
            logger.info("Decoded %d frames from %s", decoded_count, video_path.name)

    def _open_container(self, video_path: Path) -> Any:
        if self._opener is not None:
            return self._opener(str(video_path))

        import av

        return av.open(str(video_path))


def create_video_source() -> PyAVVideoSource:
    return PyAVVideoSource()


def analyze_video(
    *,
    video_path: Path,
    engine: OCREngine,
    raid_skill_analyzer: RaidSkillAnalyzer,
    battle_cost_classifier: BattleCostModelLayer | None = None,
    mobile_ocr_batch_size: int = 8,
    analysis_path: Path,
    raid_boss: str = "Decagrammaton: Binah",
    video_source: PyAVVideoSource | None = None,
    pipeline_profile_path: Path | None = None,
) -> VideoAnalysisResult:
    from .raid_boss_catalog import resolve_raid_boss

    boss = resolve_raid_boss(raid_boss)
    analysis_store = VideoAnalysisStore(
        output_path=analysis_path,
        source_video_path=video_path,
        analysis_fps=ANALYSIS_FPS,
        artifacts=raid_skill_analyzer.artifact_metadata(),
        config=raid_skill_analyzer.config,
        battle_cost_artifact=(
            battle_cost_classifier.artifact_metadata()
            if battle_cost_classifier is not None
            else None
        ),
        raid_boss=boss.label,
    )
    raid_tracker = RaidTracker(
        skill_analyzer=raid_skill_analyzer,
        cost_classifier=battle_cost_classifier,
        cost_source="classifier",
        timer_max_ms=boss.timer_max_ms,
    )
    from .pipeline_profiler import PipelineProfiler, profile_span

    pipeline_profiler = (
        PipelineProfiler(pipeline_profile_path)
        if pipeline_profile_path is not None
        else None
    )
    # Metadata has already been copied into the store. Runtime sessions are
    # recreated, used, and destroyed inside their dedicated worker threads.
    release_skills = getattr(
        raid_skill_analyzer,
        "release_runtime_sessions",
        None,
    )
    if callable(release_skills):
        release_skills()
    release_cost = getattr(
        battle_cost_classifier,
        "release_runtime_session",
        None,
    )
    if callable(release_cost):
        release_cost()
    try:
        from .offline_analyzer import analyze_offline_core

        result = analyze_offline_core(
            video_path=video_path,
            engine=engine,
            raid_tracker=raid_tracker,
            analysis_store=analysis_store,
            video_source=video_source or create_video_source(),
            analysis_frame_interval_ms=ANALYSIS_FRAME_INTERVAL_MS,
            mobile_ocr_batch_size=mobile_ocr_batch_size,
            pipeline_profiler=pipeline_profiler,
        )
        with profile_span(
            pipeline_profiler,
            "phase",
            "canonical_finalize",
        ):
            finalized_path = analysis_store.finalize()
    except BaseException:
        analysis_store.abort()
        if pipeline_profiler is not None:
            pipeline_profiler.finalize(success=False)
        raise
    if pipeline_profiler is not None:
        pipeline_profiler.finalize(success=True)
    result.analysis_path = str(finalized_path)
    return result


def _analyze_video_core(
    *,
    video_path: Path,
    engine: OCREngine,
    raid_tracker: RaidTracker,
    analysis_store: VideoAnalysisStore,
    video_source: PyAVVideoSource | None = None,
) -> VideoAnalysisResult:
    source = video_source or create_video_source()
    observations: list[SceneObservation] = []
    decoded_frame_count = 0
    analyzed_frame_count = 0
    skill_detection_count = 0
    next_sample_time_ms: int | None = None
    previous_detected_scene: SceneName | None = None

    for frame in source.iter_frames(video_path):
        decoded_frame_count += 1
        if next_sample_time_ms is None:
            next_sample_time_ms = frame.video_time_ms
        if frame.video_time_ms < next_sample_time_ms:
            continue
        next_sample_time_ms = frame.video_time_ms + ANALYSIS_FRAME_INTERVAL_MS
        analyzed_frame_count += 1
        image_array = frame.materialize_image()
        if decoded_frame_count == 1 or decoded_frame_count % PROGRESS_LOG_INTERVAL == 0:
            logger.info(
                "Processing sampled frame=%d time_ms=%d analyzed_frames=%d retained_observations=%d",
                frame.frame_index,
                frame.video_time_ms,
                analyzed_frame_count,
                len(observations),
            )
        frame_started = time.perf_counter()
        ocr_ms = 0.0
        scene_detection_ms = 0.0
        scene_processing_ms = 0.0
        detected_scene: SceneName | None = None
        detection: Any = None
        scene_diagnostics: dict[str, Any] = {}
        try:
            # Compatibility-only synchronous core follows the same primary-pass
            # policy as the offline runtime: full-frame OCR is always mobile.
            model_preset: OCRModelPreset = "mobile"
            stage_started = time.perf_counter()
            run = engine.run(image_array, frame.image_name, model_preset=model_preset)
            ocr_ms += _elapsed_ms(stage_started)
            from .cli import detect_scene_details, format_scene_detection_reason, summarize_combined_text

            stage_started = time.perf_counter()
            detection = detect_scene_details(run.dump)
            scene_detection_ms += _elapsed_ms(stage_started)
            detected_scene = detection.scene
            if detection.scene != previous_detected_scene:
                logger.info(
                    "Scene changed at frame=%d time_ms=%d from=%s to=%s because %s text_excerpt=%r",
                    frame.frame_index,
                    frame.video_time_ms,
                    previous_detected_scene or "none",
                    detection.scene or "none",
                    format_scene_detection_reason(detection),
                    summarize_combined_text(run.dump.combined_text),
                )
                if detection.scene in {"character_select", "result"}:
                    raid_tracker.reset_scene_epoch()
                previous_detected_scene = detection.scene
            stage_started = time.perf_counter()
            observation = build_scene_observation(
                frame_index=frame.frame_index,
                video_time_ms=frame.video_time_ms,
                dump=run.dump,
                image_array=image_array,
                engine=engine,
                image_stem=Path(frame.image_name).stem,
                detected_scene=detection.scene,
                raid_tracker=raid_tracker,
                model_preset=model_preset if detection.scene == "character_select" else None,
                diagnostic_sink=scene_diagnostics,
            )
            scene_processing_ms = _elapsed_ms(stage_started)
        except Exception as exc:
            logger.info(
                "Frame timing frame=%d time_ms=%d scene=%s status=error "
                "ocr_ms=%.3f scene_detection_ms=%.3f scene_processing_ms=%.3f total_ms=%.3f",
                frame.frame_index,
                frame.video_time_ms,
                detected_scene or "none",
                ocr_ms,
                scene_detection_ms,
                scene_processing_ms,
                _elapsed_ms(frame_started),
            )
            raise RuntimeError(
                f"Video analysis failed at frame={frame.frame_index} "
                f"time_ms={frame.video_time_ms} image={frame.image_name}"
            ) from exc
        if observation is not None:
            observations.append(observation)
            logger.info(
                "Scene hit at frame=%d time_ms=%d scene=%s",
                observation.frame_index,
                observation.video_time_ms,
                observation.scene,
            )
        event_payload = (
            build_video_analysis_event(
                observation=observation,
                combined_text=run.dump.combined_text,
            ).scene_payload
            if observation is not None
            else None
        )
        if event_payload is not None and observation is not None and observation.scene == "raid":
            event_payload = dict(event_payload)
            event_payload.pop("skills", None)
        frame_detections = (
            raid_tracker.last_frame_detections
            if observation is not None and observation.scene == "raid"
            else ()
        )
        skill_detection_count += len(frame_detections)
        analysis_store.append_event(
            frame_index=frame.frame_index,
            video_time_ms=frame.video_time_ms,
            image_name=frame.image_name,
            scene=observation.scene if observation is not None else None,
            scene_detection=(
                asdict(detection)
                if hasattr(detection, "__dataclass_fields__")
                else dict(vars(detection))
            ),
            combined_text=run.dump.combined_text,
            scene_payload=event_payload,
            ocr_lines=run.dump.lines,
            scene_diagnostics=scene_diagnostics or None,
            detections=frame_detections,
            frame_brightness=(observation.raid.frame_brightness if observation is not None and observation.raid is not None else None),
            brightness_state=(observation.raid.brightness_state if observation is not None and observation.raid is not None else None),
            brightness_darkened_triggered=(observation.raid.brightness_darkened_triggered if observation is not None and observation.raid is not None else False),
            brightness_recovery_triggered=(observation.raid.brightness_recovery_triggered if observation is not None and observation.raid is not None else False),
        )
        logger.info(
            "Frame timing frame=%d time_ms=%d scene=%s status=ok retained=%s "
            "ocr_ms=%.3f scene_detection_ms=%.3f scene_processing_ms=%.3f total_ms=%.3f",
            frame.frame_index,
            frame.video_time_ms,
            detected_scene or "none",
            "yes" if observation is not None else "no",
            ocr_ms,
            scene_detection_ms,
            scene_processing_ms,
            _elapsed_ms(frame_started),
        )

    selection_config = (
        raid_tracker.skill_analyzer.config
        if raid_tracker.skill_analyzer is not None
        else None
    )
    selection_summary = (
        select_stable_raid_skill_x_slots(observations, selection_config)
        if selection_config is not None
        else select_stable_raid_skill_x_slots(observations)
    )
    analysis_store.apply_selection(selection_summary)

    logger.info(
        "Video %s analyzed: decoded_frames=%d, analyzed_frames=%d, retained_observations=%d",
        video_path.name,
        decoded_frame_count,
        analyzed_frame_count,
        len(observations),
    )
    return VideoAnalysisResult(
        analysis_path=None,
        decoded_frame_count=decoded_frame_count,
        sampled_frame_count=analyzed_frame_count,
        resolved_event_count=len(observations),
        skill_detection_count=skill_detection_count,
    )


def build_scene_observation(
    *,
    frame_index: int,
    video_time_ms: int,
    dump: OCRDump,
    image_array: Any,
    engine: OCREngine,
    image_stem: str,
    detected_scene: SceneName | None = None,
    raid_tracker: RaidTracker | None = None,
    model_preset: OCRModelPreset | None = None,
    diagnostic_sink: dict[str, Any] | None = None,
    cost_decision: Any = None,
    skill_detections: Any = None,
    precomputed_inference: bool = False,
) -> SceneObservation | None:
    from .cli import detect_scene

    scene = detected_scene if detected_scene is not None else detect_scene(dump)
    if scene is None:
        return None

    if scene == "character_select":
        students, star_results = extract_students(
            dump=dump,
            image_array=image_array,
            image_stem=image_stem,
            output_dir=None,
            engine=engine,
            config=CHARACTER_SELECT_CONFIG,
            model_preset=model_preset,
        )
        if diagnostic_sink is not None:
            from .analysis_diagnostics import build_character_select_diagnostics

            diagnostic_sink.update(
                build_character_select_diagnostics(dump, star_results=star_results)
            )
        return SceneObservation(
            frame_index=frame_index,
            video_time_ms=video_time_ms,
            scene="character_select",
            students=students,
        )

    if scene == "raid":
        raid = (
            raid_tracker.extract(
                dump,
                image_array,
                engine,
                frame_index=frame_index,
                video_time_ms=video_time_ms,
                **(
                    {
                        "cost_decision": cost_decision,
                        "skill_detections": skill_detections or (),
                    }
                    if precomputed_inference
                    else {}
                ),
            )
            if raid_tracker is not None
            else extract_raid_fields(dump)
        )
        observation = SceneObservation(
            frame_index=frame_index,
            video_time_ms=video_time_ms,
            scene="raid",
            raid=raid,
            ocr_lines=tuple(dump.lines),
            ocr_evidence_available=True,
        )
        if diagnostic_sink is not None:
            from .analysis_diagnostics import build_raid_diagnostics

            diagnostic_sink.update(
                build_raid_diagnostics(
                    dump,
                    raid,
                    field_evidence=(
                        raid_tracker.last_field_diagnostics
                        if raid_tracker is not None
                        else None
                    ),
                )
            )
            if raid_tracker is not None and raid_tracker.last_field_diagnostics:
                attempted_fallbacks = {
                    name: evidence
                    for name, evidence in raid_tracker.last_field_diagnostics.items()
                    if evidence.get("attempted")
                }
                if attempted_fallbacks:
                    diagnostic_sink["fallbacks"] = attempted_fallbacks
        return observation

    if scene == "raid_pause":
        return SceneObservation(
            frame_index=frame_index,
            video_time_ms=video_time_ms,
            scene="raid_pause",
        )

    if scene == "raid_notification":
        return SceneObservation(
            frame_index=frame_index,
            video_time_ms=video_time_ms,
            scene="raid_notification",
        )

    if scene == "result":
        observation = SceneObservation(
            frame_index=frame_index,
            video_time_ms=video_time_ms,
            scene="result",
            result=extract_result_fields(dump),
        )
        if diagnostic_sink is not None and observation.result is not None:
            from .analysis_diagnostics import build_result_diagnostics

            diagnostic_sink.update(build_result_diagnostics(dump, observation.result))
        return observation

    return None


def build_video_analysis_event(
    *,
    observation: SceneObservation,
    combined_text: str,
) -> VideoAnalysisEvent:
    if observation.scene == "character_select":
        payload: dict[str, Any] | None = {
            "students": [asdict(student) for student in observation.students or []],
        }
    elif observation.scene == "raid":
        payload = asdict(observation.raid) if observation.raid is not None else None
    elif observation.scene == "raid_pause":
        payload = {"paused": True}
    elif observation.scene == "raid_notification":
        payload = {"notification": True}
    elif observation.scene == "result":
        payload = asdict(observation.result) if observation.result is not None else None
    else:
        payload = None

    return VideoAnalysisEvent(
        frame_index=observation.frame_index,
        video_time_ms=observation.video_time_ms,
        scene=observation.scene,
        scene_payload=payload,
        combined_text=combined_text,
    )


def _pts_to_ms(pts: int, time_base: Fraction | float | None) -> int:
    if time_base is None:
        raise ValueError("Missing frame time_base for timestamped video analysis")
    return int(round(float(pts * time_base) * 1000.0))


def _frame_duration_ms_from_rate(rate: Fraction | float | None) -> int | None:
    if rate is None:
        return None
    rate_value = float(rate)
    if rate_value <= 0:
        return None
    return int(round(1000.0 / rate_value))


def _elapsed_ms(started: float) -> float:
    return (time.perf_counter() - started) * 1000.0
