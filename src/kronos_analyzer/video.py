from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
import logging
from pathlib import Path
import time
from typing import Any, Callable, Iterator, Literal, Sequence

from .character_select import detect_selected_squad_in_dump, extract_students
from .battle_cost_recognition import BattleCostModelLayer
from .config import BURST_SAMPLING_CONFIG, CHARACTER_SELECT_CONFIG, BurstSamplingConfig
from .ocr_engine import OCRFrameTensor, OCREngine, OCRModelPreset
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
ANALYSIS_FRAME_SIZE = (1080, 1920)


@dataclass(frozen=True, slots=True)
class FrameSignals:
    """Per-frame dim signals the decoder reads in its one host sync per batch."""

    auto_goldness: float | None
    hud_luma: float | None


@dataclass(frozen=True)
class VideoFrame:
    frame_index: int
    video_time_ms: int
    image_name: str
    image_array: Any | None = None
    rgb_tensor: Any | None = field(default=None, repr=False, compare=False)
    luma: float | None = None
    # Set only when the caller passed signal readers to ``iter_frames``.
    signals: FrameSignals | None = None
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

    def detector_input(self) -> Any:
        """Return the tensor-resident RGB frame when decoding supplied one."""
        if self.rgb_tensor is not None:
            return OCRFrameTensor(self.rgb_tensor, channel_order="rgb")
        return self.materialize_image()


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


class TorchCodecVideoSource:
    """Sequential tensor-resident video source backed by TorchCodec."""

    def __init__(
        self,
        decoder_factory: Callable[..., Any] | None = None,
        *,
        device: str = "cpu",
        decode_batch_size: int = 8,
        num_ffmpeg_threads: int = 0,
        target_size: tuple[int, int] = ANALYSIS_FRAME_SIZE,
    ) -> None:
        if decode_batch_size <= 0:
            raise ValueError("decode_batch_size must be positive")
        if num_ffmpeg_threads < 0:
            raise ValueError("num_ffmpeg_threads must be non-negative")
        if len(target_size) != 2 or any(dimension <= 0 for dimension in target_size):
            raise ValueError("target_size must contain positive height and width")
        self._decoder_factory = decoder_factory
        self._device = device
        self._decode_batch_size = decode_batch_size
        self._num_ffmpeg_threads = num_ffmpeg_threads
        self._target_size = tuple(int(dimension) for dimension in target_size)

    # The offline analyzer may ask for a sparse, sorted subset of frames.
    supports_frame_selection = True
    # ...and may hand over its AUTO/HUD readers so their reads join the batch sync.
    supports_frame_signals = True

    def iter_frames(
        self,
        video_path: Path,
        frame_indices: Sequence[int] | None = None,
        *,
        auto_button_config: Any | None = None,
        hud_tracker: Any | None = None,
    ) -> Iterator[VideoFrame]:
        """Yield every frame, or only ``frame_indices`` (in ascending order).

        With ``auto_button_config`` and ``hud_tracker``, each frame also carries
        ``signals``. The tracker is then advanced here, in frame order, on the
        decode thread; the caller must not read frames with it as well.
        """

        if not video_path.is_file():
            raise FileNotFoundError(f"Video input not found: {video_path}")

        decoder = self._create_decoder(video_path)
        frame_count = len(decoder)
        logger.info(
            "Opened video %s with TorchCodec: device=%s, frames=%d, decode_batch_size=%d, selected=%s",
            video_path,
            self._device,
            frame_count,
            self._decode_batch_size,
            "all" if frame_indices is None else len(frame_indices),
        )

        decoded_count = 0
        if frame_indices is None:
            chunks = (
                list(range(start, min(start + self._decode_batch_size, frame_count)))
                for start in range(0, frame_count, self._decode_batch_size)
            )
        else:
            selected = sorted({index for index in frame_indices if 0 <= index < frame_count})
            chunks = (
                selected[start : start + self._decode_batch_size]
                for start in range(0, len(selected), self._decode_batch_size)
            )
        for chunk in chunks:
            if frame_indices is None:
                batch = decoder.get_frames_in_range(chunk[0], chunk[-1] + 1)
            else:
                batch = decoder.get_frames_at(chunk)
            if len(batch) != len(chunk):
                raise ValueError(
                    f"TorchCodec returned {len(batch)} frames for {len(chunk)} requested "
                    f"from frame {chunk[0]} in {video_path}"
                )
            frames = [
                VideoFrame(
                    frame_index=frame_index,
                    video_time_ms=_seconds_to_ms(batch.pts_seconds[offset]),
                    image_name=f"{video_path.stem}.frame_{frame_index:06d}.png",
                    rgb_tensor=frame_tensor,
                    _image_loader=lambda tensor=frame_tensor: _torchcodec_tensor_to_bgr(tensor),
                )
                for offset, frame_index in enumerate(chunk)
                for frame_tensor in (
                    _resize_video_frame_tensor(batch.data[offset], self._target_size),
                )
            ]
            # One device sync per batch; the base pass records every frame's luma
            # (and, with readers, its AUTO goldness and HUD patch).
            if auto_button_config is not None and hud_tracker is not None:
                lumas, signals = _batch_luma_and_signals(
                    batch.data, frames, auto_button_config, hud_tracker
                )
            else:
                lumas, signals = _batch_luma(batch.data, len(batch)), [None] * len(frames)
            for frame, luma, frame_signals in zip(frames, lumas, signals, strict=True):
                decoded_count += 1
                yield replace(frame, luma=luma, signals=frame_signals)
        logger.info("Decoded %d frames from %s", decoded_count, video_path.name)

    def _create_decoder(self, video_path: Path) -> Any:
        decoder_options = {
            "dimension_order": "NHWC",
            "device": self._device,
            "num_ffmpeg_threads": self._num_ffmpeg_threads,
            "seek_mode": "exact",
        }
        if self._decoder_factory is not None:
            return self._decoder_factory(video_path, **decoder_options)

        from torchcodec.decoders import VideoDecoder, set_cuda_backend

        if str(self._device).startswith("cuda"):
            # TorchCodec 0.12+ defaults to its faster CUDA backend. On native
            # Windows that backend corrupts VP9 YUV420p colors and can repeat
            # early timestamps. The FFmpeg CUDA backend still decodes through
            # NVDEC, returns CUDA tensors, and matches CPU output.
            logger.info("Using TorchCodec FFmpeg CUDA backend")
            try:
                with set_cuda_backend("ffmpeg"):
                    return VideoDecoder(video_path, **decoder_options)
            except RuntimeError as exc:
                logger.warning("CUDA video decoder initialization failed; falling back to CPU for %s: %s", video_path, exc)
                decoder_options["device"] = "cpu"
                self._device = "cpu"
        return VideoDecoder(
            video_path,
            **decoder_options,
        )


def create_video_source(device: str = "auto") -> TorchCodecVideoSource:
    if device not in {"auto", "cpu", "cuda"}:
        raise ValueError(f"Unsupported video decoder device: {device}")
    if device == "auto":
        try:
            import torch

            device = "cuda" if torch.cuda.is_available() else "cpu"
        except Exception as exc:
            logger.warning(
                "Unable to inspect CUDA for automatic video decoding; using CPU: %s",
                exc,
            )
            device = "cpu"
    logger.info("Selected TorchCodec decoder device=%s", device)
    return TorchCodecVideoSource(device=device)


def _batch_luma(data: Any, count: int) -> list[float | None]:
    """Mean Rec.601 luma per NHWC RGB frame, on a strided pixel subsample."""

    try:
        import torch
    except ImportError:
        return [None] * count
    if not isinstance(data, torch.Tensor) or data.ndim != 4 or data.shape[-1] < 3:
        return [None] * count
    return [float(value) for value in _batch_luma_tensor(data).tolist()]


def _batch_luma_tensor(data: Any) -> Any:
    import torch

    from .hud_anchor import luma_weights

    sample = data[:, ::4, ::4, :3].to(dtype=torch.float32)
    return (sample * luma_weights(data.device)).sum(dim=-1).mean(dim=(1, 2))


def _batch_luma_and_signals(
    data: Any,
    frames: Sequence[VideoFrame],
    auto_button_config: Any,
    hud_tracker: Any,
) -> tuple[list[float | None], list[FrameSignals]]:
    """Luma, AUTO goldness and HUD patches for one batch, read back in one sync.

    AUTO and HUD are read with one set of device ops for the whole batch
    (``tensor_auto_goldness_values``, ``tensor_luma_regions``), equal bit for
    bit to the per-frame readers (``frame_auto_goldness``,
    ``HudAnchorTracker.read``). HUD patches are cut at the tracker's box as of
    the batch start, and the tracker re-reads any frame for which that box is stale.
    """

    import torch

    from .burst_sampling import tensor_auto_goldness_values
    from .hud_anchor import tensor_luma_regions

    if not isinstance(data, torch.Tensor) or data.ndim != 4 or data.shape[-1] < 3:
        # No luma means the caller records nothing for these frames, as before.
        return [None] * len(frames), [None] * len(frames)
    tensors = [frame.rgb_tensor for frame in frames]
    parts = [_batch_luma_tensor(data)]
    auto_values = tensor_auto_goldness_values(tensors, auto_button_config)
    if auto_values is not None:
        parts.append(auto_values)
    hud_box = hud_tracker.box
    patch_shape = None
    if hud_box is not None:
        x, y, width, height = hud_box
        patches = tensor_luma_regions(tensors, x, y, x + width, y + height)
        patch_shape = tuple(patches.shape[1:])
        parts.append(patches.reshape(-1))
    host = torch.cat([part.to(device=data.device) for part in parts]).cpu().numpy()

    count = len(frames)
    lumas = [float(value) for value in host[:count]]
    offset = count
    if auto_values is not None:
        auto_goldness = [float(value) for value in host[offset : offset + count]]
        offset += count
    else:
        auto_goldness = [None] * count
    hud_patches = (
        host[offset:].reshape((count, *patch_shape)) if patch_shape is not None else [None] * count
    )
    signals = [
        FrameSignals(
            auto_goldness=auto_goldness[index],
            hud_luma=hud_tracker.read(frame, patch=hud_patches[index], patch_box=hud_box),
        )
        for index, frame in enumerate(frames)
    ]
    return lumas, signals


def _resize_video_frame_tensor(frame_tensor: Any, size: tuple[int, int]) -> Any:
    """Fit into the analysis canvas without stretching or cropping the image.

    Frames are resized one at a time: a batched resize launches fewer kernels
    but its float intermediate no longer fits in L2, and costs more GPU time.
    """

    if tuple(int(value) for value in frame_tensor.shape[:2]) == size:
        return frame_tensor
    import torch
    from torch.nn import functional

    tensor = (
        frame_tensor
        if isinstance(frame_tensor, torch.Tensor)
        else torch.as_tensor(frame_tensor)
    )
    if tensor.ndim != 3 or tensor.shape[-1] != 3:
        raise ValueError("TorchCodec video frames must be HWC with three channels")
    source_height, source_width = (int(value) for value in frame_tensor.shape[:2])
    scale = min(size[0] / source_height, size[1] / source_width)
    fitted_size = (max(1, round(source_height * scale)), max(1, round(source_width * scale)))
    resized = functional.interpolate(
        tensor.permute(2, 0, 1).unsqueeze(0).to(dtype=torch.float32),
        size=fitted_size,
        mode="bilinear",
        align_corners=False,
        antialias=True,
    )
    pad_height, pad_width = size[0] - fitted_size[0], size[1] - fitted_size[1]
    if pad_height or pad_width:
        # Zero padding would only copy the whole frame.
        resized = functional.pad(resized, (pad_width // 2, pad_width - pad_width // 2,
                                          pad_height // 2, pad_height - pad_height // 2))
    return (
        resized.round_()
        .clamp_(0, 255)
        .to(dtype=torch.uint8)[0]
        .permute(1, 2, 0)
        .contiguous()
    )


def analyze_video(
    *,
    video_path: Path,
    engine: OCREngine,
    raid_skill_analyzer: RaidSkillAnalyzer,
    battle_cost_classifier: BattleCostModelLayer | None = None,
    cost_gauge_flash_experiment: bool = False,
    mobile_ocr_batch_size: int = 8,
    raid_skill_yolo_batch_size: int = 8,
    raid_skill_arcface_batch_size: int = 32,
    timer_ctc_policy: str = "shadow",
    analysis_path: Path,
    raid_boss: str = "Decagrammaton: Binah",
    video_source: TorchCodecVideoSource | None = None,
    pipeline_profile_path: Path | None = None,
    burst_sampling: BurstSamplingConfig | None = BURST_SAMPLING_CONFIG,
) -> VideoAnalysisResult:
    from .raid_boss_catalog import resolve_raid_boss

    from .downstream import require_supported_cost_boss
    require_supported_cost_boss(raid_boss)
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
        burst_sampling=burst_sampling,
    )
    from .cost_gauge_tracker import CostGaugeTracker

    raid_tracker = RaidTracker(
        cost_gauge_tracker=CostGaugeTracker(flash_experiment=cost_gauge_flash_experiment),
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
    # The auxiliary layers are transferred to their dedicated worker threads
    # below.  They must stay live here: recreating worker-side layers doubles
    # TensorRT residency on small GPUs.  Each owner explicitly releases its
    # transferred runtime session during pipeline cleanup.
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
            raid_skill_yolo_batch_size=raid_skill_yolo_batch_size,
            raid_skill_arcface_batch_size=raid_skill_arcface_batch_size,
            timer_ctc_policy=timer_ctc_policy,
            pipeline_profiler=pipeline_profiler,
            burst_sampling=burst_sampling,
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
    video_source: TorchCodecVideoSource | None = None,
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
    frame_brightness: float | None = None,
    precomputed_inference: bool = False,
) -> SceneObservation | None:
    from .cli import detect_scene

    scene = detected_scene if detected_scene is not None else detect_scene(dump)
    if scene is None:
        return None

    if scene in {"character_select", "result"} and raid_tracker is not None:
        # Authoritative non-raid boundary: forget held HP/timer/cost state (and
        # the cost gauge lock) so a stale total from a previous team or a
        # misread transition frame cannot carry into the next team.  This is
        # the reduce-side twin of the prepare tracker's reset in the offline
        # pipeline.
        raid_tracker.reset_scene_epoch()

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
        squad = detect_selected_squad_in_dump(dump, image_array, CHARACTER_SELECT_CONFIG)
        if diagnostic_sink is not None:
            from .analysis_diagnostics import build_character_select_diagnostics

            diagnostic_sink.update(
                build_character_select_diagnostics(
                    dump, star_results=star_results, squad_selection=squad
                )
            )
        return SceneObservation(
            frame_index=frame_index,
            video_time_ms=video_time_ms,
            scene="character_select",
            students=students,
            selected_squad=squad.selected_squad,
        )

    if scene == "raid":
        raid = (
            raid_tracker.extract(
                dump,
                image_array,
                engine,
                frame_index=frame_index,
                video_time_ms=video_time_ms,
                frame_brightness=frame_brightness,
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
            if raid_tracker is not None and "cost_gauge" in raid_tracker.last_field_diagnostics:
                diagnostic_sink["cost_gauge"] = raid_tracker.last_field_diagnostics["cost_gauge"]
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
            "selected_squad": observation.selected_squad,
        }
    elif observation.scene == "raid":
        payload = asdict(observation.raid) if observation.raid is not None else None
        if payload is not None:
            payload["skills"] = [skill.to_dict() for skill in observation.raid.skills]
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


def _seconds_to_ms(seconds: Any) -> int:
    """Convert a Torch/TorchCodec scalar timestamp into integral milliseconds."""
    item = getattr(seconds, "item", None)
    if callable(item):
        seconds = item()
    return int(round(float(seconds) * 1000.0))


def _torchcodec_tensor_to_bgr(tensor: Any) -> Any:
    """Materialize one NHWC TorchCodec RGB tensor as a contiguous BGR image."""
    import numpy as np

    if len(tensor.shape) != 3 or tensor.shape[-1] != 3:
        raise ValueError(
            "TorchCodec must return an NHWC RGB frame with three channels; "
            f"got shape {tuple(tensor.shape)}"
        )
    # Reorder channels on the device: a contiguous transfer is ~14x faster
    # than reversing a strided host array after the copy.
    return np.ascontiguousarray(tensor.detach().flip(-1).contiguous().cpu().numpy())


def _elapsed_ms(started: float) -> float:
    return (time.perf_counter() - started) * 1000.0
