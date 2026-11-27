"""Post-analysis burst sampling.

A skill use dims the whole frame while a card is held; when the dim ends the
card leaves, cost is deducted and a replacement card slides in. The base pass
records every decoded frame's luma. Once it has finished, this module finds
dim ends offline and plans extra frames right after each one.

Planning after the base pass lets it use the scenes and battle timer the base
pass resolved: a PAUSE menu opening while a card is held looks like a dim
ending to luma alone, but the base pass knows the battle was paused.

Pure Python: luma, scenes and timer readings are supplied by the caller.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from functools import lru_cache
from importlib.resources import files
import json
import math
from typing import Any, Iterable, Sequence

from .config import BURST_SAMPLING_CONFIG, BurstSamplingConfig


@dataclass(frozen=True, slots=True)
class LumaSample:
    frame_index: int
    video_time_ms: int
    luma: float
    # Pause-button brightness (``hud_anchor.py``); None where the button was not read.
    hud_luma: float | None = None


@dataclass(frozen=True, slots=True)
class BaseFrame:
    """A base-pass frame and its detected scene (None when unidentified)."""

    frame_index: int
    video_time_ms: int
    scene: str | None


@dataclass(frozen=True, slots=True)
class TimerReading:
    """A valid base-pass battle-timer reading (counts down in game time)."""

    video_time_ms: int
    timer_ms: int


@dataclass(frozen=True, slots=True)
class DimSpan:
    start_ms: int
    end_ms: int
    level: float
    low: float


@dataclass(frozen=True, slots=True)
class BurstPlan:
    dims: tuple[DimSpan, ...]
    frame_indices: tuple[int, ...]
    pause_spans: tuple[tuple[int, int], ...]
    eligible_frames: int

    @property
    def dim_ends_ms(self) -> tuple[int, ...]:
        return tuple(dim.end_ms for dim in self.dims)


def pause_spans(
    base_frames: Sequence[BaseFrame],
    timer: Sequence[TimerReading],
    config: BurstSamplingConfig = BURST_SAMPLING_CONFIG,
) -> list[tuple[int, int]]:
    """Merged video-time spans where the battle is paused.

    A pause-scene base frame covers half the gap to each neighbour plus a pad
    (the bright PAUSE menu fades in and out). A battle timer that barely moves
    across a long stretch of video is paused too, even if OCR missed the menu.
    """

    spans: list[tuple[int, int]] = []
    pause = set(config.pause_scenes)
    for position, frame in enumerate(base_frames):
        if frame.scene not in pause:
            continue
        time = frame.video_time_ms
        low = (base_frames[position - 1].video_time_ms + time) // 2 if position else time
        high = (
            (time + base_frames[position + 1].video_time_ms) // 2
            if position + 1 < len(base_frames)
            else time
        )
        spans.append((low - config.pause_pad_ms, high + config.pause_pad_ms))
    for before, after in zip(timer, timer[1:]):
        elapsed = after.video_time_ms - before.video_time_ms
        if (
            elapsed >= config.frozen_timer_min_ms
            and abs(after.timer_ms - before.timer_ms) <= config.frozen_timer_max_rate * elapsed
        ):
            spans.append((before.video_time_ms, after.video_time_ms))
    merged: list[list[int]] = []
    for low, high in sorted(spans):
        if merged and low <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], high)
        else:
            merged.append([low, high])
    return [(low, high) for low, high in merged]


def eligible_luma(
    luma: Sequence[LumaSample],
    base_frames: Sequence[BaseFrame],
    spans: Sequence[tuple[int, int]],
    config: BurstSamplingConfig = BURST_SAMPLING_CONFIG,
) -> list[LumaSample]:
    """Frames whose nearest base frame is a raid scene and that are not paused."""

    base_times = [frame.video_time_ms for frame in base_frames]
    span_starts = [low for low, _ in spans]
    result: list[LumaSample] = []
    for sample in luma:
        nearest = _nearest(base_times, sample.video_time_ms)
        if nearest is None or base_frames[nearest].scene != config.raid_scene:
            continue
        span = bisect_right(span_starts, sample.video_time_ms) - 1
        if span >= 0 and sample.video_time_ms <= spans[span][1]:
            continue
        result.append(sample)
    return result


def detect_dims(
    samples: Sequence[LumaSample],
    config: BurstSamplingConfig = BURST_SAMPLING_CONFIG,
) -> list[DimSpan]:
    """Completed dims (those with an end) in eligible, time-ordered luma samples.

    The normal level is two-sided: a high percentile over a wide window seeds
    it, then it is re-estimated from frames outside the detected dims, so a
    long hold cannot drag the level down onto itself.
    """

    if not samples:
        return []
    times = [sample.video_time_ms for sample in samples]
    values = [sample.luma for sample in samples]
    keep = [True] * len(samples)
    level = _rolling_level(
        times,
        values,
        keep,
        window_ms=config.initial_level_window_ms,
        percentile=config.initial_level_percentile,
        step_ms=config.level_step_ms,
    )
    dims = _hysteresis_dims(times, values, level, config)
    for _ in range(config.level_iterations):
        # Exclusion only grows: a shrinking dim cannot pull the level onto it.
        for dim in dims:
            low = bisect_left(times, dim.start_ms - config.dim_exclusion_pad_ms)
            high = bisect_right(times, dim.end_ms + config.dim_exclusion_pad_ms)
            keep[low:high] = [False] * (high - low)
        if not any(keep):
            break
        level = _rolling_level(
            times,
            values,
            keep,
            window_ms=config.level_window_ms,
            percentile=config.level_percentile,
            step_ms=config.level_step_ms,
        )
        dims = _hysteresis_dims(times, values, level, config)
    return dims


def detect_hud_dims(
    samples: Sequence[LumaSample],
    config: BurstSamplingConfig = BURST_SAMPLING_CONFIG,
) -> list[DimSpan]:
    """Completed dims from pause-button brightness, in time-ordered samples that all have it.

    The hold overlay darkens the button to well under half its normal level and
    nothing else does, so a dim is simply ``min_dim_frames`` joined frames below
    ``hud_dim_ratio`` of the normal level, ending at the first of
    ``release_frames`` joined frames back above it. The normal level is a high
    rolling percentile, so frequent holds do not pull it down.
    """

    if not samples:
        return []
    times = [sample.video_time_ms for sample in samples]
    values = [float(sample.hud_luma) for sample in samples]
    level = _rolling_level(
        times,
        values,
        [True] * len(samples),
        window_ms=config.initial_level_window_ms,
        percentile=config.initial_level_percentile,
        step_ms=config.level_step_ms,
    )
    count = len(samples)
    dark = [value < config.hud_dim_ratio * normal for value, normal in zip(values, level)]

    def joined(index: int) -> bool:
        return 0 < index < count and times[index] - times[index - 1] <= config.max_gap_ms

    def run(index: int, length: int, want_dark: bool) -> bool:
        return all(
            index + offset < count
            and (offset == 0 or joined(index + offset))
            and dark[index + offset] == want_dark
            for offset in range(length)
        )

    dims: list[DimSpan] = []
    index = 0
    while index < count:
        if not run(index, config.min_dim_frames, True):
            index += 1
            continue
        start, low, position = index, values[index], index
        while True:
            position += 1
            if not joined(position) or times[position] - times[start] > config.max_dim_ms:
                # A pause, scene cut or overlong stretch: no usable end.
                while position < count and joined(position) and dark[position]:
                    position += 1
                index = position
                break
            if run(position, config.release_frames, False):
                dims.append(DimSpan(start_ms=times[start], end_ms=times[position], level=level[start], low=low))
                index = position + 1
                break
            low = min(low, values[position])
    return dims


def find_dims(
    luma: Sequence[LumaSample],
    base_frames: Sequence[BaseFrame],
    timer: Sequence[TimerReading],
    config: BurstSamplingConfig = BURST_SAMPLING_CONFIG,
) -> tuple[list[tuple[int, int]], list[LumaSample], list[DimSpan]]:
    """Pause spans, eligible luma and the completed dims found in it.

    Dims come from the pause button when enough eligible frames have its
    brightness (``hud_min_coverage``), otherwise from whole-frame luma.
    """

    spans = pause_spans(base_frames, timer, config)
    eligible = eligible_luma(luma, base_frames, spans, config)
    hud = [sample for sample in eligible if sample.hud_luma is not None]
    if hud and len(hud) >= config.hud_min_coverage * len(eligible):
        return spans, eligible, detect_hud_dims(hud, config)
    return spans, eligible, detect_dims(eligible, config)


def valid_timer_readings(observations: Iterable[Any], timer_max_ms: int) -> list[TimerReading]:
    """Valid battle-timer readings of the base-pass observations, in video-time order."""

    from .raid_timer_normalization import resolve_raid_timers

    timer = [
        TimerReading(record.video_time_ms, record.raw_timer_ms)
        for record in resolve_raid_timers(observations, timer_max_ms=timer_max_ms).records
        if record.validation_status == "valid" and record.raw_timer_ms is not None
    ]
    timer.sort(key=lambda reading: reading.video_time_ms)
    return timer


def plan_burst_frames(
    luma: Sequence[LumaSample],
    base_frames: Sequence[BaseFrame],
    timer: Sequence[TimerReading],
    config: BurstSamplingConfig = BURST_SAMPLING_CONFIG,
) -> BurstPlan:
    """Plan frames at ``burst_fps`` covering ``window_game_ms`` after each dim end.

    Game time comes from the base-pass battle timer, falling back to video
    time where no close readings bracket the window. Base frames are not
    repeated, and frames that are paused or whose nearest base-pass scene is
    not raid are never added.
    """

    spans, eligible, dims = find_dims(luma, base_frames, timer, config)
    eligible_indices = {sample.frame_index for sample in eligible}
    base_indices = {frame.frame_index for frame in base_frames}
    all_times = [sample.video_time_ms for sample in luma]
    timer_times = [reading.video_time_ms for reading in timer]
    selected: set[int] = set()
    interval = config.burst_interval_ms
    for dim in dims:
        start_timer = _timer_at(timer, timer_times, dim.end_ms, config)
        step = 0
        while True:
            target = dim.end_ms + step * interval
            step += 1
            elapsed = target - dim.end_ms
            if elapsed > config.max_window_ms:
                break
            target_timer = _timer_at(timer, timer_times, target, config)
            if start_timer is not None and target_timer is not None:
                elapsed = start_timer - target_timer
            if elapsed >= config.window_game_ms:
                break
            nearest = _nearest(all_times, target)
            if nearest is None:
                break
            frame_index = luma[nearest].frame_index
            if frame_index in eligible_indices and frame_index not in base_indices:
                selected.add(frame_index)
    return BurstPlan(
        dims=tuple(dims),
        frame_indices=tuple(sorted(selected)),
        pause_spans=tuple(spans),
        eligible_frames=len(eligible),
    )


def _hysteresis_dims(
    times: Sequence[int],
    values: Sequence[float],
    level: Sequence[float],
    config: BurstSamplingConfig,
) -> list[DimSpan]:
    count = len(times)
    dims: list[DimSpan] = []

    def joined(index: int) -> bool:
        """Whether sample ``index`` continues sample ``index - 1`` without a gap."""
        return 0 < index < count and times[index] - times[index - 1] <= config.max_gap_ms

    def dark(index: int) -> bool:
        return values[index] <= level[index] - config.dim_threshold

    def released(index: int, low: float) -> bool:
        # Release halfway back to the level, held for ``release_frames``.
        for offset in range(config.release_frames):
            position = index + offset
            if position >= count or (offset and not joined(position)):
                return False
            if values[position] < level[position] - (level[position] - low) / 2.0:
                return False
        return True

    index = 0
    while index < count:
        if not dark(index) or not all(
            joined(index + offset) and dark(index + offset)
            for offset in range(1, config.min_dim_frames)
        ):
            index += 1
            continue
        start = index
        low = values[index]
        position = index
        while True:
            position += 1
            if not joined(position):
                # Interrupted by a pause, scene cut or end of data: no usable end.
                index = position
                break
            if times[position] - times[start] > config.max_dim_ms:
                while joined(position) and dark(position):
                    position += 1
                index = position
                break
            if released(position, low):
                dims.append(
                    DimSpan(
                        start_ms=times[start],
                        end_ms=times[position],
                        level=level[start],
                        low=low,
                    )
                )
                index = position + 1
                break
            low = min(low, values[position])
    return dims


def _rolling_level(
    times: Sequence[int],
    values: Sequence[float],
    keep: Sequence[bool],
    *,
    window_ms: int,
    percentile: float,
    step_ms: int,
) -> list[float]:
    """Two-sided rolling percentile of kept values, on anchors interpolated per frame."""

    kept_times = [time for time, flag in zip(times, keep) if flag]
    kept_values = [value for value, flag in zip(values, keep) if flag]
    if not kept_times:
        return [_percentile(sorted(values), percentile)] * len(times)
    half = window_ms / 2.0
    anchors: list[int] = []
    anchor_levels: list[float | None] = []
    anchor = times[0]
    while True:
        low = bisect_left(kept_times, anchor - half)
        high = bisect_right(kept_times, anchor + half)
        anchors.append(anchor)
        anchor_levels.append(
            _percentile(sorted(kept_values[low:high]), percentile) if high > low else None
        )
        if anchor >= times[-1]:
            break
        anchor = min(anchor + step_ms, times[-1])
    filled = _fill_missing(anchor_levels)
    result: list[float] = []
    for time in times:
        position = bisect_right(anchors, time) - 1
        if position + 1 >= len(anchors):
            result.append(filled[-1])
            continue
        left, right = anchors[position], anchors[position + 1]
        weight = (time - left) / (right - left)
        result.append(filled[position] + (filled[position + 1] - filled[position]) * weight)
    return result


def _fill_missing(levels: Sequence[float | None]) -> list[float]:
    """Replace missing anchor levels with the nearest known one."""

    known = [(position, value) for position, value in enumerate(levels) if value is not None]
    result: list[float] = []
    cursor = 0
    for position in range(len(levels)):
        while cursor + 1 < len(known) and abs(known[cursor + 1][0] - position) <= abs(
            known[cursor][0] - position
        ):
            cursor += 1
        result.append(known[cursor][1])
    return result


def _percentile(ordered: Sequence[float], percentile: float) -> float:
    """Linear-interpolated percentile of an ascending sequence (numpy's default)."""

    if not ordered:
        raise ValueError("percentile of an empty sequence")
    rank = (len(ordered) - 1) * percentile / 100.0
    low = math.floor(rank)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


def _nearest(times: Sequence[int], target: float) -> int | None:
    if not times:
        return None
    position = bisect_left(times, target)
    if position == 0:
        return 0
    if position == len(times):
        return len(times) - 1
    return position if times[position] - target < target - times[position - 1] else position - 1


def _timer_at(
    timer: Sequence[TimerReading],
    timer_times: Sequence[int],
    time: float,
    config: BurstSamplingConfig,
) -> float | None:
    """Battle timer interpolated at ``time``; None without close, counting-down readings."""

    position = bisect_right(timer_times, time)
    if position == 0:
        return None
    if position == len(timer):
        return float(timer[-1].timer_ms) if timer_times[-1] == time else None
    before, after = timer[position - 1], timer[position]
    span = after.video_time_ms - before.video_time_ms
    if span > config.max_timer_gap_ms or after.timer_ms > before.timer_ms:
        return None
    weight = (time - before.video_time_ms) / span
    return before.timer_ms + (after.timer_ms - before.timer_ms) * weight


def frame_luma(frame: Any) -> float | None:
    """Mean Rec.601 luma for a decoded frame, if pixels are cheaply available."""
    value = getattr(frame, "luma", None)
    if value is not None:
        return float(value)
    image = getattr(frame, "image_array", None)
    if image is None:
        return None
    import numpy as np

    array = np.asarray(image)
    if array.ndim == 3 and array.shape[2] >= 3:
        sample = array[::4, ::4, :3].astype(np.float32)
        # VideoFrame.image_array is BGR.
        return float((0.114 * sample[..., 0] + 0.587 * sample[..., 1] + 0.299 * sample[..., 2]).mean())
    return float(array[::4, ::4].mean())


@dataclass(frozen=True, slots=True)
class AutoButtonConfig:
    """Fixed UI region of the raid AUTO button, in normalized frame coordinates."""

    x_min: float
    x_max: float
    y_min: float
    y_max: float
    threshold: float


@lru_cache(maxsize=1)
def load_auto_button_config() -> AutoButtonConfig:
    payload = json.loads(
        files("kronos_analyzer").joinpath("data/auto_button_goldness.json").read_text(encoding="utf-8")
    )
    region = payload["region_normalized"]
    return AutoButtonConfig(
        x_min=float(region["x_min"]),
        x_max=float(region["x_max"]),
        y_min=float(region["y_min"]),
        y_max=float(region["y_max"]),
        threshold=float(payload["threshold"]),
    )


def _region_pixels(width: int, height: int, config: AutoButtonConfig) -> tuple[int, int, int, int]:
    x0 = round(config.x_min * width)
    x1 = round(config.x_max * width)
    y0 = round(config.y_min * height)
    y1 = round(config.y_max * height)
    return x0, y0, x1, y1


def _goldness_mean(red: Any, green: Any, blue: Any) -> float:
    # Gold is strongly yellow: red and green high, blue low. AUTO off is grey/white.
    return float((((red + green) * 0.5) - blue).mean())


def auto_button_goldness(
    image_bgr: Any,
    config: AutoButtonConfig | None = None,
) -> float | None:
    """Mean ((R + G) / 2 - B) over the AUTO button region of a BGR frame.

    Gold (AUTO on) scores far above zero; grey or white (AUTO off) scores near
    zero. Returns None when the array is not a 3-channel image.
    """
    import numpy as np

    array = np.asarray(image_bgr)
    if array.ndim != 3 or array.shape[2] < 3:
        return None
    config = config or load_auto_button_config()
    height, width = array.shape[:2]
    x0, y0, x1, y1 = _region_pixels(width, height, config)
    patch = array[y0:y1, x0:x1].astype(np.float32)
    if patch.size == 0:
        return None
    return _goldness_mean(patch[..., 2], patch[..., 1], patch[..., 0])


def _tensor_auto_goldness(tensor: Any, config: AutoButtonConfig) -> float | None:
    """Same measure on a TorchCodec NHWC-per-frame RGB tensor, without a host copy of the frame."""
    value = tensor_auto_goldness_value(tensor, config)
    return None if value is None else float(value)


def tensor_auto_goldness_value(tensor: Any, config: AutoButtonConfig) -> Any | None:
    """Device-resident 0-d goldness of an HWC RGB tensor, so callers can batch the host read."""
    import torch

    if tensor.ndim != 3 or int(tensor.shape[-1]) < 3:
        return None
    height, width = int(tensor.shape[0]), int(tensor.shape[1])
    x0, y0, x1, y1 = _region_pixels(width, height, config)
    patch = tensor[y0:y1, x0:x1, :3].to(dtype=torch.float32)
    if patch.numel() == 0:
        return None
    red, green, blue = patch[..., 0], patch[..., 1], patch[..., 2]
    return (((red + green) * 0.5) - blue).mean()


# Per-pixel goldness is a multiple of 0.5 within [-255, 255], so a region sum
# stays exact in float32 below 2**24 / (2 * 255) pixels: any summation order
# then gives the same mean, and a batched reduction equals per-frame ones.
_EXACT_GOLDNESS_PIXELS = 2**24 // 510


def tensor_auto_goldness_values(tensors: Sequence[Any], config: AutoButtonConfig) -> Any | None:
    """``tensor_auto_goldness_value`` of several same-sized frames as one 1-d tensor, bit for bit."""
    import torch

    if not tensors or any(tensor.ndim != 3 or int(tensor.shape[-1]) < 3 for tensor in tensors):
        return None
    if len({tuple(tensor.shape[:2]) for tensor in tensors}) != 1:
        return None
    height, width = int(tensors[0].shape[0]), int(tensors[0].shape[1])
    x0, y0, x1, y1 = _region_pixels(width, height, config)
    region = tensors[0][y0:y1, x0:x1].shape
    pixels = int(region[0]) * int(region[1])
    if pixels == 0:
        return None
    if pixels > _EXACT_GOLDNESS_PIXELS:
        return torch.stack([tensor_auto_goldness_value(tensor, config) for tensor in tensors])
    patches = torch.stack([tensor[y0:y1, x0:x1, :3] for tensor in tensors]).to(dtype=torch.float32)
    return (((patches[..., 0] + patches[..., 1]) * 0.5) - patches[..., 2]).mean(dim=(1, 2))


def frame_auto_goldness(frame: Any, config: AutoButtonConfig | None = None) -> float | None:
    """AUTO-button goldness for a decoded frame, or None when no pixels are available.

    The OpenCV path exposes ``image_array`` (BGR). The TorchCodec path exposes
    only ``rgb_tensor`` (RGB, resized to the analysis canvas) and materializing
    it would copy every frame to host memory, so the region is read from the
    tensor directly. Both paths use the same normalized region.
    """
    config = config or load_auto_button_config()
    image = getattr(frame, "image_array", None)
    if image is not None:
        return auto_button_goldness(image, config)
    tensor = getattr(frame, "rgb_tensor", None)
    if tensor is not None:
        return _tensor_auto_goldness(tensor, config)
    return None


__all__ = [
    "AutoButtonConfig",
    "BaseFrame",
    "BurstPlan",
    "DimSpan",
    "LumaSample",
    "TimerReading",
    "auto_button_goldness",
    "detect_dims",
    "detect_hud_dims",
    "eligible_luma",
    "find_dims",
    "frame_auto_goldness",
    "frame_luma",
    "load_auto_button_config",
    "pause_spans",
    "plan_burst_frames",
    "tensor_auto_goldness_value",
    "tensor_auto_goldness_values",
    "valid_timer_readings",
]
