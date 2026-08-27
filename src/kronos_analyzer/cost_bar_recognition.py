"""Position-independent color recognition for the Blue Archive cost bar."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from typing import Any, Literal


CostBarColorState = Literal["negative", "nonnegative"]


@dataclass(frozen=True)
class CostBarConfig:
    """Color and geometry constraints for locating a cost bar in a BGR frame."""

    hue_range: tuple[int, int] = (85, 125)
    orange_hue_range: tuple[int, int] = (5, 30)
    min_body_saturation: int = 125
    min_body_value: int = 30
    min_fill_value: int = 105
    min_fill_saturation: int = 100
    allowed_capacities: tuple[float, ...] = (10.0, 10.5, 11.0)
    min_segment_pitch: float = 4.0
    min_aspect_ratio: float = 6.0
    min_periodicity_score: float = 0.28
    min_bright_dark_delta: float = 24.0

    def __post_init__(self) -> None:
        for name, hue_range in (
            ("hue_range", self.hue_range),
            ("orange_hue_range", self.orange_hue_range),
        ):
            low_hue, high_hue = hue_range
            if not 0 <= low_hue <= high_hue <= 179:
                raise ValueError(f"{name} must be within OpenCV's 0..179 range")
        for name, value in (
            ("min_body_saturation", self.min_body_saturation),
            ("min_body_value", self.min_body_value),
            ("min_fill_value", self.min_fill_value),
            ("min_fill_saturation", self.min_fill_saturation),
        ):
            if not 0 <= value <= 255:
                raise ValueError(f"{name} must be between 0 and 255")
        if not self.allowed_capacities or any(value < 1 for value in self.allowed_capacities):
            raise ValueError("cost-bar capacities must contain positive values")
        if self.min_segment_pitch <= 0 or self.min_aspect_ratio <= 0:
            raise ValueError("cost-bar geometry thresholds must be positive")
        if self.min_periodicity_score < 0 or self.min_bright_dark_delta < 0:
            raise ValueError("cost-bar evidence thresholds must be nonnegative")


@dataclass(frozen=True)
class CostBarReading:
    """One accepted cost-bar measurement and its localization diagnostics."""

    cost: float
    raw_cost: float
    color_state: CostBarColorState
    capacity: float
    segment_pitch: float
    bar_box_xyxy: tuple[int, int, int, int]
    fill_front_x: float
    fill_threshold: float
    periodicity_score: float
    capacity_margin: float

    def diagnostics(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class _BarCandidate:
    box_xyxy: tuple[int, int, int, int]
    capacity: float
    pitch: float
    periodicity_score: float
    capacity_margin: float
    gradient_profile: Any = field(repr=False, compare=False)


def read_cost_bar(
    image: Any,
    config: CostBarConfig | None = None,
) -> CostBarReading | None:
    """Read the brightest contiguous fill from a Blue Archive cost bar.

    ``image`` may be a complete frame or a crop, but it must use OpenCV's BGR
    channel order.  Localization is based on blue color and the repeated cell
    separator pattern; no absolute frame positions are used.
    """

    import cv2
    import numpy as np

    config = config or CostBarConfig()
    if (
        not isinstance(image, np.ndarray)
        or image.dtype != np.uint8
        or image.ndim != 3
        or image.shape[2] != 3
    ):
        raise ValueError("cost-bar input must be an OpenCV uint8 BGR image with three channels")
    if image.shape[0] < 3 or image.shape[1] < 3:
        return None

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    low_hue, high_hue = config.hue_range
    body_mask = (
        (hsv[:, :, 0] >= low_hue)
        & (hsv[:, :, 0] <= high_hue)
        & (hsv[:, :, 1] >= config.min_body_saturation)
        & (hsv[:, :, 2] >= config.min_body_value)
    )
    candidates = _find_bar_candidates(image, body_mask, config)
    for candidate in sorted(candidates, key=_candidate_rank, reverse=True):
        reading = _measure_fill(hsv, body_mask, candidate, config)
        if reading is not None:
            return reading
    return None


def _find_bar_candidates(image: Any, body_mask: Any, config: CostBarConfig) -> list[_BarCandidate]:
    import cv2
    import numpy as np

    image_height, image_width = body_mask.shape
    # Separator gaps scale with capture width. Closing only joins nearby blue
    # pieces; candidate scoring below still requires the repeated cell pattern.
    close_width = max(3, _odd_integer(round(image_width * 0.006)))
    closed = cv2.morphologyEx(
        body_mask.astype(np.uint8),
        cv2.MORPH_CLOSE,
        np.ones((3, close_width), dtype=np.uint8),
    )
    count, labels, stats, _ = cv2.connectedComponentsWithStats(closed)
    candidates: list[_BarCandidate] = []
    minimum_capacity = min(config.allowed_capacities)

    for label_id in range(1, count):
        x, y, width, height, _ = (int(value) for value in stats[label_id])
        if width < minimum_capacity * config.min_segment_pitch or height < 3:
            continue
        component = labels[y : y + height, x : x + width] == label_id
        original = body_mask[y : y + height, x : x + width] & component
        row_support = original.sum(axis=1)
        if not row_support.any():
            continue
        strong_rows = row_support >= max(3.0, float(row_support.max()) * 0.45)
        row_run = _longest_true_run(strong_rows)
        if row_run is None:
            continue
        row_start, row_end = row_run
        core_height = row_end - row_start
        if core_height < 3:
            continue
        core = original[row_start:row_end]
        column_support = core.mean(axis=0)
        supported_columns = np.flatnonzero(column_support >= 0.18)
        if supported_columns.size < 2:
            continue
        left = x + int(supported_columns[0])
        right = x + int(supported_columns[-1]) + 1
        top = y + row_start
        bottom = y + row_end
        bar_width = right - left
        bar_height = bottom - top
        if bar_width / max(1, bar_height) < config.min_aspect_ratio:
            continue

        capacity_scores: list[tuple[float, float, float, Any]] = []
        for capacity in config.allowed_capacities:
            pitch = bar_width / capacity
            if pitch < config.min_segment_pitch:
                continue
            profile = _horizontal_gradient_profile(image[top:bottom, left:right])
            score = _periodicity_score(profile, pitch, capacity)
            capacity_scores.append((score, capacity, pitch, profile))
        if not capacity_scores:
            continue
        capacity_scores.sort(key=lambda item: item[0], reverse=True)
        best_score, capacity, pitch, profile = capacity_scores[0]
        if best_score < config.min_periodicity_score:
            continue
        second_score = capacity_scores[1][0] if len(capacity_scores) > 1 else 0.0
        candidates.append(
            _BarCandidate(
                box_xyxy=(left, top, right, bottom),
                capacity=capacity,
                pitch=pitch,
                periodicity_score=best_score,
                capacity_margin=best_score - second_score,
                gradient_profile=profile,
            )
        )
    return candidates


def _horizontal_gradient_profile(roi: Any) -> Any:
    import cv2
    import numpy as np

    pixels = roi.astype(np.float32)
    differences = np.linalg.norm(np.diff(pixels, axis=1), axis=2)
    profile = differences.mean(axis=0)
    sigma = max(0.6, roi.shape[1] / 800.0)
    return cv2.GaussianBlur(profile.reshape(1, -1), (0, 0), sigma).reshape(-1)


def _periodicity_score(profile: Any, pitch: float, capacity: float) -> float:
    import numpy as np

    if profile.size < 2:
        return 0.0
    baseline = float(np.median(profile))
    scale = float(np.percentile(profile, 95)) - baseline
    if scale <= 1e-6:
        return 0.0
    radius = max(1, int(round(pitch * 0.06)))
    responses: list[float] = []
    # A half-cell capacity still has the separator before its final half cell.
    for boundary_index in range(1, int(math.ceil(capacity))):
        position = boundary_index * pitch
        if position >= len(profile):
            break
        center = int(round(position)) - 1
        start = max(0, center - radius)
        end = min(len(profile), center + radius + 1)
        responses.append(max(0.0, float(profile[start:end].max()) - baseline))
    return float(np.mean(responses) / scale) if responses else 0.0


def _measure_fill(
    hsv: Any,
    body_mask: Any,
    candidate: _BarCandidate,
    config: CostBarConfig,
) -> CostBarReading | None:
    import cv2
    import numpy as np

    left, top, right, bottom = candidate.box_xyxy
    value_roi = hsv[top:bottom, left:right, 2]
    body_roi = body_mask[top:bottom, left:right]
    body_values = value_roi[body_roi]
    if body_values.size == 0:
        return None
    otsu_threshold, _ = cv2.threshold(
        body_values.reshape(-1, 1),
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU,
    )
    fill_threshold = max(float(config.min_fill_value), float(otsu_threshold))
    dark_values = body_values[body_values < fill_threshold]
    bright_values = body_values[body_values >= fill_threshold]
    orange_low, orange_high = config.orange_hue_range
    orange_pixels = (
        (hsv[top:bottom, left:right, 0] >= orange_low)
        & (hsv[top:bottom, left:right, 0] <= orange_high)
        & (hsv[top:bottom, left:right, 1] >= config.min_fill_saturation)
        & (value_roi >= fill_threshold)
    )
    orange_columns = orange_pixels.mean(axis=0) >= 0.12
    orange_runs = _true_runs(orange_columns)
    anchored_orange_runs = [
        run
        for run in orange_runs
        if run[0] <= candidate.pitch * 0.35
        and run[1] - run[0] >= candidate.pitch * 0.20
    ]
    color_state: CostBarColorState = (
        "negative" if anchored_orange_runs else "nonnegative"
    )
    if color_state == "negative":
        bright_center = float(np.median(value_roi[orange_pixels]))
    elif bright_values.size:
        bright_center = float(np.median(bright_values))
    else:
        return _zero_reading(candidate, fill_threshold)
    dark_center = float(np.median(dark_values)) if dark_values.size else 0.0
    if bright_center - dark_center < config.min_bright_dark_delta:
        return _zero_reading(candidate, fill_threshold)

    # Median brightness rejects isolated effects while retaining the vertical
    # shine at a cyan fill front. Orange is color-isolated because unrelated
    # bright blue scenery can otherwise merge with a negative bar.
    column_values = np.median(value_roi, axis=0)
    raw_filled_columns = (
        orange_columns
        if color_state == "negative"
        else column_values >= fill_threshold
    )
    raw_runs = _true_runs(raw_filled_columns)
    segment_pitch = (
        _pitch_from_fill_runs(orange_runs, candidate.pitch)
        if color_state == "negative"
        else candidate.pitch
    )
    bridge_width = max(1, _odd_integer(round(segment_pitch * 0.20)))
    filled_columns = cv2.morphologyEx(
        raw_filled_columns.astype(np.uint8).reshape(1, -1),
        cv2.MORPH_CLOSE,
        np.ones((1, bridge_width), dtype=np.uint8),
    ).reshape(-1).astype(bool)

    runs = _true_runs(filled_columns)
    if not runs:
        return _zero_reading(candidate, fill_threshold)
    anchor_limit = segment_pitch * 0.35
    anchored_runs = [run for run in runs if run[0] <= anchor_limit]
    if not anchored_runs:
        return _zero_reading(candidate, fill_threshold)
    _, fill_end = max(anchored_runs, key=lambda run: run[1])
    # A component touching the image edge may include similarly blue scenery.
    # In that case the first true fill run is a better zero point than x=0.
    grid_origin = 0.0
    if left == 0:
        origin_runs = [
            run
            for run in raw_runs
            if run[0] <= anchor_limit and run[1] - run[0] >= segment_pitch * 0.20
        ]
        if origin_runs:
            grid_origin = float(min(origin_runs, key=lambda run: run[0])[0])
    raw_magnitude = min(
        candidate.capacity,
        max(0.0, (fill_end - grid_origin) / segment_pitch),
    )
    raw_cost = -raw_magnitude if color_state == "negative" else raw_magnitude
    rounded_magnitude = _round_to_tenth(raw_magnitude)
    rounded_cost = -rounded_magnitude if color_state == "negative" else rounded_magnitude
    return CostBarReading(
        cost=rounded_cost,
        raw_cost=raw_cost,
        color_state=color_state,
        capacity=candidate.capacity,
        segment_pitch=segment_pitch,
        bar_box_xyxy=candidate.box_xyxy,
        fill_front_x=float(left + fill_end),
        fill_threshold=fill_threshold,
        periodicity_score=candidate.periodicity_score,
        capacity_margin=candidate.capacity_margin,
    )


def _zero_reading(candidate: _BarCandidate, fill_threshold: float) -> CostBarReading:
    return CostBarReading(
        cost=0.0,
        raw_cost=0.0,
        color_state="nonnegative",
        capacity=candidate.capacity,
        segment_pitch=candidate.pitch,
        bar_box_xyxy=candidate.box_xyxy,
        fill_front_x=float(candidate.box_xyxy[0]),
        fill_threshold=fill_threshold,
        periodicity_score=candidate.periodicity_score,
        capacity_margin=candidate.capacity_margin,
    )


def _candidate_rank(candidate: _BarCandidate) -> tuple[float, float, int]:
    left, top, right, bottom = candidate.box_xyxy
    return (
        candidate.periodicity_score,
        candidate.capacity_margin,
        (right - left) * (bottom - top),
    )


def _round_to_tenth(value: float) -> float:
    # Magnitudes are nonnegative here. Half-up avoids Python's 4.45 -> 4.4.
    return math.floor(value * 10.0 + 0.5 + 1e-9) / 10.0


def _pitch_from_fill_runs(
    runs: list[tuple[int, int]],
    expected_pitch: float,
) -> float:
    import numpy as np

    useful_runs = [
        run for run in runs if run[1] - run[0] >= expected_pitch * 0.20
    ]
    starts = [run[0] for run in useful_runs]
    plausible_differences = [
        float(right - left)
        for left, right in zip(starts, starts[1:])
        if expected_pitch * 0.75 <= right - left <= expected_pitch * 1.25
    ]
    if not plausible_differences:
        return expected_pitch
    # The first run begins at the outer bar edge, while later runs begin after
    # a separator stroke. With three visible cells, later start differences
    # therefore provide the cleaner pitch measurement.
    if len(plausible_differences) >= 2:
        plausible_differences = plausible_differences[1:]
    return float(np.median(plausible_differences))


def _longest_true_run(values: Any) -> tuple[int, int] | None:
    runs = _true_runs(values)
    return max(runs, key=lambda run: run[1] - run[0]) if runs else None


def _true_runs(values: Any) -> list[tuple[int, int]]:
    runs: list[tuple[int, int]] = []
    start: int | None = None
    for index, value in enumerate(values):
        if bool(value) and start is None:
            start = index
        elif not bool(value) and start is not None:
            runs.append((start, index))
            start = None
    if start is not None:
        runs.append((start, len(values)))
    return runs


def _odd_integer(value: int) -> int:
    value = max(1, int(value))
    return value if value % 2 else value + 1
