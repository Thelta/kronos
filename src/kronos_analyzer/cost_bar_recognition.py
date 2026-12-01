"""Experimental crop-local recognition for the Blue Archive cost bar.

The input is an approximate crop which contains both ends of the complete bar.
Padding, the COST badge, and unrelated background are allowed. Geometry is fit
from the repeated segment boundaries before any fill colour is interpreted.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import math
from typing import Any, Literal


CostBarColorState = Literal["negative", "nonnegative", "unknown"]
CostBarSignSource = Literal["bar_orange", "bar_blue", "luminance_nonnegative", "none"]

# A debt bar is recognised from its first segment: weighted orange coverage must
# reach this level and dominate blue by this factor.
_LEADING_ORANGE_MIN_SUPPORT = 0.05
_LEADING_ORANGE_DOMINANCE = 2.0
# Orange coverage at which a column of a debt bar counts fully as fill; below
# it, the column's brightness is progressively treated as background.
_DEBT_ORANGE_FULL_PRESENCE = 0.10


@dataclass(frozen=True)
class CostBarConfig:
    """Geometry and colour constraints for an approximate cost-bar crop."""

    allowed_capacities: tuple[float, ...] = (10.0, 10.5, 11.0)
    min_segment_pitch: float = 8.0
    min_bar_width_ratio: float = 0.65
    min_bar_height_ratio: float = 0.16
    max_bar_height_ratio: float = 0.72
    separator_window_ratio: float = 0.07
    pitch_step: float = 0.5
    min_geometry_score: float = 0.60
    min_capacity_margin: float = 0.004
    blue_hue_range: tuple[int, int] = (85, 125)
    orange_hue_range: tuple[int, int] = (5, 30)
    min_color_value: int = 105
    max_navy_value: int = 145
    min_bright_dark_delta: float = 22.0

    def __post_init__(self) -> None:
        if not self.allowed_capacities or any(value < 1 for value in self.allowed_capacities):
            raise ValueError("allowed_capacities must contain positive values")
        if self.min_segment_pitch <= 0 or self.pitch_step <= 0:
            raise ValueError("pitch values must be positive")
        if not 0 < self.min_bar_width_ratio <= 1:
            raise ValueError("min_bar_width_ratio must be within (0, 1]")
        if not 0 < self.min_bar_height_ratio < self.max_bar_height_ratio <= 1:
            raise ValueError("bar height ratios must satisfy 0 < min < max <= 1")
        if not 0 <= self.separator_window_ratio <= 0.25:
            raise ValueError("separator_window_ratio must be within [0, .25]")
        if self.min_geometry_score < 0 or self.min_capacity_margin < 0:
            raise ValueError("geometry thresholds must be nonnegative")
        for name, hue_range in (
            ("blue_hue_range", self.blue_hue_range),
            ("orange_hue_range", self.orange_hue_range),
        ):
            low, high = hue_range
            if not 0 <= low <= high <= 179:
                raise ValueError(f"{name} must be within OpenCV's 0..179 range")
        for name, value in (
            ("min_color_value", self.min_color_value),
            ("max_navy_value", self.max_navy_value),
        ):
            if not 0 <= value <= 255:
                raise ValueError(f"{name} must be between 0 and 255")
        if self.min_bright_dark_delta < 0:
            raise ValueError("min_bright_dark_delta must be nonnegative")


@dataclass(frozen=True)
class CostBarDetection:
    """Crop-local geometry and evidence; confidence scores are heuristic, not probabilities.

    ``luminance_nonnegative`` denotes an assumed sign with weak or absent color
    evidence. ``color_confidence`` reports that uncertainty independently of the
    geometry and fill fit. ``issue`` is the failure reason for a rejected crop.
    """

    accepted: bool
    value: float | None
    raw_value: float | None
    magnitude: float | None
    color_state: CostBarColorState
    sign_source: CostBarSignSource
    capacity: float | None
    segment_pitch: float | None
    bar_quad_xy: tuple[tuple[float, float], ...] | None
    fill_front_x: float | None
    fill_threshold: float | None
    geometry_score: float
    capacity_margin: float
    fill_confidence: float
    color_confidence: float
    confidence: float
    issue: str | None

    def diagnostics(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class _GeometryFit:
    capacity: float
    pitch: float
    left: float
    top: int
    right: float
    bottom: int
    score: float
    capacity_margin: float


@dataclass(frozen=True)
class _FillFit:
    magnitude: float
    color_state: CostBarColorState
    sign_source: CostBarSignSource
    front_x: float
    threshold: float
    color_confidence: float
    confidence: float


def detect_cost_bar(
    crop: Any,
    config: CostBarConfig | None = None,
) -> CostBarDetection:
    """Detect and read one complete cost bar from an approximate BGR crop.

    Coordinates in the result are relative to ``crop``. Supplying an entire
    video frame is intentionally unsupported: the crop boundary is the search
    budget and the contract that both bar ends are present.
    """

    import numpy as np

    cfg = config or CostBarConfig()
    image = np.asarray(crop)
    if image.ndim != 3 or image.shape[2] != 3 or image.size == 0:
        raise ValueError("crop must be a non-empty BGR image with shape (H, W, 3)")
    if image.dtype != np.uint8:
        raise ValueError("crop must use uint8 pixels")

    height, width = image.shape[:2]
    if height < 8 or width < math.ceil(min(cfg.allowed_capacities) * cfg.min_segment_pitch):
        return _rejected("crop_too_small")

    geometry = _fit_geometry(image, cfg)
    if geometry is None:
        return _rejected("geometry_not_found")

    quad = (
        (geometry.left, float(geometry.top)),
        (geometry.right, float(geometry.top)),
        (geometry.right, float(geometry.bottom)),
        (geometry.left, float(geometry.bottom)),
    )
    if geometry.score < cfg.min_geometry_score:
        return _rejected("weak_geometry", geometry=geometry, quad=quad)
    if geometry.capacity_margin < cfg.min_capacity_margin:
        return _rejected("ambiguous_capacity", geometry=geometry, quad=quad)

    return read_cost_bar_geometry(image, geometry, cfg)


def geometry_from_detection(result: CostBarDetection) -> _GeometryFit:
    if not result.accepted or result.bar_quad_xy is None:
        raise ValueError("An accepted bar detection is required")
    left, top = result.bar_quad_xy[0]
    right, bottom = result.bar_quad_xy[2]
    return _GeometryFit(result.capacity, result.segment_pitch, left, int(top), right,
                        int(bottom), result.geometry_score, result.capacity_margin)


def read_cost_bar_geometry(image: Any, geometry: _GeometryFit,
                           config: CostBarConfig | None = None) -> CostBarDetection:
    """Measure fill using supplied crop-local geometry; no geometry search."""
    cfg = config or CostBarConfig()
    if not (0 <= geometry.left < geometry.right <= image.shape[1]
            and 0 <= geometry.top < geometry.bottom <= image.shape[0]):
        return _rejected("cached_geometry_out_of_frame")
    quad = ((geometry.left, float(geometry.top)), (geometry.right, float(geometry.top)),
            (geometry.right, float(geometry.bottom)), (geometry.left, float(geometry.bottom)))
    fill = _fit_fill(image, geometry, cfg)
    if fill is None:
        return _rejected("fill_unresolved", geometry=geometry, quad=quad)

    rounded_magnitude = math.floor(fill.magnitude * 10.0 + 0.5 + 1e-9) / 10.0
    signed = -fill.magnitude if fill.color_state == "negative" else fill.magnitude
    rounded = -rounded_magnitude if fill.color_state == "negative" else rounded_magnitude
    confidence = max(
        0.0,
        min(
            1.0,
            0.55 * geometry.score
            + 0.25 * min(1.0, geometry.capacity_margin * 12.0)
            + 0.20 * fill.confidence,
        ),
    )
    return CostBarDetection(
        accepted=True,
        value=rounded,
        raw_value=signed,
        magnitude=fill.magnitude,
        color_state=fill.color_state,
        sign_source=fill.sign_source,
        capacity=geometry.capacity,
        segment_pitch=geometry.pitch,
        bar_quad_xy=quad,
        fill_front_x=fill.front_x,
        fill_threshold=fill.threshold,
        geometry_score=geometry.score,
        capacity_margin=geometry.capacity_margin,
        fill_confidence=fill.confidence,
        color_confidence=fill.color_confidence,
        confidence=confidence,
        issue=None,
    )


def _rejected(
    issue: str,
    *,
    geometry: _GeometryFit | None = None,
    quad: tuple[tuple[float, float], ...] | None = None,
) -> CostBarDetection:
    return CostBarDetection(
        accepted=False,
        value=None,
        raw_value=None,
        magnitude=None,
        color_state="unknown",
        sign_source="none",
        capacity=None if geometry is None else geometry.capacity,
        segment_pitch=None if geometry is None else geometry.pitch,
        bar_quad_xy=quad,
        fill_front_x=None,
        fill_threshold=None,
        geometry_score=0.0 if geometry is None else geometry.score,
        capacity_margin=0.0 if geometry is None else geometry.capacity_margin,
        fill_confidence=0.0,
        color_confidence=0.0,
        confidence=0.0,
        issue=issue,
    )


def _fit_geometry(image: Any, config: CostBarConfig) -> _GeometryFit | None:
    import cv2
    import numpy as np

    _, width = image.shape[:2]
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    horizontal_change = np.linalg.norm(np.diff(lab, axis=1), axis=2)
    horizontal_change = cv2.GaussianBlur(horizontal_change, (3, 1), 0.65)
    # Normalize locally so bright artwork cannot drown out navy separators.
    local_scale = cv2.GaussianBlur(
        horizontal_change, (0, 0), width / max(config.allowed_capacities) * 0.22, sigmaY=0.01
    )
    horizontal_change = horizontal_change / (local_scale + 1.0)
    gradient_scale = max(1.0, float(np.percentile(horizontal_change, 98)))

    bands = _candidate_vertical_bands(horizontal_change, config)
    raw_fits: list[_GeometryFit] = []
    for top, bottom in bands:
        profile = horizontal_change[top:bottom].mean(axis=0)
        # Segment interiors stay coherent vertically; card artwork usually does not.
        variation = float(np.median(np.linalg.norm(lab[top:bottom].std(axis=0), axis=1)))
        coherence = math.exp(-variation / 18.0)
        raw_fits.extend(
            replace(fit, score=fit.score * (0.25 + 0.75 * coherence))
            for fit in _fit_separator_grid(profile, width, top, bottom, config)
        )

    fits: list[_GeometryFit] = []
    for capacity in config.allowed_capacities:
        capacity_fits = sorted(
            (fit for fit in raw_fits if fit.capacity == capacity),
            key=lambda fit: fit.score,
            reverse=True,
        )[:24]
        for fit in capacity_fits:
            fit = _refine_lattice(horizontal_change, fit, width)
            endpoint = _right_endpoint_evidence(
                image,
                horizontal_change,
                fit,
                lab,
                gradient_scale,
            )
            profile = horizontal_change[fit.top:fit.bottom].mean(axis=0)
            left_endpoint = _left_endpoint_evidence(lab, profile, fit.left, fit.top, fit.bottom, fit.pitch)
            body = _bar_body_evidence(image, fit, config, hsv)
            fits.append(
                _GeometryFit(
                    capacity=fit.capacity,
                    pitch=fit.pitch,
                    left=fit.left,
                    top=fit.top,
                    right=fit.right,
                    bottom=fit.bottom,
                    score=0.60 * fit.score + 0.16 * endpoint + 0.16 * left_endpoint + 0.08 * body,
                    capacity_margin=0.0,
                )
            )
    if not fits:
        return None

    best_by_capacity = {
        capacity: max((fit for fit in fits if fit.capacity == capacity), key=lambda item: item.score)
        for capacity in config.allowed_capacities
        if any(fit.capacity == capacity for fit in fits)
    }
    best = max(best_by_capacity.values(), key=lambda item: item.score)
    alternatives = [fit.score for capacity, fit in best_by_capacity.items() if capacity != best.capacity]
    margin = best.score - max(alternatives, default=0.0)
    return _GeometryFit(
        capacity=best.capacity,
        pitch=best.pitch,
        left=best.left,
        top=best.top,
        right=best.right,
        bottom=best.bottom,
        score=min(1.0, best.score),
        capacity_margin=max(0.0, margin),
    )


def _refine_lattice(change: Any, fit: _GeometryFit, width: int) -> _GeometryFit:
    """Refine every lattice candidate against the same local separator evidence."""
    import numpy as np

    profile = change[fit.top:fit.bottom].mean(axis=0)
    indices = np.arange(1, int(math.ceil(fit.capacity)), dtype=float)
    observed: list[float] = []
    supported: list[bool] = []
    radius = max(1, int(round(fit.pitch * 0.14)))
    for index in indices:
        center = int(round(fit.left + index * fit.pitch))
        lo, hi = max(0, center - radius), min(profile.size, center + radius + 1)
        weights = np.maximum(0, profile[lo:hi] - np.percentile(profile[lo:hi], 30))
        support = float(weights.sum())
        supported.append(support > 0.5)
        observed.append(
            float(np.sum((np.arange(lo, hi) + 0.5) * weights) / support)
            if support else float(center)
        )
    pitch, left = np.polyfit(indices, observed, 1)
    if left < 0 or left + fit.capacity * pitch > width:
        return fit
    residual = float(np.sqrt(np.mean((np.asarray(observed) - (left + indices * pitch)) ** 2)))
    return replace(
        fit,
        left=float(left),
        pitch=float(pitch),
        right=float(left + fit.capacity * pitch),
        score=fit.score * (sum(supported) / len(supported)) ** 3
        * math.exp(-0.5 * (residual / (pitch * 0.10)) ** 2),
    )


def _left_endpoint_evidence(
    lab: Any,
    normalized_profile: Any,
    left: float,
    top: int,
    bottom: int,
    pitch: float,
) -> float:
    import numpy as np

    left_index = int(round(left))
    edge_index = min(normalized_profile.size - 1, max(0, left_index - 1))
    edge_radius = max(1, int(round(pitch * 0.05)))
    edge = float(
        np.max(
            normalized_profile[
                max(0, edge_index - edge_radius) : min(normalized_profile.size, edge_index + edge_radius + 1)
            ]
        )
    )
    edge_score = float(np.clip(edge, 0.0, 1.0))
    strip = max(2, int(round(pitch * 0.18)))
    outside_left = max(0, left_index - strip * 2)
    outside_right = max(0, left_index - max(1, strip // 3))
    inside_left = min(lab.shape[1], left_index + max(1, strip // 3))
    inside_right = min(lab.shape[1], left_index + strip * 2)
    if outside_right - outside_left < 2:
        return 0.55 + 0.35 * edge_score
    outside = lab[top:bottom, outside_left:outside_right]
    inside = lab[top:bottom, inside_left:inside_right]
    if outside.size == 0 or inside.size == 0:
        return 0.35 * edge_score
    contrast = float(
        np.clip(
            np.linalg.norm(
                np.median(outside.reshape(-1, 3), axis=0)
                - np.median(inside.reshape(-1, 3), axis=0)
            )
            / 18.0,
            0.0,
            1.0,
        )
    )
    return 0.80 * contrast + 0.20 * edge_score


def _candidate_vertical_bands(horizontal_change: Any, config: CostBarConfig) -> list[tuple[int, int]]:
    import numpy as np

    height, width_minus_one = horizontal_change.shape
    min_height = max(6, int(round(height * config.min_bar_height_ratio)))
    max_height = max(min_height, int(round(height * config.max_bar_height_ratio)))
    height_step = max(2, height // 8)
    top_step = max(1, height // 16)
    cumulative = np.vstack(
        [np.zeros((1, width_minus_one), dtype=np.float64), np.cumsum(horizontal_change, axis=0)]
    )
    ranked_by_height: list[list[tuple[float, int, int]]] = []
    for band_height in range(min_height, max_height + 1, height_step):
        ranked: list[tuple[float, int, int]] = []
        for top in range(0, height - band_height + 1, top_step):
            bottom = top + band_height
            profile = (cumulative[bottom] - cumulative[top]) / band_height
            baseline = float(np.percentile(profile, 45))
            peaks = float(np.percentile(profile, 96))
            ranked.append((max(0.0, peaks - baseline), top, bottom))
        ranked.sort(reverse=True)
        ranked_by_height.append(ranked)

    ranked = sorted((item for group in ranked_by_height for item in group), reverse=True)
    selected: list[tuple[int, int]] = []
    for _, top, bottom in ranked:
        center = (top + bottom) / 2
        band_height = bottom - top
        if any(
            abs(center - (other_top + other_bottom) / 2) < max(2.0, 0.16 * band_height)
            and abs(band_height - (other_bottom - other_top)) < max(3.0, 0.20 * band_height)
            for other_top, other_bottom in selected
        ):
            continue
        selected.append((top, bottom))
    return selected


def _fit_separator_grid(
    profile: Any,
    crop_width: int,
    top: int,
    bottom: int,
    config: CostBarConfig,
) -> list[_GeometryFit]:
    import cv2
    import numpy as np

    profile = np.asarray(profile, dtype=np.float32)
    baseline = float(np.percentile(profile, 45))
    # Empty (navy) separators are deliberately subtle. A very high percentile
    # lets one bright fill edge drown them out, so normalize at the shoulder of
    # the edge distribution and merely cap stronger edges.
    scale = max(1.0, float(np.percentile(profile, 90)) - baseline)
    normalized = np.clip((profile - baseline) / scale, 0.0, 1.5)
    average_pitch = crop_width / max(config.allowed_capacities)
    radius = max(1, int(round(average_pitch * config.separator_window_ratio)))
    broadened = cv2.dilate(normalized.reshape(1, -1), np.ones((1, radius * 2 + 1), np.uint8))[0]

    best_by_capacity: dict[float, list[_GeometryFit]] = {}
    for capacity in config.allowed_capacities:
        min_pitch = max(config.min_segment_pitch, crop_width * config.min_bar_width_ratio / capacity)
        max_pitch = (crop_width - 1.0) / capacity
        if max_pitch < min_pitch:
            continue
        pitches = np.arange(min_pitch, max_pitch + config.pitch_step * 0.25, config.pitch_step)
        capacity_candidates: list[_GeometryFit] = []
        for pitch in pitches:
            span = capacity * float(pitch)
            max_left = int(math.floor(crop_width - 1 - span))
            if max_left < 0:
                continue
            starts = np.arange(max_left + 1, dtype=np.int32)
            internal_count = int(math.floor(capacity - 1e-6))
            offsets = np.rint(np.arange(1, internal_count + 1) * pitch).astype(np.int32)
            if offsets.size == 0:
                continue
            indices = starts[:, None] + offsets[None, :]
            internal = broadened[np.minimum(indices, broadened.size - 1)]
            mean_internal = internal.mean(axis=1)
            low_index = max(0, int(math.ceil(internal.shape[1] * 0.20)) - 1)
            low_internal = np.partition(internal, low_index, axis=1)[:, low_index]
            left_indices = np.clip(starts, 0, broadened.size - 1)
            right_indices = np.clip(
                np.rint(starts + span).astype(np.int32) - 1,
                0,
                broadened.size - 1,
            )
            endpoints = 0.5 * (broadened[left_indices] + broadened[right_indices])
            height_ratio = (bottom - top) / float(pitch)
            if height_ratio < 0.40:
                shape_score = height_ratio / 0.40
            elif height_ratio > 1.25:
                shape_score = 1.25 / height_ratio
            else:
                shape_score = 1.0
            score_vector = (
                0.64 * mean_internal + 0.24 * low_internal + 0.12 * endpoints
            ) * shape_score
            take = min(5, score_vector.size)
            indices_to_keep = np.argpartition(score_vector, -take)[-take:]
            for index_value in indices_to_keep:
                index = int(index_value)
                score = float(score_vector[index])
                left = float(starts[index])
                capacity_candidates.append(
                    _GeometryFit(
                        capacity=capacity,
                        pitch=float(pitch),
                        left=left,
                        top=top,
                        right=left + span,
                        bottom=bottom,
                        score=score,
                        capacity_margin=0.0,
                    )
                )
        if capacity_candidates:
            capacity_candidates.sort(key=lambda fit: fit.score, reverse=True)
            distinct: list[_GeometryFit] = []
            for fit in capacity_candidates:
                if any(
                    abs(fit.left - other.left) < max(2.0, fit.pitch * 0.12)
                    and abs(fit.pitch - other.pitch) < 0.75
                    for other in distinct
                ):
                    continue
                distinct.append(fit)
                if len(distinct) >= 20:
                    break
            best_by_capacity[capacity] = distinct

    return [fit for fits in best_by_capacity.values() for fit in fits]


def _right_endpoint_evidence(
    image: Any,
    horizontal_change: Any,
    geometry: _GeometryFit,
    lab: Any | None = None,
    gradient_scale: float | None = None,
) -> float:
    import cv2
    import numpy as np

    right = int(round(geometry.right))
    top, bottom = geometry.top, geometry.bottom
    strip = max(2, int(round(geometry.pitch * 0.18)))
    edge_x = min(horizontal_change.shape[1] - 1, max(0, right - 1))
    edge_radius = max(1, int(round(geometry.pitch * 0.05)))
    edge = horizontal_change[top:bottom, max(0, edge_x - edge_radius) : edge_x + edge_radius + 1]
    if gradient_scale is None:
        gradient_scale = max(1.0, float(np.percentile(horizontal_change, 98)))
    edge_score = float(np.clip(edge.mean() / gradient_scale, 0.0, 1.0)) if edge.size else 0.0

    inside_left = max(0, right - strip * 2)
    inside_right = max(inside_left + 1, right - max(1, strip // 2))
    outside_left = min(image.shape[1], right + max(1, strip // 3))
    outside_right = min(image.shape[1], right + strip * 2)
    if outside_right - outside_left < 2:
        # A crop edge permits an endpoint but does not prove one is present.
        return 0.15 + 0.35 * edge_score

    if lab is None:
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)
    inside = lab[top:bottom, inside_left:inside_right]
    outside = lab[top:bottom, outside_left:outside_right]
    if inside.size == 0 or outside.size == 0:
        return 0.35 * edge_score
    inside_median = np.median(inside.reshape(-1, 3), axis=0)
    outside_median = np.median(outside.reshape(-1, 3), axis=0)
    contrast = float(np.clip(np.linalg.norm(inside_median - outside_median) / 18.0, 0.0, 1.0))
    # A separator has a strong edge too; what makes the bar endpoint different
    # is that bar material does not continue beyond it.
    return 0.85 * contrast + 0.15 * edge_score


def _bar_body_evidence(
    image: Any,
    geometry: _GeometryFit,
    config: CostBarConfig,
    hsv_image: Any | None = None,
) -> float:
    import cv2
    import numpy as np

    left = max(0, int(math.floor(geometry.left)))
    right = min(image.shape[1], int(math.ceil(geometry.right)))
    top = max(0, geometry.top)
    bottom = min(image.shape[0], geometry.bottom)
    if right - left < 2 or bottom - top < 2:
        return 0.0
    if hsv_image is None:
        hsv = cv2.cvtColor(image[top:bottom, left:right], cv2.COLOR_BGR2HSV)
    else:
        hsv = hsv_image[top:bottom, left:right]
    hue, saturation, value = (hsv[..., index] for index in range(3))
    blue = (
        (hue >= config.blue_hue_range[0])
        & (hue <= config.blue_hue_range[1])
        & (saturation >= 45)
    )
    orange = (
        (hue >= config.orange_hue_range[0])
        & (hue <= config.orange_hue_range[1])
        & (saturation >= 60)
    )
    structured = blue | orange | (value <= config.max_navy_value) | (value >= 170)
    column_support = structured.mean(axis=0)
    return float(np.clip(np.mean(column_support >= 0.30), 0.0, 1.0))


def _fit_fill(image: Any, geometry: _GeometryFit, config: CostBarConfig) -> _FillFit | None:
    import cv2
    import numpy as np

    left = max(0, int(round(geometry.left)))
    right = min(image.shape[1], int(round(geometry.right)))
    top = max(0, geometry.top)
    bottom = min(image.shape[0], geometry.bottom)
    roi = image[top:bottom, left:right]
    if roi.shape[0] < 4 or roi.shape[1] < 8:
        return None

    vertical_inset = max(1, int(round(roi.shape[0] * 0.18)))
    core = roi[vertical_inset : roi.shape[0] - vertical_inset]
    if core.size == 0:
        core = roi
    hsv = cv2.cvtColor(core, cv2.COLOR_BGR2HSV)
    hue, saturation, value = (hsv[..., index] for index in range(3))
    # Chroma is a continuous reliability weight, including for washed pixels.
    chroma = saturation.astype(np.float32) / 255.0
    bright = np.clip((value.astype(np.float32) - config.min_color_value) / 80.0, 0.0, 1.0)
    blue_hue = (hue >= config.blue_hue_range[0]) & (hue <= config.blue_hue_range[1])
    orange_hue = (hue >= config.orange_hue_range[0]) & (hue <= config.orange_hue_range[1])
    blue_fraction = (blue_hue * chroma * bright).mean(axis=0)
    orange_fraction = (orange_hue * chroma * bright).mean(axis=0)
    navy_fraction = (blue_hue * chroma * np.clip(
        (config.max_navy_value - value.astype(np.float32)) / 75.0, 0.0, 1.0
    )).mean(axis=0)
    column_value = np.median(value, axis=0).astype(np.float32)

    usable = np.ones(roi.shape[1], dtype=bool)
    separator_radius = max(1, int(round(geometry.pitch * 0.09)))
    for boundary in np.arange(1.0, geometry.capacity, 1.0) * geometry.pitch:
        center = int(round(boundary))
        usable[max(0, center - separator_radius) : min(usable.size, center + separator_radius + 1)] = False
    edge_inset = max(1, int(round(geometry.pitch * 0.05)))
    usable[:edge_inset] = False
    usable[-edge_inset:] = False

    usable_values = column_value[usable]
    if usable_values.size < 4:
        return None
    low = float(np.percentile(usable_values, 10))
    high = float(np.percentile(usable_values, 90))
    delta = high - low
    contrast_weight = delta / (delta + max(1.0, config.min_bright_dark_delta))
    relative_light = np.clip((column_value - low) / max(1.0, delta), 0.0, 1.0)
    absolute_light = np.clip((column_value - config.max_navy_value) / 70.0, 0.0, 1.0)
    light = contrast_weight * relative_light + (1.0 - contrast_weight) * absolute_light
    # One evidence model and one prefix fit for every crop. Navy opposes fill;
    # weak chroma reduces its influence continuously without changing methods.
    if _orange_leading_segment(blue_fraction, orange_fraction, usable, geometry.pitch):
        # The fill is drawn in one colour.  During cost debt the game hides the
        # empty segments, so whatever lies behind the bar shows through (a blue
        # stage, a pale bloom).  Brightness there is background, not fill: it
        # only counts as fill evidence where orange is present.
        orange_presence = np.clip(orange_fraction / _DEBT_ORANGE_FULL_PRESENCE, 0.0, 1.0)
        fill_probability = np.clip(
            (orange_fraction + 0.85 * light * orange_presence)
            / (orange_fraction + blue_fraction + navy_fraction + 0.85),
            0.0, 1.0,
        )
    else:
        color_fill = blue_fraction + orange_fraction
        fill_probability = np.clip(
            (color_fill + 0.85 * light) / (color_fill + navy_fraction + 0.85), 0.0, 1.0
        )
    fill_probability = cv2.GaussianBlur(
        fill_probability.reshape(1, -1), (0, 0), max(0.5, geometry.pitch * 0.025)
    )[0]

    front, transition_quality = _monotonic_front(fill_probability, usable)
    if front is None:
        return None
    if 0 < front < usable.size:
        front = _refine_front_from_luminance(column_value, front, geometry.pitch, delta)
    magnitude = float(np.clip((left + front - geometry.left) / geometry.pitch, 0.0, geometry.capacity))
    if front == usable.size:
        magnitude = geometry.capacity
    if magnitude < 0.06:
        magnitude = 0.0
    filled_columns = usable & (np.arange(usable.size) < front)
    blue_support = float(blue_fraction[filled_columns].mean()) if filled_columns.any() else 0.0
    orange_support = float(orange_fraction[filled_columns].mean()) if filled_columns.any() else 0.0
    color_confidence = float(abs(blue_support - orange_support))
    negative = orange_support > blue_support and magnitude > 0
    color_state: CostBarColorState = "negative" if negative else "nonnegative"
    sign_source: CostBarSignSource = (
        "bar_orange" if negative else "bar_blue" if blue_support > 0.025 else "luminance_nonnegative"
    )
    confidence = float(np.clip(
        0.65 * transition_quality + 0.20 * contrast_weight + 0.15 * color_confidence, 0.0, 1.0
    ))
    return _FillFit(
        magnitude=magnitude,
        color_state=color_state,
        sign_source=sign_source,
        front_x=float(left) + front,
        threshold=(low + high) / 2,
        color_confidence=color_confidence,
        confidence=confidence,
    )


def _orange_leading_segment(blue_fraction: Any, orange_fraction: Any, usable: Any, pitch: float) -> bool:
    """Whether the first segment is filled orange, i.e. the bar shows cost debt."""
    import numpy as np

    lead = np.asarray(usable, dtype=bool) & (np.arange(len(usable)) < pitch * 0.9)
    if not lead.any():
        return False
    orange = float(np.mean(orange_fraction[lead]))
    blue = float(np.mean(blue_fraction[lead]))
    return orange >= _LEADING_ORANGE_MIN_SUPPORT and orange >= _LEADING_ORANGE_DOMINANCE * blue


def _refine_front_from_luminance(
    column_value: Any,
    approximate_front: float,
    pitch: float,
    value_delta: float,
) -> float:
    """Place the front at the bloom transition rather than its trailing halo."""

    import cv2
    import numpy as np

    values = np.asarray(column_value, dtype=np.float32)
    if values.size < 4 or value_delta < 8.0:
        return approximate_front
    smooth = cv2.GaussianBlur(values.reshape(1, -1), (0, 0), 1.35)[0]
    falling = smooth[:-1] - smooth[1:]
    start = max(0, int(math.floor(approximate_front - pitch * 0.48)))
    end = min(falling.size, int(math.ceil(approximate_front + pitch * 0.12)))
    if end - start < 2:
        return approximate_front
    threshold = max(0.8, value_delta * 0.012)
    broad_runs = [
        run
        for run in _true_runs(falling > threshold)
        if run[1] > start
        and run[0] < end
        and run[1] - run[0] >= max(2, int(math.ceil(pitch * 0.18)))
    ]
    if not broad_runs:
        return approximate_front
    run_start, run_end = max(
        broad_runs,
        key=lambda run: float(falling[max(start, run[0]) : min(end, run[1])].sum()),
    )
    local_start = max(start, run_start)
    local_end = min(end, run_end)
    index = local_start + int(np.argmax(falling[local_start:local_end]))
    return float(index) + 0.5


def _monotonic_front(fill_probability: Any, usable: Any) -> tuple[float | None, float]:
    import numpy as np

    probability = np.asarray(fill_probability, dtype=np.float64)
    valid = np.asarray(usable, dtype=bool)
    weight = valid.astype(np.float64)
    if weight.sum() < 4:
        return None, 0.0

    prefix_filled = np.concatenate(([0.0], np.cumsum(probability * weight)))
    prefix_empty = np.concatenate(([0.0], np.cumsum((1.0 - probability) * weight)))
    scores = prefix_filled + prefix_empty[-1] - prefix_empty
    best_indices = np.flatnonzero(np.isclose(scores, scores.max(), atol=1e-8, rtol=0))
    front: float = float((best_indices[0] + best_indices[-1]) / 2)
    if best_indices[0] == 0:
        front = 0.0
    elif best_indices[-1] == probability.size:
        front = float(probability.size)

    best = float(scores[int(front)])
    no_transition = max(float(scores[0]), float(scores[-1]))
    quality = np.clip((best - no_transition) / max(1.0, weight.sum() * 0.18) + 0.45, 0.0, 1.0)

    index = int(front)
    if 0 < index < probability.size:
        before = float(probability[max(0, index - 2) : index].mean())
        after = float(probability[index : min(probability.size, index + 2)].mean())
        if before > after + 1e-6:
            fraction = np.clip((before - 0.5) / (before - after), 0.0, 1.0)
            front = float(index - 1 + fraction)
    return front, float(quality)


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
