"""Opt-in single-frame experiment; enabled only by explicit analyzer configuration.

Orange bloom can extend beyond a surviving blue/white positive fill. Compare
that prefix with the ordinary orange interpretation using three image strips.
This is deliberately a narrow hypothesis, not a general flash/sign solution.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Any

from .cost_bar_recognition import (
    CostBarConfig, CostBarDetection, _GeometryFit, _monotonic_front,
    _refine_front_from_luminance, read_cost_bar_geometry,
)


@dataclass(frozen=True)
class FlashExperimentConfig:
    blue_floor: float = 85.0
    blue_span: float = 100.0
    max_strip_spread_cost: float = 0.20
    min_prefix_blue: float = 160.0
    min_boundary_drop: float = 40.0
    min_candidate_cost: float = 0.15

    def __post_init__(self) -> None:
        if self.blue_span <= 0 or self.max_strip_spread_cost <= 0:
            raise ValueError("blue_span and max_strip_spread_cost must be positive")


def read_cost_bar_flash_experiment(
    image: Any, geometry: _GeometryFit,
    config: CostBarConfig | None = None,
    experiment: FlashExperimentConfig | None = None,
) -> tuple[CostBarDetection, dict[str, Any]]:
    """Return experimental detection and explicit baseline/hypothesis evidence.

No temporal evidence, roster assumptions, or geometry search is used. The
baseline result is retained unless an orange read has a consistent bright-blue
prefix ending before the orange halo. Equal-boundary white/orange conflicts
remain unresolved by this experiment and retain the baseline.
"""
    import numpy as np

    baseline = read_cost_bar_geometry(image, geometry, config)
    cfg = experiment or FlashExperimentConfig()
    diagnostics: dict[str, Any] = {
        "baseline_raw_value": baseline.raw_value,
        "selected": "baseline", "reason": "baseline_not_negative",
    }
    if not baseline.accepted or baseline.color_state != "negative":
        return baseline, diagnostics
    left, right = round(geometry.left), round(geometry.right)
    roi = image[geometry.top:geometry.bottom, left:right]
    inset = max(1, round(roi.shape[0] * 0.18))
    core = roi[inset:roi.shape[0] - inset]
    if core.shape[0] < 3:
        diagnostics["reason"] = "insufficient_strip_height"
        return baseline, diagnostics
    usable = np.ones(core.shape[1], dtype=bool)
    radius = max(1, round(geometry.pitch * 0.09))
    for boundary in np.arange(1.0, geometry.capacity) * geometry.pitch:
        center = round(boundary)
        usable[max(0, center-radius):min(usable.size, center+radius+1)] = False
    edge = max(1, round(geometry.pitch * 0.05))
    usable[:edge] = False
    usable[-edge:] = False
    strips = []
    for strip in np.array_split(core, 3):
        blue = np.median(strip[..., 0], axis=0).astype(np.float32)
        probability = np.clip((blue - cfg.blue_floor) / cfg.blue_span, 0, 1)
        front, quality = _monotonic_front(probability, usable)
        if front is None:
            diagnostics["reason"] = "insufficient_usable_columns"
            return baseline, diagnostics
        if 0 < front < usable.size:
            front = _refine_front_from_luminance(
                blue, front, geometry.pitch,
                float(blue.max() - np.percentile(blue[usable], 10)),
            )
        filled = usable & (np.arange(usable.size) < front)
        prefix_blue = float(np.median(blue[filled])) if filled.any() else 0.0
        window = max(2, round(geometry.pitch * 0.25))
        k = round(front)
        before = blue[max(0, k-window):k]
        after = blue[k:min(blue.size, k+window)]
        drop = float(before.mean()-after.mean()) if before.size and after.size else 0.0
        strips.append({"front_x": float(left+front),
                       "cost": float(np.clip((left+front-geometry.left)/geometry.pitch,
                                             0, geometry.capacity)),
                       "prefix_blue": prefix_blue, "boundary_drop": drop,
                       "quality": quality})
    values = [s["cost"] for s in strips]
    candidate = float(np.median(values))
    diagnostics.update(positive_candidate=candidate, strips=strips,
                       strip_spread=max(values)-min(values),
                       negative_candidate=baseline.raw_value)
    qualified = (
        candidate >= cfg.min_candidate_cost
        and max(values)-min(values) <= cfg.max_strip_spread_cost
        and min(s["prefix_blue"] for s in strips) >= cfg.min_prefix_blue
        and min(s["boundary_drop"] for s in strips) >= cfg.min_boundary_drop
        and baseline.magnitude is not None
        and baseline.magnitude-candidate >= cfg.max_strip_spread_cost
    )
    if not qualified:
        diagnostics["reason"] = "positive_hypothesis_not_supported"
        return baseline, diagnostics
    diagnostics.update(selected="positive_blue_prefix", reason="orange_halo_beyond_blue_prefix")
    # Preserve geometry and baseline confidence rather than inventing a higher
    # confidence from uncalibrated experimental evidence. Diagnostics expose the
    # sign conflict; a caller must not interpret acceptance as validated truth.
    result = replace(baseline, raw_value=candidate, magnitude=candidate,
                     value=math.floor(candidate*10+0.5)/10,
                     color_state="nonnegative", sign_source="bar_blue",
                     fill_front_x=geometry.left+candidate*geometry.pitch,
                     color_confidence=0.0)
    return result, diagnostics
