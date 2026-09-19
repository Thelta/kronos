"""Team-local experimental gauge geometry and unrounded per-frame readings."""
from __future__ import annotations

from dataclasses import dataclass, field
from importlib.resources import files
import json
from time import perf_counter
from typing import Any

from .config import CostGaugeTrackingConfig
from .cost_gauge_localization import CostGaugeLayout
from .cost_bar_recognition import (detect_cost_bar, geometry_from_detection,
                                    read_cost_bar_geometry)
from .raid import find_auto_line, bounds_from_box


def _default_layout() -> CostGaugeLayout:
    return CostGaugeLayout(**json.loads(files("kronos_analyzer").joinpath(
        "data/cost_gauge.normal.experimental.json").read_text(encoding="utf-8")))


@dataclass
class CostGaugeTracker:
    config: CostGaugeTrackingConfig = field(default_factory=CostGaugeTrackingConfig)
    layout: CostGaugeLayout = field(default_factory=_default_layout)
    flash_experiment: bool = False
    _shape: tuple | None = field(default=None, init=False)
    _crop: tuple | None = field(default=None, init=False)
    _geometry: Any = field(default=None, init=False)
    _native: Any = field(default=None, init=False, repr=False)
    _misses: int = field(default=0, init=False)
    _last_acquisition_ms: int | None = field(default=None, init=False)
    _sequence_ms: int = field(default=0, init=False)
    _last_timer_ms: int | None = field(default=None, init=False)
    _timer_started: bool = field(default=False, init=False)

    def reset(self) -> None:
        self._shape = self._crop = self._geometry = None
        self._misses = 0
        self._last_acquisition_ms = None
        self._last_timer_ms = None
        self._timer_started = False

    def read(self, image: Any, dump: Any, *, video_time_ms: int | None,
             timer_ms: int | None = None) -> tuple[float | None, dict]:
        started = perf_counter()
        if self._shape != image.shape[:2]:
            self.reset()
            self._shape = image.shape[:2]
        self._sequence_ms += 1
        now = video_time_ms if video_time_ms is not None else self._sequence_ms
        evidence: dict[str, Any] = {"method": "cached_geometry", "accepted": False,
                                  "flash_experiment_enabled": self.flash_experiment}
        # AUTO can appear during the opening HUD animation. Require an observed
        # countdown step before the team's first acquisition, not mere presence.
        if timer_ms is not None:
            if self._last_timer_ms is not None and 0 < timer_ms < self._last_timer_ms:
                self._timer_started = True
            self._last_timer_ms = timer_ms
        if not self._timer_started:
            return None, dict(evidence, method="waiting_for_timer", issue="timer_not_advancing")
        if self._geometry is None:
            evidence["method"] = "acquisition"
            if self._last_acquisition_ms is not None and now-self._last_acquisition_ms < self.config.acquisition_interval_ms:
                return None, dict(evidence, issue="acquisition_cooldown")
            line = find_auto_line(dump.lines)
            if line is None:
                return None, dict(evidence, issue="auto_missing")
            self._last_acquisition_ms = now
            import cv2
            import numpy as np
            from .auto_gauge_matching import match_auto_local

            if self._native is None:
                data = files("kronos_analyzer").joinpath("data/auto_gauge_native.png").read_bytes()
                self._native = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
                if self._native is None:
                    raise ValueError("Unable to decode packaged AUTO template")
            match = match_auto_local(image, self._native, bounds_from_box(line.box), self.layout,
                                     config=self.config)
            evidence["localization"] = match
            if not match["accepted"]:
                return None, dict(evidence, issue="auto_match_failed")
            region = tuple(match["proposal"]["crop_xyxy"])
            l,t,r,b = region
            result = detect_cost_bar(image[t:b,l:r])
            if result.accepted:
                self._crop = region
                self._geometry = geometry_from_detection(result)
                self._misses = 0
                if self.flash_experiment:
                    result = self._read_geometry(image[t:b,l:r], evidence)
        else:
            l,t,r,b = self._crop
            crop = image[t:b,l:r]
            support, endpoints = self._geometry_support(crop)
            evidence["separator_support"] = support
            evidence["endpoint_support"] = endpoints
            evidence["endpoint_check_enabled"] = False
            if support < self.config.separator_support_ratio:
                self._misses += 1
                if self._misses >= self.config.reacquire_after_misses:
                    self._geometry = self._crop = None
                return None, dict(evidence, issue="cached_geometry_unverified", elapsed_ms=(perf_counter()-started)*1000)
            result = self._read_geometry(crop, evidence)
            if result.accepted:
                self._misses = 0
            else:
                self._misses += 1
                if self._misses >= self.config.reacquire_after_misses:
                    self._geometry = self._crop = None
        evidence.update(result.diagnostics(), region_xyxy=self._crop,
                        elapsed_ms=(perf_counter()-started)*1000)
        # Preserve full estimator precision; never persist the rounded `value`.
        return result.raw_value if result.accepted else None, evidence

    def _read_geometry(self, crop: Any, evidence: dict) -> Any:
        if self.flash_experiment:
            from .cost_gauge_flash_experiment import read_cost_bar_flash_experiment
            result, diagnostics = read_cost_bar_flash_experiment(crop, self._geometry)
            evidence["flash_experiment"] = diagnostics
            return result
        return read_cost_bar_geometry(crop, self._geometry)

    def _geometry_support(self, crop: Any) -> tuple[float, float]:
        """Check expected separators and endpoints without searching alternative grids."""
        import cv2
        import numpy as np
        g = self._geometry
        gray = cv2.cvtColor(crop[g.top:g.bottom], cv2.COLOR_BGR2GRAY).astype(np.float32)
        if gray.size == 0:
            return 0.0, 0.0
        profile = gray.mean(axis=0)
        gradient = np.abs(np.diff(profile))
        supports = []
        for index in [0, *np.arange(1, g.capacity), g.capacity]:
            x = int(round(g.left + index*g.pitch))
            radius = max(2, int(round(g.pitch*.18)))
            window = gradient[max(0,x-radius):min(gradient.size,x+radius+1)]
            supports.append(window.size > 0 and float(window.max()) >= self.config.separator_min_contrast)
        internal = supports[1:-1]
        return (sum(internal)/len(internal) if internal else 0.0,
                (int(supports[0])+int(supports[-1]))/2)
