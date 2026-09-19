"""Verify the COST word cheaply without treating old geometry as presence.

A detector tile acquires a missing location. Subsequent OCR misses require
recognition of the word in the CURRENT frame, with no text detector pass.
The number is deliberately never read or inferred here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any

from .config import CostLabelRecoveryConfig
from .ocr_engine import OCREngine
from .schemas import OCRLine


@dataclass(frozen=True)
class CostLabelRecovery:
    line: OCRLine | None = None
    evidence: dict[str, Any] = field(default_factory=dict)


class CostLabelRecoverer:
    def __init__(self, config: CostLabelRecoveryConfig | None = None) -> None:
        self.config = config or CostLabelRecoveryConfig()
        self._shape: tuple[int, int] | None = None
        self._box: tuple[float, float, float, float] | None = None
        self._last_discovery_ms: int | None = None
        self._tile = 0
        self._misses = 0

    def _set_shape(self, shape: tuple[int, ...]) -> None:
        current = (int(shape[0]), int(shape[1]))
        if self._shape != current:
            self._shape = current
            self._box = None
            self._last_discovery_ms = None
            self._tile = 0
            self._misses = 0

    def observe(self, line: OCRLine, shape: tuple[int, ...]) -> None:
        self._set_shape(shape)
        if line.box:
            self._box = bounds(line.box)
            self._misses = 0

    def recover(
        self, image: Any, engine: OCREngine, *, video_time_ms: int | None,
    ) -> CostLabelRecovery:
        self._set_shape(image.shape)
        if not self.config.enabled:
            return CostLabelRecovery(evidence={"status": "disabled"})
        evidence: dict[str, Any] = {"status": "missing", "readings": []}
        if self._box is not None:
            line = self._verify(image, engine, self._box, evidence)
            if line is not None:
                self._misses = 0
                evidence.update(status="accepted", method="label_recognition")
                return CostLabelRecovery(line, evidence)
            self._misses += 1
            if self._misses < self.config.reacquire_after_misses:
                return CostLabelRecovery(evidence=evidence)

        # Without a timestamp, only one discovery attempt is permitted. Never
        # turn an absent HUD into a detector pass on every sampled frame.
        now = video_time_ms if video_time_ms is not None else 0
        if (self._last_discovery_ms is not None
                and now - self._last_discovery_ms < self.config.discovery_interval_ms):
            evidence["discovery"] = "cooldown"
            return CostLabelRecovery(evidence=evidence)
        self._last_discovery_ms = now
        region = self.config.discovery_regions[self._tile]
        self._tile = (self._tile + 1) % len(self.config.discovery_regions)
        h, w = image.shape[:2]
        l, t, r, b = (int(region[0]*w), int(region[1]*h), int(region[2]*w), int(region[3]*h))
        if r <= l or b <= t:
            return CostLabelRecovery(evidence=evidence)
        scale = min(self.config.discovery_scale,
                    self.config.discovery_max_width/(r-l),
                    self.config.discovery_max_height/(b-t))
        import cv2

        tile = cv2.resize(image[t:b, l:r], (max(1, round((r-l)*scale)), max(1, round((b-t)*scale))))
        sx, sy = tile.shape[1]/(r-l), tile.shape[0]/(b-t)
        detected = engine.detect_text(tile)
        # Reading all detected text once avoids using fuzzy text as proof of
        # presence. Only exact, confident recognition is accepted below.
        valid = [(box, clipped_bounds(bounds(box), tile.shape)) for box in detected if box]
        valid = [(box, rect) for box, rect in valid if rect is not None]
        if valid:
            crops = [tile[y1:y2, x1:x2] for _, (x1, y1, x2, y2) in valid]
            readings = engine.recognize_crops(crops)
            if len(readings) != len(crops):
                raise ValueError("Cost discovery recognizer returned a different crop count")
            accepted = []
            for (box, _), reading in zip(valid, readings):
                if self._accepted(reading):
                    mapped = [[float(x)/sx+l, float(y)/sy+t] for x, y in box]
                    accepted.append(OCRLine(self.config.label, reading.score, mapped))
            # Multiple matching words are ambiguous; never pick a random one.
            if len(accepted) == 1:
                line = accepted[0]
                self.observe(line, image.shape)
                evidence.update(status="accepted", method="tile_discovery",
                                region_xyxy=[l,t,r,b], score=line.score)
                return CostLabelRecovery(line, evidence)
        evidence["discovery"] = "no_unique_verified_label"
        evidence["region_xyxy"] = [l,t,r,b]
        return CostLabelRecovery(evidence=evidence)

    def _accepted(self, line: OCRLine) -> bool:
        return (line.text.strip().upper() == self.config.label.upper()
                and line.score is not None and math.isfinite(line.score)
                and line.score >= self.config.min_confidence)

    def _verify(self, image: Any, engine: OCREngine,
                box: tuple[float,float,float,float], evidence: dict[str,Any]) -> OCRLine | None:
        l,t,r,b = box
        crops, regions = [], []
        for padding in self.config.recognition_padding:
            dx, dy = (r-l)*padding, (b-t)*padding
            region = clipped_bounds((l-dx,t-dy,r+dx,b+dy), image.shape)
            if region is not None:
                x1,y1,x2,y2 = region
                crops.append(image[y1:y2,x1:x2])
                regions.append(region)
        if not crops:
            return None
        readings = engine.recognize_crops(crops)
        if len(readings) != len(crops):
            raise ValueError("Cost label recognizer returned a different crop count")
        for region, reading in zip(regions, readings):
            evidence["readings"].append({"text":reading.text,"score":reading.score,"region_xyxy":list(region)})
        accepted = [reading for reading in readings if self._accepted(reading)]
        if not accepted:
            return None
        best = max(accepted, key=lambda line: line.score)
        # Padding helps recognition; it must not inflate the badge classifier ROI.
        return OCRLine(self.config.label, best.score, [[l,t],[r,t],[r,b],[l,b]])


def bounds(box: list[list[float]]) -> tuple[float,float,float,float]:
    return min(p[0] for p in box), min(p[1] for p in box), max(p[0] for p in box), max(p[1] for p in box)


def clipped_bounds(box: tuple[float,float,float,float], shape: tuple[int,...]) -> tuple[int,int,int,int] | None:
    if not all(math.isfinite(value) for value in box):
        return None
    h,w = shape[:2]
    l,t,r,b = max(0,math.floor(box[0])), max(0,math.floor(box[1])), min(w,math.ceil(box[2])), min(h,math.ceil(box[3]))
    return (l,t,r,b) if r-l >= 2 and b-t >= 2 else None
