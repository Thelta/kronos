"""Experimental normal-gauge geometry; all boxes are source-pixel XYXY.

OCR calibration is deliberately explicit. A multiplier maps text width to
the FULL Auto widget, including transparent texture margins, not the visible
button silhouette or gauge width. The normal config encloses the segmented
area and sprite inclination; it does not use ThumbProgress's 740x22 widget.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path


@dataclass(frozen=True)
class CostGaugeLayout:
    auto_artwork_width: float
    auto_artwork_height: float
    auto_artwork_scale: float
    gauge_left_from_auto_center: float
    gauge_top_from_auto_center: float
    gauge_width: float
    gauge_height: float
    ocr_width_multiplier: float | None
    ocr_center_offset_x_units: float
    ocr_center_offset_y_units: float
    padding_x_units: float
    padding_y_units: float

    def __post_init__(self) -> None:
        for name, value in vars(self).items():
            if value is None and name == "ocr_width_multiplier":
                continue
            if not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
        for name in ("auto_artwork_width", "auto_artwork_height", "auto_artwork_scale",
                     "gauge_width", "gauge_height"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.ocr_width_multiplier is not None and self.ocr_width_multiplier <= 0:
            raise ValueError("ocr_width_multiplier must be positive")
        if min(self.padding_x_units, self.padding_y_units) < 0:
            raise ValueError("padding must be nonnegative")

    @classmethod
    def load(cls, path: str | Path) -> CostGaugeLayout:
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))


def _box(box: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    if len(box) != 4 or not all(math.isfinite(v) for v in box):
        raise ValueError("box must contain four finite coordinates")
    left, top, right, bottom = box
    if right <= left or bottom <= top:
        raise ValueError("box must have positive width and height")
    return left, top, right, bottom


def calibrate_auto_ocr(
    ocr_box: tuple[float, float, float, float],
    artwork_box: tuple[float, float, float, float],
    layout: CostGaugeLayout,
) -> dict[str, float]:
    """Measure text-to-full-widget mapping from registered native geometry.

    artwork_box must include transparent margins, not just visible pixels.
    """
    ol, ot, or_, ob = _box(ocr_box)
    al, at, ar, ab = _box(artwork_box)
    scale = (ar - al) / (layout.auto_artwork_width * layout.auto_artwork_scale)
    return {
        "ocr_width_multiplier": (ar - al) / (or_ - ol),
        "ocr_center_offset_x_units": ((al + ar - ol - or_) / 2) / scale,
        "ocr_center_offset_y_units": ((at + ab - ot - ob) / 2) / scale,
    }


def resolve_cost_gauge(
    auto_box: tuple[float, float, float, float],
    frame_size: tuple[int, int],
    layout: CostGaugeLayout,
    *,
    anchor_kind: str = "ocr",
) -> dict:
    """Resolve exact widget and padded reader crop, rejecting clipped geometry.

    frame_size is (width, height). Artwork height consistency is reported only
    for independently supplied artwork boxes, never a reconstructed OCR box.
    """
    left, top, right, bottom = _box(auto_box)
    width, height = frame_size
    if width <= 0 or height <= 0:
        raise ValueError("frame dimensions must be positive")
    if anchor_kind not in ("ocr", "artwork"):
        raise ValueError("anchor_kind must be ocr or artwork")
    result = {"accepted": False, "issue": None, "anchor_kind": anchor_kind,
              "auto_box_xyxy": list(auto_box), "gauge_xyxy": None, "crop_xyxy": None}
    if not (0 <= left < right <= width and 0 <= top < bottom <= height):
        return dict(result, issue="auto_out_of_frame")
    if anchor_kind == "ocr" and layout.ocr_width_multiplier is None:
        return dict(result, issue="ocr_calibration_missing")
    artwork_width = (right - left) * (layout.ocr_width_multiplier if anchor_kind == "ocr" else 1.0)
    scale = artwork_width / (layout.auto_artwork_width * layout.auto_artwork_scale)
    cx, cy = (left + right) / 2, (top + bottom) / 2
    if anchor_kind == "ocr":
        cx += layout.ocr_center_offset_x_units * scale
        cy += layout.ocr_center_offset_y_units * scale
    gx = cx + layout.gauge_left_from_auto_center * scale
    gy = cy + layout.gauge_top_from_auto_center * scale
    bounds = (gx, gy, gx + layout.gauge_width * scale, gy + layout.gauge_height * scale)
    px, py = layout.padding_x_units * scale, layout.padding_y_units * scale
    crop = (math.floor(bounds[0] - px), math.floor(bounds[1] - py),
            math.ceil(bounds[2] + px), math.ceil(bounds[3] + py))
    result.update(scale=scale, auto_center_xy=[cx, cy], gauge_xyxy=list(bounds),
                  gauge_rounded_xyxy=[math.floor(bounds[0]), math.floor(bounds[1]),
                                      math.ceil(bounds[2]), math.ceil(bounds[3])],
                  crop_xyxy=list(crop), artwork_height_scale_ratio=None)
    if anchor_kind == "artwork":
        result["artwork_height_scale_ratio"] = ((bottom - top) /
            (layout.auto_artwork_height * layout.auto_artwork_scale)) / scale
    if not (0 <= crop[0] < crop[2] <= width and 0 <= crop[1] < crop[3] <= height):
        return dict(result, issue="crop_out_of_frame")
    return dict(result, accepted=True)
