from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CostGaugeTrackingConfig:
    acquisition_interval_ms: int = 1000
    reacquire_after_misses: int = 12
    separator_support_ratio: float = 0.6
    separator_min_contrast: float = 1.5
    search_padding_heights: float = 0.55
    scale_lower_ratio: float = 0.72
    scale_upper_ratio: float = 1.22
    coarse_scale_count: int = 13
    refinement_scale_count: int = 13
    fine_radius_pixels: float = 3.0
    fine_scale_step: float = 0.0005
    min_template_score: float = 0.85
    template_interior: tuple[int, int, int, int] = (45, 34, 215, 94)

    def __post_init__(self) -> None:
        if self.acquisition_interval_ms < 1 or self.reacquire_after_misses < 1:
            raise ValueError("Gauge retry limits must be positive")
        if not 0 < self.separator_support_ratio <= 1:
            raise ValueError("Gauge separator support must be in (0, 1]")
        if not 0 < self.scale_lower_ratio < self.scale_upper_ratio:
            raise ValueError("Gauge scale search bounds are invalid")
        if min(self.coarse_scale_count, self.refinement_scale_count) < 2:
            raise ValueError("Gauge scale search needs at least two samples")


@dataclass(frozen=True)
class CharacterSelectBoundaryConfig:
    top_keyword: str = "部隊4"
    bottom_keyword: str = "出撃"
    min_match_score: float = 80.0


@dataclass(frozen=True)
class CharacterSelectConfig:
    lv_pattern: str = r"^L[Vv][\.\s]?\d+"
    boundary: CharacterSelectBoundaryConfig = CharacterSelectBoundaryConfig()
    name_above_multiplier: float = 0.7
    row_gap_multiplier: float = 2.0
    star_above_height_multiplier: float = 1.05
    star_width_multiplier: float = 0.7
    star_bottom_padding_multiplier: float = 0.0
    star_left_trim_multiplier: float = 0.12
    star_right_trim_multiplier: float = 0.08


@dataclass(frozen=True)
class RaidSkillConfig:
    yolo_confidence_threshold: float = 0.25
    yolo_nms_iou_threshold: float = 0.45
    yolo_roi_canvas_scale: float = 1.5
    yolo_roi_canvas_fill_value: int = 114
    top_k: int = 5
    empty_probability_threshold: float = 0.5
    roi_vertical_midpoint_ratio: float = 0.5
    canonical_card_width: float = 224.0
    canonical_card_height: float = 176.0
    detector_class_name: str = "portrait"
    max_stable_x_slots: int = 3
    x_cluster_width_multiplier: float = 0.35
    brightness_dark_threshold: float = 90.0
    brightness_recovery_threshold: float = 105.0
    raised_card_top_offset_ratio: float = 0.15

    def __post_init__(self) -> None:
        if not 0.0 <= self.yolo_confidence_threshold <= 1.0:
            raise ValueError("Raid skill YOLO confidence threshold must be between 0 and 1")
        if not 0.0 <= self.yolo_nms_iou_threshold <= 1.0:
            raise ValueError("Raid skill YOLO NMS IoU threshold must be between 0 and 1")
        if self.yolo_roi_canvas_scale < 1.0:
            raise ValueError("Raid skill YOLO ROI canvas scale must be at least 1")
        if not 0 <= self.yolo_roi_canvas_fill_value <= 255:
            raise ValueError("Raid skill YOLO ROI canvas fill value must be between 0 and 255")
        if self.top_k <= 0:
            raise ValueError("Raid skill top_k must be positive")
        if not 0.0 <= self.empty_probability_threshold <= 1.0:
            raise ValueError("Raid skill empty probability threshold must be between 0 and 1")
        if not 0.0 <= self.roi_vertical_midpoint_ratio <= 1.0:
            raise ValueError("Raid skill ROI midpoint ratio must be between 0 and 1")
        if self.canonical_card_width <= 0.0 or self.canonical_card_height <= 0.0:
            raise ValueError("Raid skill canonical card dimensions must be positive")
        if not self.detector_class_name:
            raise ValueError("Raid skill detector class name must not be empty")
        if self.max_stable_x_slots <= 0:
            raise ValueError("Raid skill stable x-slot count must be positive")
        if self.x_cluster_width_multiplier <= 0.0:
            raise ValueError("Raid skill x-cluster width multiplier must be positive")
        if self.brightness_recovery_threshold <= self.brightness_dark_threshold:
            raise ValueError(
                "Raid brightness recovery threshold must exceed the dark threshold"
            )
        if self.raised_card_top_offset_ratio <= 0.0:
            raise ValueError("Raid raised-card top offset ratio must be positive")

    @property
    def canonical_card_aspect_ratio(self) -> float:
        return self.canonical_card_width / self.canonical_card_height


CHARACTER_SELECT_CONFIG = CharacterSelectConfig()
RAID_SKILL_CONFIG = RaidSkillConfig()
