from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CostGaugeTrackingConfig:
    acquisition_interval_ms: int = 1000
    reacquire_after_misses: int = 12
    separator_support_ratio: float = 0.6
    # Empty segments are navy on navy in dark scenes, so a missing separator
    # lattice does not mean the bar is missing. When the caller reports a cost
    # badge on the same frame, the separator check is diagnostic only.
    separator_support_advisory_with_badge: bool = True
    # On frames where the lattice matches, move its left edge to where the visible
    # separators are this often (video ms; 0 disables), following a bar that drifts
    # by up to ``geometry_shift_limit`` of one segment without a new search.
    geometry_shift_interval_ms: int = 1000
    geometry_shift_limit: float = 0.10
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
    # Any listed spelling anchors the roster band.  OCR frequently reads the
    # deploy button 出撃 with the variant glyph 擊 (U+64CA), which NFKC does
    # not fold, so the variant is an explicit bottom anchor.
    top_keywords: tuple[str, ...] = ("部隊4",)
    bottom_keywords: tuple[str, ...] = ("出撃", "出擊")
    min_match_score: float = 80.0


@dataclass(frozen=True)
class CharacterSelectSquadTabConfig:
    """Selected 部隊1-4 tab on the formation screen, and the deployed-run rule.

    The selected tab is navy with light text, unselected tabs are white with
    dark text, so the median brightness inside each tab label's OCR box
    separates them.  Everything is a ratio against the other tabs on the same
    frame: fades and capture overlays dim all tabs together.
    """

    # Matched against the NFKC-normalised, whitespace-stripped OCR text; group
    # 1 is the squad number.  Anchored so bare digits (the preset screen's own
    # tabs) and subtitle sentences mentioning a 部隊 never count.
    label_pattern: str = r"^部隊([1-4])$"
    # Fewer readable labels (picker overlay, preset screen, tap circles over
    # two labels) leave too little reference to call one tab dark.
    min_tabs_read: int = 3
    # Darkest tab must be at most this fraction of the median of the others...
    selected_max_ratio: float = 0.5
    # ...and the second darkest at least this fraction of that median, so a
    # single dimmed (tapped) unselected tab cannot pass as a second selection.
    unselected_min_ratio: float = 0.8
    # A deployed run of one tab is broken by tab-unknown select frames (the
    # student picker or preset editor covers the tabs) lasting at least this
    # long between two tab-known frames, each frame counting one sampling
    # step: the roster shown before may have been edited.  Time without any
    # select frame (dialogs classified as another scene) does not count.
    editing_gap_ms: int = 1000

    def __post_init__(self) -> None:
        if self.min_tabs_read < 2:
            raise ValueError("Squad tab detection needs at least two tabs to compare")
        if not 0.0 < self.selected_max_ratio < self.unselected_min_ratio <= 1.0:
            raise ValueError("Squad tab ratios must satisfy 0 < selected < unselected <= 1")
        if self.editing_gap_ms <= 0:
            raise ValueError("Squad editing gap must be positive")


@dataclass(frozen=True)
class CharacterSelectConfig:
    lv_pattern: str = r"^L[Vv][\.\s]?\d+"
    boundary: CharacterSelectBoundaryConfig = CharacterSelectBoundaryConfig()
    squad_tab: CharacterSelectSquadTabConfig = CharacterSelectSquadTabConfig()
    name_above_multiplier: float = 0.7
    row_gap_multiplier: float = 2.0
    star_above_height_multiplier: float = 1.05
    star_width_multiplier: float = 0.7
    star_bottom_padding_multiplier: float = 0.0
    star_left_trim_multiplier: float = 0.12
    star_right_trim_multiplier: float = 0.08
    # Per-slot "cannot participate" badge (student already used earlier in
    # this raid).  It sits above the slot's name plate (strikers) or beside
    # its level line (specials); association is relative to the Lv line.
    ineligible_badge_texts: tuple[str, ...] = ("参加不可",)
    ineligible_badge_above_multiplier: float = 5.0
    ineligible_badge_max_dx_multiplier: float = 4.0
    # Students with two battle modes show a small 「1番」/「2番」 tag above
    # the left end of their role strip.  Lookup goes the other way round from
    # the 参加不可 badge: only slots resolved to one of these students are
    # searched, inside the same Lv-relative area, so a missing read stays
    # ``None`` instead of looking like "no badge".  Names are compared after
    # ``normalize_match_text`` (NFKC, punctuation and spaces dropped).
    # Each name maps to the student ids of 「1番」 and 「2番」: the CharacterDB
    # rows sharing one ``MainCombatStyleId``, ordered by ``CombatStyleIndex``
    # (0 -> 1番).  Hoshino (Armed): 10098 CH0258_02 Tanker, 10099 CH0258_01
    # DamageDealer.  Shun (Swimsuit): 10143 CH0355_01, 10144 CH0355_02, both
    # DamageDealer.
    mode_badge_students: tuple[tuple[str, tuple[int, int]], ...] = (
        ("ホシノ（臨戦）", (10098, 10099)),
        ("シュン（水着）", (10143, 10144)),
    )
    # Matched against the NFKC-normalised, whitespace-stripped OCR text;
    # group 1 is the mode number.
    mode_badge_pattern: str = r"^([12])番$"


@dataclass(frozen=True)
class RaidSkillConfig:
    yolo_confidence_threshold: float = 0.25
    yolo_nms_iou_threshold: float = 0.45
    yolo_roi_canvas_scale: float = 1.5
    yolo_roi_canvas_fill_value: int = 114
    top_k: int = 5
    copy_probability_threshold: float = 0.5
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
        if not 0.0 <= self.copy_probability_threshold <= 1.0:
            raise ValueError("Raid skill copy probability threshold must be between 0 and 1")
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


@dataclass(frozen=True)
class BurstSamplingConfig:
    """Post-analysis burst pass: densify sampling right after skill-use dims end.

    A skill use dims the whole frame while a card is held. After the base pass
    has finished, dim ends are found offline from the stored per-frame luma and
    a second batch of frames is analyzed after each one. Pause menus, other
    non-raid scenes and frozen battle timers are excluded using base-pass
    evidence. Times are video milliseconds unless named ``game``.
    """

    enabled: bool = True
    # Dim detection from the HUD anchor (the pause button, ``hud_anchor.py``):
    # the hold overlay darkens the whole screen including the HUD, battlefield
    # effects never reach it. A frame is dimmed when its ``hud_luma`` is below
    # ``hud_dim_ratio`` of the rolling normal level (~195 normal, ~74 held on
    # hlRVktpP7mc). Used when at least ``hud_min_coverage`` of the eligible
    # frames have a HUD reading; otherwise whole-frame luma below.
    hud_dim_ratio: float = 0.6
    hud_min_coverage: float = 0.5
    # Whole-frame fallback: luma at least ``dim_threshold`` below the two-sided
    # normal level. Lighting drift can start a dim early here; see hud_dim_ratio.
    dim_threshold: float = 9.0
    min_dim_frames: int = 2
    release_frames: int = 2
    max_dim_ms: int = 40_000
    # A larger step between kept frames is a discontinuity (pause or scene
    # cut): a dim interrupted by it has no usable end.
    max_gap_ms: int = 120
    # Normal level: start from a high percentile over a wide window, then
    # iterate a lower percentile over non-dim frames on both sides.
    initial_level_window_ms: int = 30_000
    initial_level_percentile: float = 85.0
    level_window_ms: int = 6_000
    level_percentile: float = 30.0
    level_step_ms: int = 250
    level_iterations: int = 3
    dim_exclusion_pad_ms: int = 500
    # Pause handling from base-pass scenes and the battle timer.
    raid_scene: str = "raid"
    pause_scenes: tuple[str, ...] = ("raid_pause", "raid_notification")
    pause_pad_ms: int = 150
    frozen_timer_min_ms: int = 500
    frozen_timer_max_rate: float = 0.08
    max_timer_gap_ms: int = 2_000
    # Window after each dim end, measured in battle-timer (game) time.
    window_game_ms: int = 600
    max_window_ms: int = 3_000
    burst_fps: float = 20.0

    def __post_init__(self) -> None:
        if self.dim_threshold <= 0.0:
            raise ValueError("Burst sampling dim threshold must be positive")
        if not (0.0 < self.hud_dim_ratio < 1.0 and 0.0 <= self.hud_min_coverage <= 1.0):
            raise ValueError("Burst sampling HUD dim ratio must be in (0, 1) and coverage in [0, 1]")
        if self.min_dim_frames <= 0 or self.release_frames <= 0:
            raise ValueError("Burst sampling dim and release frame counts must be positive")
        if self.max_dim_ms <= 0 or self.max_gap_ms <= 0:
            raise ValueError("Burst sampling max dim duration and gap must be positive")
        if min(self.initial_level_window_ms, self.level_window_ms, self.level_step_ms) <= 0:
            raise ValueError("Burst sampling level windows and step must be positive")
        if not (0.0 <= self.initial_level_percentile <= 100.0 and 0.0 <= self.level_percentile <= 100.0):
            raise ValueError("Burst sampling level percentiles must be within [0, 100]")
        if self.level_iterations < 0 or self.dim_exclusion_pad_ms < 0 or self.pause_pad_ms < 0:
            raise ValueError("Burst sampling iterations and pads must not be negative")
        if self.frozen_timer_min_ms <= 0 or self.frozen_timer_max_rate < 0.0 or self.max_timer_gap_ms <= 0:
            raise ValueError("Burst sampling timer parameters are invalid")
        if self.window_game_ms <= 0 or self.max_window_ms < self.window_game_ms:
            raise ValueError("Burst sampling window must be positive and within the video-time cap")
        if self.burst_fps <= 0.0:
            raise ValueError("Burst sampling rate must be positive")

    @property
    def burst_interval_ms(self) -> float:
        return 1000.0 / self.burst_fps


@dataclass(frozen=True)
class RosterAssociationConfig:
    """Thresholds for attaching listed teams to gameplay segments by roster overlap.

    Used for both thumbnail teams (L1) and description teams (roster review).
    Overlap counts distinct students shared by a listed team and the
    segment's observed roster (skill cards plus character-select readings).
    Each segment takes its best team; ``min_margin`` is how far that team must
    beat the runner-up for the same segment, so a tie always abstains.
    """

    min_overlap: int = 2
    min_margin: int = 2
    # Same meaning as roster review's card floor: a portrait seen on under
    # this share of a segment's card detections is treated as noise.
    card_min_share: float = 0.02
    card_min_similarity_margin: float = 0.0

    def __post_init__(self) -> None:
        if self.min_overlap < 1 or self.min_margin < 1:
            raise ValueError("Thumbnail association needs a positive overlap and margin")
        if not 0.0 <= self.card_min_share < 1.0:
            raise ValueError("Card share floor must be in [0, 1)")


CHARACTER_SELECT_CONFIG = CharacterSelectConfig()
RAID_SKILL_CONFIG = RaidSkillConfig()
BURST_SAMPLING_CONFIG = BurstSamplingConfig()
ROSTER_ASSOCIATION_CONFIG = RosterAssociationConfig()
