from __future__ import annotations

from dataclasses import asdict, dataclass, field
from functools import lru_cache
from importlib.resources import files
import logging
import math
import time
from typing import Any, Literal

import numpy as np

from .ocr_engine import OCREngine
from .battle_cost_recognition import BattleCostModelLayer, CostBadgeROIConfig, CostDecision, resolve_cost_badge_roi
from .cost_badge_localization import (
    CostBadgeLocalization,
    CostBadgeLocalizationConfig,
    CostBadgeLocalizer,
    CostBadgeVisualAnchorTracker,
)
from .raid import (
    RaidResult,
    bounds_from_box,
    extract_raid_fields,
    find_auto_line,
    find_cost_label_line,
    find_cost_label_lines,
    find_cost_value_line,
    extract_timer_value,
    find_boss_hp_line,
    find_timer_line,
    parse_cost_value,
    parse_hp_pair,
)
from .raid_skills import RaidSkillAnalyzer
from .raid_skills import RaidSkillFrameDetection
from .schemas import OCRDump
from .session_aggregator import parse_raid_timer_ms

logger = logging.getLogger(__name__)
_INFERENCE_NOT_SUPPLIED = object()

_EMA_ALPHA = 0.2
_MIN_SAMPLES_FOR_REOCR = 3
_TEAM_RESET_THRESHOLD_MS = 3_000
_CROP_PADDING = 15
_COST_SEARCH_PADDING = 0
_COST_RECOGNITION_PADDING = 12
_COST_MAX_HORIZONTAL_SKEW_DEGREES = 10.0
_COST_LOCAL_LEFT_WIDTHS = 0.5
_COST_LOCAL_RIGHT_WIDTHS = 0.5
_COST_LOCAL_BOTTOM_HEIGHTS = 2.5
_MIN_COST_FALLBACK_CONFIDENCE = 0.7
_COST_VALUE_CENTER_HORIZONTAL_MARGIN_WIDTHS = 0.35
_COST_COLOR_MIN_SUPPORT_RATIO = 0.05
_COST_COLOR_DOMINANCE_RATIO = 3.0
_COST_COLOR_MIN_SATURATION = 50
_COST_COLOR_MIN_VALUE = 20
_COST_ORANGE_HUE_RANGE = (5, 30)
_COST_BLUE_HUE_RANGE = (85, 125)
_COST_BADGE_MASK_EROSION_SIZE = 5
BRIGHTNESS_DARK_THRESHOLD = 90.0
BRIGHTNESS_RECOVERY_THRESHOLD = 105.0


@dataclass
class AxisAlignedBox:
    left: float
    top: float
    right: float
    bottom: float


@dataclass
class RaidFieldTracker:
    avg_box: AxisAlignedBox | None = None
    sample_count: int = 0

    def update_box(self, box: AxisAlignedBox) -> None:
        if self.avg_box is None:
            self.avg_box = AxisAlignedBox(
                left=box.left, top=box.top, right=box.right, bottom=box.bottom
            )
        else:
            alpha = _EMA_ALPHA
            inv = 1.0 - alpha
            self.avg_box = AxisAlignedBox(
                left=inv * self.avg_box.left + alpha * box.left,
                top=inv * self.avg_box.top + alpha * box.top,
                right=inv * self.avg_box.right + alpha * box.right,
                bottom=inv * self.avg_box.bottom + alpha * box.bottom,
            )
        self.sample_count += 1


@dataclass(frozen=True)
class RaidBrightnessSample:
    value: float
    state: str
    darkened_triggered: bool
    recovery_triggered: bool


CostColorState = Literal["negative", "nonnegative", "unknown"]
CostValueSource = Literal["classifier", "ocr"]


@dataclass(frozen=True)
class CostColorEvidence:
    state: CostColorState
    region_xyxy: tuple[int, int, int, int] | None
    orange_support: int
    blue_support: int
    pixel_count: int
    anchor_source: Literal["current", "tracked", "sift", "missing"]


@dataclass
class RaidTracker:
    hp_tracker: RaidFieldTracker = field(default_factory=RaidFieldTracker)
    timer_tracker: RaidFieldTracker = field(default_factory=RaidFieldTracker)
    negative_cost_tracker: RaidFieldTracker = field(default_factory=RaidFieldTracker)
    nonnegative_cost_tracker: RaidFieldTracker = field(default_factory=RaidFieldTracker)
    cost_label_tracker: RaidFieldTracker = field(default_factory=RaidFieldTracker)
    auto_tracker: RaidFieldTracker = field(default_factory=RaidFieldTracker)
    skill_analyzer: RaidSkillAnalyzer | None = None
    cost_classifier: BattleCostModelLayer | None = None
    cost_classifier_roi: CostBadgeROIConfig = field(default_factory=CostBadgeROIConfig)
    # This is intentionally separate from cost_label_tracker, which continues
    # to serve raid-skill ROI geometry.  It is an OCR-established visual
    # baseline used only to bound and validate current-frame SIFT matching.
    cost_badge_anchor_tracker: CostBadgeVisualAnchorTracker = field(
        default_factory=CostBadgeVisualAnchorTracker
    )
    cost_badge_localizer: CostBadgeLocalizer = field(default_factory=CostBadgeLocalizer)
    # The production default deliberately ignores OCR digits.  The established
    # OCR path remains available as an explicit fallback mode for model rollout
    # validation or rollback.
    cost_source: CostValueSource = "classifier"
    timer_max_ms: int = 270_000
    last_frame_detections: tuple[RaidSkillFrameDetection, ...] = field(
        default_factory=tuple,
        init=False,
    )
    last_field_diagnostics: dict[str, Any] = field(default_factory=dict, init=False)
    prev_remaining_hp: int | None = None
    prev_total_hp: int | None = None
    prev_timer_ms: int | None = None
    prev_timer_text: str | None = None
    prev_cost: int | None = None
    prev_classifier_cost: int | None = None
    brightness_is_dark: bool = False

    def extract(
        self,
        dump: OCRDump,
        image_array: Any,
        engine: OCREngine,
        *,
        frame_index: int | None = None,
        video_time_ms: int | None = None,
        cost_decision: CostDecision | None | object = _INFERENCE_NOT_SUPPLIED,
        skill_detections: tuple[RaidSkillFrameDetection, ...] | object = _INFERENCE_NOT_SUPPLIED,
    ) -> RaidResult:
        if self.cost_source == "classifier":
            return self._extract_classifier_cost(
                dump,
                image_array,
                engine,
                frame_index=frame_index,
                video_time_ms=video_time_ms,
                cost_decision=cost_decision,
                skill_detections=skill_detections,
            )
        if self.cost_source == "ocr":
            return self._extract_ocr_cost(
                dump,
                image_array,
                engine,
                frame_index=frame_index,
                video_time_ms=video_time_ms,
            )
        raise ValueError(f"Unsupported cost source: {self.cost_source!r}")

    def prepared_cost_classifier_input(
        self, image_array: Any
    ) -> tuple[Any, CostColorState] | None:
        """Return the crop established during the latest ordered preparation."""

        diagnostic = self.last_field_diagnostics.get("cost", {})
        classifier = diagnostic.get("classifier") or {}
        region = classifier.get("region_xyxy")
        color = (diagnostic.get("color_evidence") or {}).get("state", "unknown")
        if not isinstance(region, (list, tuple)) or len(region) != 4:
            return None
        left, top, right, bottom = (int(value) for value in region)
        if right <= left or bottom <= top:
            return None
        return np.ascontiguousarray(image_array[top:bottom, left:right]), color

    def prepared_skill_frame_input(
        self, image_array: Any
    ) -> tuple[Any, tuple[int, int, int, int]] | None:
        """Resolve the latest named-anchor skill ROI without running a model."""

        if self.skill_analyzer is None:
            return None
        roi = resolve_raid_skill_roi(
            image_array,
            cost_box=self.cost_label_tracker.avg_box,
            auto_box=self.auto_tracker.avg_box,
            timer_box=self.timer_tracker.avg_box,
            midpoint_ratio=self.skill_analyzer.config.roi_vertical_midpoint_ratio,
        )
        return (image_array, roi) if roi is not None else None

    def _extract_ocr_cost(
        self,
        dump: OCRDump,
        image_array: Any,
        engine: OCREngine,
        *,
        frame_index: int | None = None,
        video_time_ms: int | None = None,
    ) -> RaidResult:
        primary = extract_raid_fields(dump)

        hp_line = find_boss_hp_line(dump.lines)
        timer_line = find_timer_line(dump.lines)
        cost_label_line = find_cost_label_line(dump.lines)
        cost_line = find_cost_value_line(dump.lines, cost_label_line)
        cost_color_anchor = (
            _box_from_ocr_box(cost_label_line.box)
            if cost_label_line is not None and cost_label_line.box
            else self.cost_label_tracker.avg_box
        )
        cost_color_evidence = detect_cost_color(
            image_array,
            cost_color_anchor,
            anchor_source=(
                "current"
                if cost_label_line is not None and cost_label_line.box
                else "tracked" if cost_color_anchor is not None else "missing"
            ),
        )
        raw_primary_cost = primary.cost
        primary.cost = normalize_cost_sign(primary.cost, cost_color_evidence.state)

        if self._is_team_timer_reset(primary.timer):
            self.reset_scene_epoch()
        hp_problem = self._detect_hp_problem(primary)
        timer_problem = self._detect_timer_problem(primary)
        cost_problem = self._detect_cost_problem(primary)
        cost_bbox_skew_degrees = (
            _box_horizontal_skew_degrees(cost_line.box)
            if cost_line is not None and cost_line.box
            else None
        )
        cost_bbox_skewed = (
            cost_bbox_skew_degrees is not None
            and cost_bbox_skew_degrees >= _COST_MAX_HORIZONTAL_SKEW_DEGREES
        )
        if cost_bbox_skewed:
            cost_problem = "cost_bbox_skewed"
        verify_cost_sign = (
            cost_problem is None
            and cost_color_evidence.state == "unknown"
            and self.prev_cost is not None
            and self.prev_cost < 0
            and primary.cost is not None
            and primary.cost >= 0
        )
        cost_fallback_state, cost_fallback_tracker = self._select_cost_tracker(
            cost_color_evidence.state
        )
        self.last_field_diagnostics = {
            "boss_hp": _field_evidence(
                [primary.boss_remaining_hp, primary.boss_total_hp], hp_problem, hp_line
            ),
            "timer": _field_evidence(primary.timer, timer_problem, timer_line),
            "cost": _field_evidence(primary.cost, cost_problem, cost_line),
        }
        cost_diagnostic = self.last_field_diagnostics["cost"]
        cost_diagnostic["primary"]["raw_value"] = raw_primary_cost
        cost_diagnostic["color_evidence"] = asdict(cost_color_evidence)
        cost_diagnostic["fallback_bbox_state"] = cost_fallback_state
        cost_diagnostic["bbox_skew_degrees"] = cost_bbox_skew_degrees
        cost_diagnostic["fallback_method"] = None
        cost_diagnostic["local_detection_candidates"] = []
        classifier_decision: CostDecision | None = None
        if self.cost_classifier is not None and cost_color_anchor is not None:
            roi = resolve_cost_badge_roi(image_array, cost_color_anchor, self.cost_classifier_roi)
            if roi is None:
                cost_diagnostic["classifier"] = {"accepted": False, "issue": "roi_missing"}
            else:
                left, top, right, bottom = roi
                try:
                    classifier_decision = self.cost_classifier.predict(image_array[top:bottom, left:right], cost_color_evidence.state)
                    classifier_payload = classifier_decision.diagnostics()
                    classifier_payload["region_xyxy"] = [left, top, right, bottom]
                    cost_diagnostic["classifier"] = classifier_payload
                except (TypeError, ValueError, RuntimeError) as exc:
                    logger.warning("Battle-cost classifier failed: %s", exc)
                    cost_diagnostic["classifier"] = {"accepted": False, "issue": "inference_failure", "detail": str(exc), "region_xyxy": [left, top, right, bottom]}
        result = primary
        selected_sources = {
            "boss_hp": "primary" if hp_problem is None else "missing",
            "timer": "primary" if timer_problem is None else "missing",
            "cost": "primary" if cost_problem is None else "missing",
        }

        # Attempt re-OCR for HP and the timer. Both problems were established
        # from `primary` above and each fallback reads only its own tracked box,
        # so the two crops are independent and share one recognition call. The
        # results are still applied in the original order because the timer
        # candidate is built from the HP fallback's outcome.
        hp_reocr_attempted = (
            hp_problem is not None
            and self.hp_tracker.sample_count >= _MIN_SAMPLES_FOR_REOCR
        )
        timer_reocr_attempted = (
            timer_problem is not None
            and self.timer_tracker.sample_count >= _MIN_SAMPLES_FOR_REOCR
        )
        hp_crop = timer_crop = None
        if hp_reocr_attempted:
            logger.debug("HP anomaly detected: %s; attempting re-OCR", hp_problem)
            hp_crop = self._prepare_field_reocr(
                "boss_hp", image_array, self.hp_tracker
            )
        if timer_reocr_attempted:
            logger.debug("Timer anomaly detected: %s; attempting re-OCR", timer_problem)
            timer_crop = self._prepare_field_reocr(
                "timer", image_array, self.timer_tracker
            )
        hp_lines, timer_lines = self._recognize_field_reocr_crops(
            engine, hp_crop, timer_crop
        )

        if hp_reocr_attempted:
            reocr_hp = (
                self._finish_hp_reocr(hp_lines) if hp_lines is not None else None
            )
            if reocr_hp is not None:
                remaining, total = reocr_hp
                candidate = RaidResult(
                    boss_remaining_hp=remaining,
                    boss_total_hp=total,
                    timer=primary.timer,
                    cost=primary.cost,
                )
                candidate_problem = self._detect_hp_problem(candidate)
                self._finish_fallback(
                    "boss_hp", [remaining, total], candidate_problem
                )
                if candidate_problem is None:
                    result = candidate
                    hp_problem = None
                    selected_sources["boss_hp"] = "fallback"
            else:
                self._finish_unparsed_fallback("boss_hp", "remaining_hp_parse_failure")

        if timer_reocr_attempted:
            reocr_timer = (
                self._finish_timer_reocr(timer_lines)
                if timer_lines is not None
                else None
            )
            if reocr_timer is not None:
                candidate = RaidResult(
                    boss_remaining_hp=result.boss_remaining_hp,
                    boss_total_hp=result.boss_total_hp,
                    timer=reocr_timer,
                    cost=result.cost,
                )
                candidate_problem = self._detect_timer_problem(candidate)
                self._finish_fallback("timer", reocr_timer, candidate_problem)
                if candidate_problem is None:
                    result = candidate
                    timer_problem = None
                    selected_sources["timer"] = "fallback"
            else:
                self._finish_unparsed_fallback("timer", "timer_parse_failure")

        raw_reocr_cost: int | None = None
        cost_fallback_attempted = False
        if cost_bbox_skewed and cost_line is not None and cost_line.box:
            logger.info(
                "Cost bbox skewed %.1f degrees; attempting axis-aligned re-OCR",
                cost_bbox_skew_degrees,
            )
            cost_fallback_attempted = True
            raw_reocr_cost = self._reocr_cost_from_box(
                image_array,
                engine,
                box=_box_from_ocr_box(cost_line.box),
                method="axis_aligned_current_bbox",
            )
        elif (
            (cost_problem is not None or verify_cost_sign)
            and cost_color_anchor is not None
        ):
            if verify_cost_sign:
                logger.info(
                    "Cost sign transition detected: %s -> %s; attempting re-OCR",
                    self.prev_cost,
                    primary.cost,
                )
            else:
                logger.info("Cost anomaly detected: %s; attempting re-OCR", cost_problem)
            cost_fallback_attempted = True
            raw_reocr_cost = self._reocr_cost_from_local_detection(
                image_array,
                engine,
                label_box=cost_color_anchor,
            )
        elif (
            (cost_problem is not None or verify_cost_sign)
            and cost_fallback_tracker is not None
            and cost_fallback_tracker.sample_count >= _MIN_SAMPLES_FOR_REOCR
        ):
            cost_fallback_attempted = True
            raw_reocr_cost = self._reocr_cost(
                image_array,
                engine,
                tracker=cost_fallback_tracker,
                tracker_state=cost_fallback_state,
            )
        if cost_fallback_attempted:
            if raw_reocr_cost is not None:
                reocr_cost = normalize_cost_sign(
                    raw_reocr_cost, cost_color_evidence.state
                )
                candidate = RaidResult(
                    boss_remaining_hp=result.boss_remaining_hp,
                    boss_total_hp=result.boss_total_hp,
                    timer=result.timer,
                    cost=reocr_cost,
                )
                candidate_problem = self._detect_cost_problem(candidate)
                self._finish_fallback("cost", reocr_cost, candidate_problem)
                self.last_field_diagnostics["cost"]["fallback"][
                    "raw_value"
                ] = raw_reocr_cost
                if candidate_problem is None and (
                    cost_problem is not None or reocr_cost < 0
                ):
                    result = candidate
                    cost_problem = None
                    selected_sources["cost"] = "fallback"
            else:
                self._finish_unparsed_fallback("cost", "cost_parse_failure")

        # A classifier candidate is independent evidence. It can recover a
        # failed OCR read immediately, corroborate OCR, or repair a stable OCR
        # disagreement after two classifier observations; a single conflict is
        # deliberately held to avoid committing an animated bad frame.
        if classifier_decision is not None and classifier_decision.accepted:
            classifier_value = classifier_decision.final_value
            assert classifier_value is not None
            if result.cost is None:
                result = RaidResult(result.boss_remaining_hp, result.boss_total_hp, result.timer, classifier_value)
                cost_problem = None
                selected_sources["cost"] = "classifier"
                cost_diagnostic["classifier_selected"] = "ocr_missing"
            elif result.cost == classifier_value:
                cost_diagnostic["classifier_selected"] = "corroborated"
            elif self.prev_classifier_cost == classifier_value:
                result = RaidResult(result.boss_remaining_hp, result.boss_total_hp, result.timer, classifier_value)
                cost_problem = None
                selected_sources["cost"] = "classifier"
                cost_diagnostic["classifier_selected"] = "temporal_disagreement_repair"
            else:
                cost_diagnostic["classifier_selected"] = "conflict_pending_temporal"

        # Failed candidates never replace the primary.  Emit conservative values
        # without advancing trusted state so the next frame is still checked
        # against the last fresh accepted observation.
        if hp_problem is not None:
            if self.prev_remaining_hp is not None:
                result = RaidResult(
                    boss_remaining_hp=self.prev_remaining_hp,
                    boss_total_hp=self.prev_total_hp,
                    timer=result.timer,
                    cost=result.cost,
                )
                selected_sources["boss_hp"] = "held_last_valid"
            else:
                result = RaidResult(
                    boss_remaining_hp=None,
                    boss_total_hp=None,
                    timer=result.timer,
                    cost=result.cost,
                )
                selected_sources["boss_hp"] = "missing"
        if timer_problem is not None:
            result = RaidResult(
                boss_remaining_hp=result.boss_remaining_hp,
                boss_total_hp=result.boss_total_hp,
                timer=self.prev_timer_text or "",
                cost=result.cost,
            )
            selected_sources["timer"] = (
                "held_last_valid" if self.prev_timer_text is not None else "missing"
            )
        if cost_problem is not None:
            result = RaidResult(
                boss_remaining_hp=result.boss_remaining_hp,
                boss_total_hp=result.boss_total_hp,
                timer=result.timer,
                cost=None,
            )
            selected_sources["cost"] = "missing"

        final_values = {
            "boss_hp": [result.boss_remaining_hp, result.boss_total_hp],
            "timer": result.timer,
            "cost": result.cost,
        }
        for name, problem in (
            ("boss_hp", hp_problem),
            ("timer", timer_problem),
            ("cost", cost_problem),
        ):
            diagnostic = self.last_field_diagnostics[name]
            diagnostic["selected_source"] = selected_sources[name]
            diagnostic["final_value"] = final_values[name]
            diagnostic["final_issue"] = problem

        # Update bbox trackers on successful reads
        if selected_sources["boss_hp"] == "primary" and hp_line is not None and hp_line.box:
            left, top, right, bottom = bounds_from_box(hp_line.box)
            self.hp_tracker.update_box(
                AxisAlignedBox(left=left, top=top, right=right, bottom=bottom)
            )

        if selected_sources["timer"] == "primary" and timer_line is not None and timer_line.box:
            left, top, right, bottom = bounds_from_box(timer_line.box)
            self.timer_tracker.update_box(
                AxisAlignedBox(left=left, top=top, right=right, bottom=bottom)
            )

        if cost_label_line is not None and cost_label_line.box:
            self.cost_label_tracker.update_box(_box_from_ocr_box(cost_label_line.box))

        auto_line = find_auto_line(dump.lines, cost_label_line)
        if auto_line is not None and auto_line.box:
            self.auto_tracker.update_box(_box_from_ocr_box(auto_line.box))

        if (
            selected_sources["cost"] == "primary"
            and cost_line is not None
            and cost_line.box
            and cost_color_evidence.state != "unknown"
        ):
            left, top, right, bottom = bounds_from_box(cost_line.box)
            tracker = (
                self.negative_cost_tracker
                if cost_color_evidence.state == "negative"
                else self.nonnegative_cost_tracker
            )
            tracker.update_box(AxisAlignedBox(left=left, top=top, right=right, bottom=bottom))

        # Update previous values for next-frame comparison
        if selected_sources["boss_hp"] in {"primary", "fallback"} and result.boss_remaining_hp is not None:
            self.prev_remaining_hp = result.boss_remaining_hp
        if selected_sources["boss_hp"] in {"primary", "fallback"} and result.boss_total_hp is not None:
            self.prev_total_hp = result.boss_total_hp
        timer_ms = parse_raid_timer_ms(result.timer)
        if selected_sources["timer"] in {"primary", "fallback"} and timer_ms is not None:
            self.prev_timer_ms = timer_ms
            self.prev_timer_text = result.timer
        if selected_sources["cost"] in {"primary", "fallback", "classifier"} and result.cost is not None:
            self.prev_cost = result.cost
        if classifier_decision is not None and classifier_decision.accepted:
            self.prev_classifier_cost = classifier_decision.final_value

        brightness_sample = self._update_brightness_state(image_array)
        skills = []
        self.last_frame_detections = ()
        if self.skill_analyzer is not None:
            if frame_index is None or video_time_ms is None:
                raise ValueError(
                    "Raid skill analysis requires frame_index and video_time_ms"
                )
            frame_detections = ()
            roi_xyxy = resolve_raid_skill_roi(
                image_array,
                cost_box=self.cost_label_tracker.avg_box,
                auto_box=self.auto_tracker.avg_box,
                timer_box=self.timer_tracker.avg_box,
                midpoint_ratio=self.skill_analyzer.config.roi_vertical_midpoint_ratio,
            )
            if roi_xyxy is not None:
                inference_started = time.perf_counter()
                frame_detections = self.skill_analyzer.analyze_frame(
                    image_array,
                    roi_xyxy,
                    frame_index=frame_index,
                    video_time_ms=video_time_ms,
                )
                inference_ms = (time.perf_counter() - inference_started) * 1000.0
            else:
                inference_ms = 0.0
            self.last_frame_detections = tuple(frame_detections)
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug(
                    "Raid skill frame timing frame=%d time_ms=%d detections=%d "
                    "inference_ms=%.3f",
                    frame_index,
                    video_time_ms,
                    len(frame_detections),
                    inference_ms,
                )
            skills = [item.result for item in frame_detections]
        return RaidResult(
            boss_remaining_hp=result.boss_remaining_hp,
            boss_total_hp=result.boss_total_hp,
            timer=result.timer,
            cost=result.cost,
            frame_brightness=brightness_sample.value,
            brightness_state=brightness_sample.state,
            brightness_darkened_triggered=brightness_sample.darkened_triggered,
            brightness_recovery_triggered=brightness_sample.recovery_triggered,
            skills=skills,
        )

    def _extract_classifier_cost(
        self,
        dump: OCRDump,
        image_array: Any,
        engine: OCREngine,
        *,
        frame_index: int | None,
        video_time_ms: int | None,
        cost_decision: CostDecision | None | object,
        skill_detections: tuple[RaidSkillFrameDetection, ...] | object,
    ) -> RaidResult:
        """Extract raid fields while making the badge classifier the sole cost source."""
        hp_line = find_boss_hp_line(dump.lines)
        timer_line = find_timer_line(dump.lines)
        remaining_hp, total_hp = parse_hp_pair(hp_line.text if hp_line else "")
        primary = RaidResult(
            boss_remaining_hp=remaining_hp,
            boss_total_hp=total_hp,
            timer=extract_timer_value(timer_line.text if timer_line else ""),
            # Do not parse, normalize, track, or repair OCR cost digits here.
            cost=None,
        )
        if self._is_team_timer_reset(primary.timer):
            self.reset_scene_epoch()
        hp_problem = self._detect_hp_problem(primary)
        timer_problem = self._detect_timer_problem(primary)
        cost_label_candidates = find_cost_label_lines(dump.lines)
        cost_label_line = _select_classifier_cost_label(
            cost_label_candidates,
            image_array,
            anchor=self.cost_badge_anchor_tracker.anchor,
            roi_config=self.cost_classifier_roi,
            max_anchor_distance_widths=(
                self.cost_badge_anchor_tracker.config.max_center_distance_badge_widths
            ),
        )
        current_label_box = (
            _box_from_ocr_box(cost_label_line.box)
            if cost_label_line is not None and cost_label_line.box
            else None
        )
        cost_issue: str | None = None
        classifier_decision: CostDecision | None = None
        cost_color_evidence = CostColorEvidence(
            state="unknown", region_xyxy=None, orange_support=0, blue_support=0,
            pixel_count=0, anchor_source="missing",
        )
        self.last_field_diagnostics = {
            "boss_hp": _field_evidence(
                [primary.boss_remaining_hp, primary.boss_total_hp], hp_problem, hp_line
            ),
            "timer": _field_evidence(primary.timer, timer_problem, timer_line),
            "cost": _field_evidence(None, None, cost_label_line),
        }
        cost_diagnostic = self.last_field_diagnostics["cost"]
        cost_diagnostic["cost_label_candidates"] = [
            asdict(line) for line in cost_label_candidates
        ]
        cost_diagnostic["current_cost_label"] = (
            asdict(cost_label_line) if cost_label_line is not None else None
        )
        cost_diagnostic["current_label_bbox_xyxy"] = (
            [current_label_box.left, current_label_box.top, current_label_box.right, current_label_box.bottom]
            if current_label_box is not None else None
        )
        cost_diagnostic["classifier"] = None
        cost_diagnostic["localizer"] = None
        cost_diagnostic["anchor"] = None
        cost_diagnostic["selected_source"] = "missing"
        result = primary
        selected_sources = {
            "boss_hp": "primary" if hp_problem is None else "missing",
            "timer": "primary" if timer_problem is None else "missing",
            "cost": "missing",
        }

        # A current OCR label establishes the stable geometry.  On an OCR miss,
        # an accepted localizer match is the only way to create a current-frame
        # classifier ROI; no prior box is ever used directly for inference.
        classifier_label_box = current_label_box
        classifier_anchor_source: Literal["current", "sift", "missing"] = "current" if current_label_box is not None else "missing"
        classifier_geometry_source: Literal["current", "tracked"] = "current"
        if current_label_box is not None:
            usable_current_roi = resolve_cost_badge_roi(
                image_array, current_label_box, self.cost_classifier_roi
            )
            updated_anchor = (
                self.cost_badge_anchor_tracker.update_from_label(
                    current_label_box, image_array.shape[:2]
                )
                if usable_current_roi is not None
                else self.cost_badge_anchor_tracker.anchor
            )
            if updated_anchor is not None:
                # The current OCR box confirms presence. Once the stable visual
                # anchor exists, its median geometry owns crop scale and position
                # so a partial COST detection cannot shrink the model input.
                classifier_label_box = updated_anchor.label_box(
                    self.cost_badge_anchor_tracker.config
                )
                classifier_geometry_source = "tracked"
            cost_diagnostic["anchor"] = {
                "source": "current",
                "sample_count": self.cost_badge_anchor_tracker.sample_count,
                "established": updated_anchor is not None,
                "usable": usable_current_roi is not None,
                "frame_size": [image_array.shape[1], image_array.shape[0]],
            }
        else:
            anchor = self.cost_badge_anchor_tracker.anchor
            cost_diagnostic["anchor"] = {
                "source": "missing",
                "sample_count": self.cost_badge_anchor_tracker.sample_count,
                "established": anchor is not None,
                "usable": False,
                "frame_size": [image_array.shape[1], image_array.shape[0]],
            }
            if self.cost_classifier is None:
                cost_issue = "classifier_unavailable"
            else:
                try:
                    localization = self.cost_badge_localizer.localize(image_array, anchor)
                except (TypeError, ValueError, RuntimeError) as exc:
                    logger.warning("Battle-cost localizer failed: %s", exc)
                    localization = CostBadgeLocalization(
                        accepted=False, issue="localizer_failure", label_box=None,
                        badge_box=None, search_region_xyxy=None, template_keypoint_count=0,
                        local_keypoint_count=0, good_match_count=0, inlier_count=0,
                        inlier_ratio=None, scale=None, rotation_degrees=None,
                    )
                cost_diagnostic["localizer"] = localization.diagnostics()
                if localization.accepted:
                    assert localization.label_box is not None
                    assert anchor is not None
                    classifier_label_box = anchor.label_box(
                        self.cost_badge_anchor_tracker.config
                    )
                    classifier_anchor_source = "sift"
                    classifier_geometry_source = "tracked"
                    cost_diagnostic["anchor"]["source"] = "sift"
                else:
                    cost_issue = localization.issue or "cost_label_missing"

        if cost_issue is not None:
            cost_diagnostic["classifier"] = {"accepted": False, "issue": cost_issue}
        elif (
            self.cost_classifier is None
            and cost_decision is _INFERENCE_NOT_SUPPLIED
        ):
            cost_issue = "classifier_unavailable"
            cost_diagnostic["classifier"] = {"accepted": False, "issue": cost_issue}
        else:
            assert classifier_label_box is not None
            cost_color_evidence = detect_cost_color(
                image_array, classifier_label_box, anchor_source=classifier_anchor_source
            )
            roi = resolve_cost_badge_roi(
                image_array, classifier_label_box, self.cost_classifier_roi
            )
            if roi is None:
                cost_issue = "roi_invalid_or_out_of_bounds"
                cost_diagnostic["classifier"] = {"accepted": False, "issue": cost_issue}
            else:
                left, top, right, bottom = roi
                try:
                    if cost_decision is _INFERENCE_NOT_SUPPLIED:
                        assert self.cost_classifier is not None
                        classifier_decision = self.cost_classifier.predict(
                            image_array[top:bottom, left:right],
                            cost_color_evidence.state,
                        )
                    else:
                        classifier_decision = cost_decision
                    if classifier_decision is None:
                        cost_issue = "classifier_candidate_missing"
                        cost_diagnostic["classifier"] = {
                            "accepted": False,
                            "issue": cost_issue,
                            "region_xyxy": [left, top, right, bottom],
                            "selection_reason": "no_precomputed_candidate",
                        }
                    else:
                        payload = classifier_decision.diagnostics()
                        payload["region_xyxy"] = [left, top, right, bottom]
                        payload["anchor_source"] = classifier_anchor_source
                        payload["geometry_source"] = classifier_geometry_source
                        if cost_decision is not _INFERENCE_NOT_SUPPLIED:
                            payload["selection_reason"] = "offline_microbatch_candidate"
                        cost_diagnostic["classifier"] = payload
                    if classifier_decision is not None and classifier_decision.accepted:
                        assert classifier_decision.final_value is not None
                        result.cost = classifier_decision.final_value
                        selected_sources["cost"] = "classifier"
                    elif classifier_decision is not None:
                        cost_issue = classifier_decision.issue or "classifier_rejected"
                except (TypeError, ValueError, RuntimeError) as exc:
                    logger.warning("Battle-cost classifier failed: %s", exc)
                    cost_issue = "inference_failure"
                    cost_diagnostic["classifier"] = {
                        "accepted": False, "issue": cost_issue, "detail": str(exc),
                        "region_xyxy": [left, top, right, bottom],
                    }
        cost_diagnostic["color_evidence"] = asdict(cost_color_evidence)

        # Both problems come from `primary`, and neither fallback touches the
        # other's tracked box, so one recognition call covers both crops. The
        # application order below is unchanged: the timer candidate still reads
        # the HP fallback's committed `result`.
        hp_reocr_attempted = (
            hp_problem is not None
            and self.hp_tracker.sample_count >= _MIN_SAMPLES_FOR_REOCR
        )
        timer_reocr_attempted = (
            timer_problem is not None
            and self.timer_tracker.sample_count >= _MIN_SAMPLES_FOR_REOCR
        )
        hp_crop = timer_crop = None
        if hp_reocr_attempted:
            hp_crop = self._prepare_field_reocr(
                "boss_hp", image_array, self.hp_tracker
            )
        if timer_reocr_attempted:
            timer_crop = self._prepare_field_reocr(
                "timer", image_array, self.timer_tracker
            )
        hp_lines, timer_lines = self._recognize_field_reocr_crops(
            engine, hp_crop, timer_crop
        )

        if hp_reocr_attempted:
            reocr_hp = (
                self._finish_hp_reocr(hp_lines) if hp_lines is not None else None
            )
            if reocr_hp is not None:
                remaining, total = reocr_hp
                candidate = RaidResult(remaining, total, result.timer, result.cost)
                candidate_problem = self._detect_hp_problem(candidate)
                self._finish_fallback("boss_hp", [remaining, total], candidate_problem)
                if candidate_problem is None:
                    result = candidate
                    hp_problem = None
                    selected_sources["boss_hp"] = "fallback"
            else:
                self._finish_unparsed_fallback("boss_hp", "remaining_hp_parse_failure")

        if timer_reocr_attempted:
            reocr_timer = (
                self._finish_timer_reocr(timer_lines)
                if timer_lines is not None
                else None
            )
            if reocr_timer is not None:
                candidate = RaidResult(result.boss_remaining_hp, result.boss_total_hp, reocr_timer, result.cost)
                candidate_problem = self._detect_timer_problem(candidate)
                self._finish_fallback("timer", reocr_timer, candidate_problem)
                if candidate_problem is None:
                    result = candidate
                    timer_problem = None
                    selected_sources["timer"] = "fallback"
            else:
                self._finish_unparsed_fallback("timer", "timer_parse_failure")

        if hp_problem is not None:
            result = RaidResult(
                self.prev_remaining_hp, self.prev_total_hp, result.timer, result.cost
            )
            selected_sources["boss_hp"] = "held_last_valid" if self.prev_remaining_hp is not None else "missing"
        if timer_problem is not None:
            result = RaidResult(
                result.boss_remaining_hp, result.boss_total_hp,
                self.prev_timer_text or "", result.cost,
            )
            selected_sources["timer"] = "held_last_valid" if self.prev_timer_text is not None else "missing"

        final_values = {
            "boss_hp": [result.boss_remaining_hp, result.boss_total_hp],
            "timer": result.timer,
            "cost": result.cost,
        }
        for name, problem in (("boss_hp", hp_problem), ("timer", timer_problem), ("cost", cost_issue)):
            diagnostic = self.last_field_diagnostics[name]
            diagnostic["selected_source"] = selected_sources[name]
            diagnostic["final_value"] = final_values[name]
            diagnostic["final_issue"] = problem

        if selected_sources["boss_hp"] == "primary" and hp_line is not None and hp_line.box:
            self.hp_tracker.update_box(_box_from_ocr_box(hp_line.box))
        if selected_sources["timer"] == "primary" and timer_line is not None and timer_line.box:
            self.timer_tracker.update_box(_box_from_ocr_box(timer_line.box))
        if current_label_box is not None:
            # This tracker is retained exclusively for raid-skill ROI anchoring.
            self.cost_label_tracker.update_box(current_label_box)
        auto_line = find_auto_line(dump.lines, cost_label_line)
        if auto_line is not None and auto_line.box:
            self.auto_tracker.update_box(_box_from_ocr_box(auto_line.box))

        if selected_sources["boss_hp"] in {"primary", "fallback"} and result.boss_remaining_hp is not None:
            self.prev_remaining_hp = result.boss_remaining_hp
        if selected_sources["boss_hp"] in {"primary", "fallback"} and result.boss_total_hp is not None:
            self.prev_total_hp = result.boss_total_hp
        timer_ms = parse_raid_timer_ms(result.timer)
        if selected_sources["timer"] in {"primary", "fallback"} and timer_ms is not None:
            self.prev_timer_ms, self.prev_timer_text = timer_ms, result.timer
        if selected_sources["cost"] == "classifier" and result.cost is not None:
            self.prev_cost = result.cost

        brightness_sample = self._update_brightness_state(image_array)
        skills: list[Any] = []
        self.last_frame_detections = ()
        if self.skill_analyzer is not None:
            if frame_index is None or video_time_ms is None:
                raise ValueError("Raid skill analysis requires frame_index and video_time_ms")
            roi_xyxy = resolve_raid_skill_roi(
                image_array, cost_box=self.cost_label_tracker.avg_box,
                auto_box=self.auto_tracker.avg_box, timer_box=self.timer_tracker.avg_box,
                midpoint_ratio=self.skill_analyzer.config.roi_vertical_midpoint_ratio,
            )
            frame_detections = ()
            if skill_detections is not _INFERENCE_NOT_SUPPLIED:
                frame_detections = skill_detections
            elif roi_xyxy is not None:
                frame_detections = self.skill_analyzer.analyze_frame(
                    image_array, roi_xyxy, frame_index=frame_index, video_time_ms=video_time_ms
                )
            self.last_frame_detections = tuple(frame_detections)
            skills = [item.result for item in frame_detections]
        return RaidResult(
            result.boss_remaining_hp, result.boss_total_hp, result.timer, result.cost,
            frame_brightness=brightness_sample.value, brightness_state=brightness_sample.state,
            brightness_darkened_triggered=brightness_sample.darkened_triggered,
            brightness_recovery_triggered=brightness_sample.recovery_triggered, skills=skills,
        )

    def _detect_hp_problem(self, result: RaidResult) -> str | None:
        if result.boss_remaining_hp is None:
            return "remaining_hp_parse_failure"
        if result.boss_total_hp is None:
            return "total_hp_parse_failure"
        if (
            self.prev_total_hp is not None
            and result.boss_total_hp != self.prev_total_hp
        ):
            return "total_hp_changed"
        if (
            self.prev_remaining_hp is not None
            and result.boss_remaining_hp > self.prev_remaining_hp
        ):
            return "remaining_hp_increased"
        return None

    def _detect_timer_problem(self, result: RaidResult) -> str | None:
        if not result.timer:
            return "timer_parse_failure"
        timer_ms = parse_raid_timer_ms(result.timer)
        if timer_ms is None:
            return "timer_parse_failure"
        if timer_ms > self.timer_max_ms:
            return "timer_out_of_range"
        if self.prev_timer_ms is not None and timer_ms > self.prev_timer_ms:
            return "timer_increased"
        return None

    def reset_scene_epoch(self) -> None:
        """Forget held field values at an authoritative non-raid boundary."""
        self.prev_remaining_hp = None
        self.prev_total_hp = None
        self.prev_timer_ms = None
        self.prev_timer_text = None
        self.prev_cost = None
        self.prev_classifier_cost = None
        self.brightness_is_dark = False

    def _is_team_timer_reset(self, timer: str) -> bool:
        """Treat a sufficiently large timer increase as a new team attempt."""
        timer_ms = parse_raid_timer_ms(timer)
        return (
            timer_ms is not None
            and self.prev_timer_ms is not None
            and timer_ms - self.prev_timer_ms >= _TEAM_RESET_THRESHOLD_MS
        )

    def _detect_cost_problem(self, result: RaidResult) -> str | None:
        if result.cost is None:
            return "cost_parse_failure"
        return None

    def _update_brightness_state(self, image_array: Any) -> RaidBrightnessSample:
        brightness = _mean_frame_brightness(image_array)
        config = self.skill_analyzer.config if self.skill_analyzer is not None else None
        dark_threshold = (
            getattr(config, "brightness_dark_threshold", BRIGHTNESS_DARK_THRESHOLD)
            if config is not None
            else BRIGHTNESS_DARK_THRESHOLD
        )
        recovery_threshold = (
            getattr(
                config,
                "brightness_recovery_threshold",
                BRIGHTNESS_RECOVERY_THRESHOLD,
            )
            if config is not None
            else BRIGHTNESS_RECOVERY_THRESHOLD
        )
        darkened_triggered = False
        recovery_triggered = False
        if self.brightness_is_dark:
            if brightness >= recovery_threshold:
                self.brightness_is_dark = False
                recovery_triggered = True
        elif brightness < dark_threshold:
            self.brightness_is_dark = True
            darkened_triggered = True
        return RaidBrightnessSample(
            value=brightness,
            state="dark" if self.brightness_is_dark else "normal",
            darkened_triggered=darkened_triggered,
            recovery_triggered=recovery_triggered,
        )

    def _prepare_field_reocr(
        self, name: str, image_array: Any, tracker: RaidFieldTracker
    ) -> Any | None:
        """Open the fallback diagnostic and return the crop awaiting recognition.

        Returns ``None`` both when the tracked box is missing (nothing is
        recorded, so ``_finish_unparsed_fallback`` stays a no-op) and when the
        crop cannot be cut (``attempted`` is already recorded), matching the
        two distinct early exits of the original per-field re-OCR helpers.
        """

        box = tracker.avg_box
        if box is None:
            return None
        self._start_fallback(name, image_array, box)
        return _crop_from_box(image_array, box)

    def _recognize_field_reocr_crops(
        self,
        engine: OCREngine,
        hp_crop: Any | None,
        timer_crop: Any | None,
    ) -> tuple[Any | None, Any | None]:
        """Recognize the independent HP and timer crops in one engine call.

        The two fallbacks read different tracked boxes and neither mutates the
        other's, so their recognition can share a single call. Under the offline
        analyzer that call is one owner-thread acquisition instead of two.
        ``None`` means "no crop was submitted" and is distinct from an empty
        line list.
        """

        if hp_crop is not None and timer_crop is not None:
            lines = engine.recognize_crops([hp_crop, timer_crop])
            if len(lines) == 2:
                return lines[0:1], lines[1:2]
            # An engine that does not answer one line per crop gives no safe way
            # to split the batch, and attributing one field's text to the other
            # would corrupt evidence. Fall back to the original per-crop calls.
            return (
                engine.recognize_crops([hp_crop]),
                engine.recognize_crops([timer_crop]),
            )
        return (
            engine.recognize_crops([hp_crop]) if hp_crop is not None else None,
            engine.recognize_crops([timer_crop]) if timer_crop is not None else None,
        )

    def _finish_hp_reocr(self, lines: Any) -> tuple[int | None, int | None] | None:
        self._record_fallback_lines("boss_hp", lines)
        if not lines:
            return None
        text = lines[0].text
        remaining, total = parse_hp_pair(text)
        if remaining is None:
            return None
        return remaining, total

    def _finish_timer_reocr(self, lines: Any) -> str | None:
        self._record_fallback_lines("timer", lines)
        if not lines:
            return None
        timer = extract_timer_value(lines[0].text)
        return timer if timer else None

    def _reocr_cost(
        self,
        image_array: Any,
        engine: OCREngine,
        *,
        tracker: RaidFieldTracker,
        tracker_state: str | None,
    ) -> int | None:
        box = tracker.avg_box
        if box is None:
            return None
        self.last_field_diagnostics["cost"]["fallback_bbox_state"] = tracker_state
        return self._reocr_cost_from_box(
            image_array,
            engine,
            box=box,
            method="averaged_bbox",
        )

    def _reocr_cost_from_local_detection(
        self,
        image_array: Any,
        engine: OCREngine,
        *,
        label_box: AxisAlignedBox,
    ) -> int | None:
        search_box = _cost_local_detection_box(image_array, label_box)
        self._start_fallback(
            "cost", image_array, search_box, padding=_COST_SEARCH_PADDING
        )
        diagnostic = self.last_field_diagnostics["cost"]
        diagnostic["fallback_method"] = "local_detection"
        search_crop = _crop_from_box(
            image_array, search_box, padding=_COST_SEARCH_PADDING
        )
        if search_crop is None:
            return None
        detected_boxes = engine.detect_text(search_crop)
        candidate_payloads: list[dict[str, Any]] = []
        recognition_items: list[tuple[dict[str, Any], Any]] = []
        for local_box in detected_boxes:
            global_box = _translated_ocr_box(
                local_box,
                x_offset=search_box.left,
                y_offset=search_box.top,
            )
            axis_box = _box_from_ocr_box(global_box)
            accepted = _is_cost_local_candidate(axis_box, label_box)
            candidate_payloads.append(
                {
                    "box": global_box,
                    "region_xyxy": list(
                        _padded_box_xyxy(
                            image_array,
                            axis_box,
                            padding=_COST_RECOGNITION_PADDING,
                        )
                    ),
                    "accepted_spatially": accepted,
                    "text": None,
                    "confidence": None,
                    "parsed_value": None,
                    "issue": (
                        "recognition_missing"
                        if accepted
                        else "outside_cost_value_slot"
                    ),
                }
            )
            if accepted:
                crop = _crop_from_box(
                    image_array,
                    axis_box,
                    padding=_COST_RECOGNITION_PADDING,
                )
                if crop is not None:
                    recognition_items.append((candidate_payloads[-1], crop))
        diagnostic["local_detection_candidates"] = candidate_payloads
        if not recognition_items:
            self._record_fallback_lines("cost", [])
            return None
        crops = [crop for _, crop in recognition_items]
        lines = engine.recognize_crops(crops, profile="default")
        evidence_lines: list[Any] = []
        parsed_candidates: list[tuple[float, int, dict[str, Any]]] = []
        for (payload, _), line in zip(recognition_items, lines):
            parsed = parse_cost_value(line.text)
            payload["text"] = line.text
            payload["confidence"] = line.score
            payload["parsed_value"] = parsed
            score = float(line.score) if line.score is not None else None
            confident = (
                score is not None and score >= _MIN_COST_FALLBACK_CONFIDENCE
            )
            payload["issue"] = (
                "cost_parse_failure"
                if parsed is None
                else "cost_low_confidence" if not confident else None
            )
            evidence_lines.append(
                type(line)(
                    text=line.text,
                    score=line.score,
                    box=payload["box"],
                )
            )
            if parsed is not None and confident:
                parsed_candidates.append(
                    (
                        score,
                        parsed,
                        payload,
                    )
                )
        self._record_fallback_lines("cost", evidence_lines)
        if not parsed_candidates:
            return None
        selected_score, selected_value, selected_payload = max(
            parsed_candidates, key=lambda item: item[0]
        )
        selected_payload["selected"] = True
        diagnostic["fallback"]["confidence"] = (
            selected_score if selected_score >= 0.0 else None
        )
        return selected_value

    def _reocr_cost_from_box(
        self,
        image_array: Any,
        engine: OCREngine,
        *,
        box: AxisAlignedBox,
        method: str,
    ) -> int | None:
        self._start_fallback(
            "cost", image_array, box, padding=_COST_RECOGNITION_PADDING
        )
        self.last_field_diagnostics["cost"]["fallback_method"] = method
        crop = _crop_from_box(
            image_array,
            box,
            padding=_COST_RECOGNITION_PADDING,
        )
        if crop is None:
            return None
        lines = engine.recognize_crops([crop], profile="default")
        self._record_fallback_lines("cost", lines)
        for line in lines:
            if (
                line.score is None
                or float(line.score) < _MIN_COST_FALLBACK_CONFIDENCE
            ):
                continue
            cost = parse_cost_value(line.text)
            if cost is not None:
                return cost
        return None

    def _select_cost_tracker(
        self, color_state: CostColorState
    ) -> tuple[str | None, RaidFieldTracker | None]:
        if color_state == "negative":
            return "negative", self.negative_cost_tracker
        if color_state == "nonnegative":
            return "nonnegative", self.nonnegative_cost_tracker
        if self.prev_cost is not None:
            if self.prev_cost < 0:
                return "negative", self.negative_cost_tracker
            return "nonnegative", self.nonnegative_cost_tracker
        candidates = (
            ("negative", self.negative_cost_tracker),
            ("nonnegative", self.nonnegative_cost_tracker),
        )
        state, tracker = max(candidates, key=lambda item: item[1].sample_count)
        return (state, tracker) if tracker.sample_count else (None, None)

    def _start_fallback(
        self,
        name: str,
        image_array: Any,
        box: AxisAlignedBox,
        *,
        padding: int = _CROP_PADDING,
    ) -> None:
        diagnostic = self.last_field_diagnostics.setdefault(name, {})
        diagnostic["attempted"] = True
        diagnostic["region_xyxy"] = list(
            _padded_box_xyxy(image_array, box, padding=padding)
        )
        diagnostic["fallback"] = {
            "value": None,
            "confidence": None,
            "issue": None,
            "lines": [],
            "region_xyxy": diagnostic["region_xyxy"],
        }

    def _record_fallback_lines(self, name: str, lines: Any) -> None:
        diagnostic = self.last_field_diagnostics.setdefault(name, {})
        payloads = [asdict(line) for line in lines]
        diagnostic["lines"] = payloads
        fallback = diagnostic.setdefault("fallback", {})
        fallback["lines"] = payloads
        scores = [line.score for line in lines if line.score is not None]
        fallback["confidence"] = max(scores) if scores else None

    def _finish_fallback(self, name: str, value: Any, issue: str | None) -> None:
        diagnostic = self.last_field_diagnostics[name]
        fallback = diagnostic.setdefault("fallback", {})
        fallback["value"] = value
        fallback["issue"] = issue
        diagnostic["accepted"] = issue is None

    def _finish_unparsed_fallback(self, name: str, issue: str) -> None:
        diagnostic = self.last_field_diagnostics[name]
        if not diagnostic.get("attempted"):
            return
        self._finish_fallback(name, None, issue)


def detect_cost_color(
    image_array: Any,
    cost_label_box: AxisAlignedBox | None,
    *,
    anchor_source: Literal["current", "tracked", "sift", "missing"] = "missing",
) -> CostColorEvidence:
    if (
        cost_label_box is None
        or image_array.ndim != 3
        or image_array.shape[2] < 3
    ):
        return CostColorEvidence(
            state="unknown",
            region_xyxy=None,
            orange_support=0,
            blue_support=0,
            pixel_count=0,
            anchor_source=anchor_source,
        )
    cv2 = _cv2()
    localization_config = CostBadgeLocalizationConfig()
    native_mask = _cost_badge_body_mask(
        localization_config.asset_filename,
        localization_config.asset_label_rect[3],
        _COST_BADGE_MASK_EROSION_SIZE,
    )
    native_height, native_width = native_mask.shape
    label_left, label_top, label_right, _ = localization_config.asset_label_rect
    observed_label_width = cost_label_box.right - cost_label_box.left
    if observed_label_width <= 0.0:
        return CostColorEvidence(
            state="unknown",
            region_xyxy=None,
            orange_support=0,
            blue_support=0,
            pixel_count=0,
            anchor_source=anchor_source,
        )
    scale = observed_label_width / (label_right - label_left)
    asset_left = cost_label_box.left - label_left * scale
    asset_top = cost_label_box.top - label_top * scale

    height, width = image_array.shape[:2]
    left = max(0, min(width, int(math.floor(asset_left))))
    right = max(0, min(width, int(math.ceil(asset_left + native_width * scale))))
    top = max(
        0,
        min(
            height,
            int(math.floor(asset_top + localization_config.asset_label_rect[3] * scale)),
        ),
    )
    bottom = max(0, min(height, int(math.ceil(asset_top + native_height * scale))))
    region = (left, top, right, bottom)
    if right <= left or bottom <= top:
        return CostColorEvidence(
            state="unknown",
            region_xyxy=region,
            orange_support=0,
            blue_support=0,
            pixel_count=0,
            anchor_source=anchor_source,
        )
    transform = np.array(
        [
            [scale, 0.0, asset_left - left],
            [0.0, scale, asset_top - top],
        ],
        dtype=np.float32,
    )
    mask = cv2.warpAffine(
        native_mask,
        transform,
        (right - left, bottom - top),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    ) > 0
    pixel_count = int(np.count_nonzero(mask))
    if pixel_count == 0:
        return CostColorEvidence(
            state="unknown",
            region_xyxy=region,
            orange_support=0,
            blue_support=0,
            pixel_count=0,
            anchor_source=anchor_source,
        )

    pixels = image_array[top:bottom, left:right, :3]
    if pixels.dtype != np.uint8:
        pixels = np.clip(pixels, 0, 255).astype(np.uint8)
    hue, saturation, value = cv2.split(cv2.cvtColor(pixels, cv2.COLOR_BGR2HSV))
    chromatic = (
        mask
        & (saturation >= _COST_COLOR_MIN_SATURATION)
        & (value >= _COST_COLOR_MIN_VALUE)
    )
    orange_support = int(
        np.count_nonzero(
            chromatic
            & (hue >= _COST_ORANGE_HUE_RANGE[0])
            & (hue <= _COST_ORANGE_HUE_RANGE[1])
        )
    )
    blue_support = int(
        np.count_nonzero(
            chromatic
            & (hue >= _COST_BLUE_HUE_RANGE[0])
            & (hue <= _COST_BLUE_HUE_RANGE[1])
        )
    )
    minimum_support = max(
        1, int(np.ceil(pixel_count * _COST_COLOR_MIN_SUPPORT_RATIO))
    )
    state: CostColorState = "unknown"
    if (
        orange_support >= minimum_support
        and orange_support >= blue_support * _COST_COLOR_DOMINANCE_RATIO
    ):
        state = "negative"
    elif (
        blue_support >= minimum_support
        and blue_support >= orange_support * _COST_COLOR_DOMINANCE_RATIO
    ):
        state = "nonnegative"
    return CostColorEvidence(
        state=state,
        region_xyxy=region,
        orange_support=orange_support,
        blue_support=blue_support,
        pixel_count=pixel_count,
        anchor_source=anchor_source,
    )


@lru_cache(maxsize=4)
def _cost_badge_body_mask(
    asset_filename: str,
    body_top: float,
    erosion_size: int,
) -> np.ndarray:
    cv2 = _cv2()
    payload = files("kronos_analyzer").joinpath("data", asset_filename).read_bytes()
    image = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None or image.ndim != 3 or image.shape[2] != 4:
        raise ValueError("battle-cost color asset must be an RGBA image")
    row_indices = np.arange(image.shape[0], dtype=np.float32)[:, None]
    mask = ((image[:, :, 3] > 128) & (row_indices >= body_top)).astype(np.uint8) * 255
    if erosion_size > 1:
        kernel = np.ones((erosion_size, erosion_size), dtype=np.uint8)
        mask = cv2.erode(mask, kernel, iterations=1)
    mask.setflags(write=False)
    return mask


def _cv2() -> Any:
    import cv2

    return cv2


def normalize_cost_sign(value: int | None, state: CostColorState) -> int | None:
    if value is None:
        return None
    if state == "negative":
        return -abs(value)
    if state == "nonnegative":
        return abs(value)
    return value


def _box_horizontal_skew_degrees(box: list[list[float]]) -> float | None:
    if len(box) < 2 or len(box[0]) < 2 or len(box[1]) < 2:
        return None
    delta_x = float(box[1][0]) - float(box[0][0])
    delta_y = float(box[1][1]) - float(box[0][1])
    if delta_x == 0.0 and delta_y == 0.0:
        return None
    angle = math.degrees(math.atan2(delta_y, delta_x))
    return abs((angle + 90.0) % 180.0 - 90.0)


def _cost_local_detection_box(
    image_array: Any, label_box: AxisAlignedBox
) -> AxisAlignedBox:
    height, width = image_array.shape[:2]
    label_width = max(1.0, label_box.right - label_box.left)
    label_height = max(1.0, label_box.bottom - label_box.top)
    return AxisAlignedBox(
        left=max(0.0, label_box.left - _COST_LOCAL_LEFT_WIDTHS * label_width),
        top=max(0.0, label_box.top),
        right=min(
            float(width),
            label_box.right + _COST_LOCAL_RIGHT_WIDTHS * label_width,
        ),
        bottom=min(
            float(height),
            label_box.bottom + _COST_LOCAL_BOTTOM_HEIGHTS * label_height,
        ),
    )


def _is_cost_local_candidate(
    candidate: AxisAlignedBox, label_box: AxisAlignedBox
) -> bool:
    label_width = max(1.0, label_box.right - label_box.left)
    center_x = (candidate.left + candidate.right) / 2.0
    center_y = (candidate.top + candidate.bottom) / 2.0
    return (
        center_y > label_box.bottom
        and center_x
        >= label_box.left
        - _COST_VALUE_CENTER_HORIZONTAL_MARGIN_WIDTHS * label_width
        and center_x
        <= label_box.right
        + _COST_VALUE_CENTER_HORIZONTAL_MARGIN_WIDTHS * label_width
    )


def _translated_ocr_box(
    box: list[list[float]], *, x_offset: float, y_offset: float
) -> list[list[float]]:
    return [
        [float(point[0]) + x_offset, float(point[1]) + y_offset]
        for point in box
    ]


def _crop_from_box(
    image_array: Any,
    box: AxisAlignedBox,
    *,
    padding: int = _CROP_PADDING,
) -> Any:
    left, top, right, bottom = _padded_box_xyxy(
        image_array, box, padding=padding
    )
    if right <= left or bottom <= top:
        return None
    return image_array[top:bottom, left:right]


def _field_evidence(value: Any, issue: str | None, line: Any) -> dict[str, Any]:
    lines = [asdict(line)] if line is not None else []
    return {
        # Legacy keys remain available to the viewer while schema-v7 readers
        # consume the explicit primary/fallback candidate objects below.
        "initial_issue": issue,
        "attempted": False,
        "accepted": False,
        "region_xyxy": None,
        "lines": [],
        "final_issue": issue,
        "primary": {
            "value": value,
            "confidence": line.score if line is not None else None,
            "issue": issue,
            "lines": lines,
        },
        "fallback": None,
        "selected_source": "primary" if issue is None else "missing",
        "final_value": value,
    }


def _padded_box_xyxy(
    image_array: Any,
    box: AxisAlignedBox,
    *,
    padding: int = _CROP_PADDING,
) -> tuple[int, int, int, int]:
    h, w = image_array.shape[:2]
    return (
        max(0, int(box.left) - padding),
        max(0, int(box.top) - padding),
        min(w, int(box.right) + padding),
        min(h, int(box.bottom) + padding),
    )


def resolve_raid_skill_roi(
    image_array: Any,
    *,
    cost_box: AxisAlignedBox | None,
    auto_box: AxisAlignedBox | None,
    timer_box: AxisAlignedBox | None,
    midpoint_ratio: float,
) -> tuple[int, int, int, int] | None:
    if cost_box is None or auto_box is None or timer_box is None:
        return None
    if not 0.0 <= midpoint_ratio <= 1.0:
        raise ValueError("Raid skill ROI midpoint ratio must be between 0 and 1")
    height, width = image_array.shape[:2]
    timer_center_y = (timer_box.top + timer_box.bottom) / 2.0
    auto_center_y = (auto_box.top + auto_box.bottom) / 2.0
    interpolated_top = (
        timer_center_y * (1.0 - midpoint_ratio)
        + auto_center_y * midpoint_ratio
    )
    left = max(0, min(width, int(round(cost_box.right))))
    top = max(0, min(height, int(round(interpolated_top))))
    right = max(0, min(width, int(round(auto_box.left))))
    bottom = max(0, min(height, int(round(auto_box.bottom))))
    if right <= left or bottom <= top:
        return None
    return left, top, right, bottom


def _box_from_ocr_box(box: list[list[float]]) -> AxisAlignedBox:
    left, top, right, bottom = bounds_from_box(box)
    return AxisAlignedBox(left=left, top=top, right=right, bottom=bottom)


def _select_classifier_cost_label(
    candidates: list[Any],
    image_array: Any,
    *,
    anchor: Any,
    roi_config: CostBadgeROIConfig,
    max_anchor_distance_widths: float,
) -> Any | None:
    """Choose a usable current COST label, anchored to established HUD geometry."""
    usable: list[tuple[Any, AxisAlignedBox, tuple[int, int, int, int]]] = []
    for line in candidates:
        if not line.box:
            continue
        box = _box_from_ocr_box(line.box)
        roi = resolve_cost_badge_roi(image_array, box, roi_config)
        if roi is not None:
            usable.append((line, box, roi))

    if not usable:
        return None

    if anchor is None:
        # Before a positional baseline exists, prefer an isolated HUD label to
        # merged strings such as an overlay's COST8. Preserve the historical
        # bottom-most rule within that safer candidate set.
        literal = [item for item in usable if item[0].text.strip().upper() == "COST"]
        pool = literal or usable
        return max(
            pool,
            key=lambda item: (item[1].top + item[1].bottom) / 2.0,
        )[0]

    expected_badge = anchor.badge_box()
    expected_x, expected_y = expected_badge.center
    max_distance = max_anchor_distance_widths * expected_badge.width
    nearest: tuple[float, Any] | None = None
    for line, _box, roi in usable:
        left, top, right, bottom = roi
        center_x = (left + right) / 2.0
        center_y = (top + bottom) / 2.0
        distance = math.hypot(center_x - expected_x, center_y - expected_y)
        if distance > max_distance:
            continue
        if nearest is None or distance < nearest[0]:
            nearest = (distance, line)
    return nearest[1] if nearest is not None else None


def _mean_frame_brightness(image_array: Any) -> float:
    if image_array.ndim == 2:
        return float(np.mean(image_array))
    if image_array.ndim == 3 and image_array.shape[2] >= 3:
        b = image_array[..., 0].astype(np.float32)
        g = image_array[..., 1].astype(np.float32)
        r = image_array[..., 2].astype(np.float32)
        return float(np.mean((0.114 * b) + (0.587 * g) + (0.299 * r)))
    return float(np.mean(image_array))
