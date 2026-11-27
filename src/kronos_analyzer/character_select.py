from __future__ import annotations

import json
import logging
import math
import re
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .config import (
    CharacterSelectBoundaryConfig,
    CharacterSelectConfig,
    CharacterSelectSquadTabConfig,
)
from .ocr_engine import OCREngine, OCRModelPreset
from .scene_detection import detect_dialog_overlay
from .schemas import OCRDump, OCRLine
from .student_names import load_student_names, resolve_name

logger = logging.getLogger(__name__)
_DEPLOY_BOTTOM_MARGIN_HEIGHT_MULTIPLIER = 1.8


@dataclass
class StarValueResult:
    lv_text: str
    lv_box: list[list[float]]
    region: list[float]
    normal_value: str
    normal_score: float | None
    crop_value: str
    crop_score: float | None
    chosen_value: str
    chosen_source: str
    star_color: str
    crop_file: str | None = None
    threshold_value: str = ""
    threshold_score: float | None = None
    threshold_file: str | None = None


@dataclass
class _PendingStar:
    level_line: OCRLine
    region: tuple[int, int, int, int]
    color_crop: Any
    star_color: str
    normal_candidate: OCRLine | None
    image_stem: str


@dataclass
class StudentResult:
    slot_index: int
    name: str
    level: str
    star_yellow: str | None
    star_blue: str | None
    raw_name: str | None = None
    # False when the slot carries the "参加不可" badge (student already used
    # earlier in this raid), True when its badge area is visible and clear,
    # None when unknown (badge area hidden under a dialog, legacy payloads).
    eligible: bool | None = None
    # Battle mode (1 or 2) of a two-mode student, read from its 「N番」 tag.
    # None for every other student, and for a two-mode student whose tag was
    # not read on this frame.
    mode: int | None = None
    # Student id of that mode (config ``mode_badge_students``); None whenever
    # ``mode`` is None.
    student_id: int | None = None


@dataclass
class NameMatch:
    text: str
    primary_line: OCRLine
    secondary_line: OCRLine | None = None


@dataclass(frozen=True)
class Slot:
    slot_index: int
    role: str
    level_line: OCRLine
    name_region: tuple[float, float, float, float]


def extract_star_value(
    *,
    lines: list[OCRLine],
    level_line: OCRLine,
    image_array: Any,
    image_stem: str,
    output_dir: Path | None,
    engine: OCREngine,
    config: CharacterSelectConfig,
    model_preset: OCRModelPreset | None = None,
) -> StarValueResult | None:
    """Resolve one star through the same batched policy as roster extraction."""
    results = _extract_star_values(
        lines=lines,
        level_lines=[level_line],
        image_array=image_array,
        image_stem=image_stem,
        output_dir=output_dir,
        engine=engine,
        config=config,
        model_preset=model_preset,
    )
    return results[0] if results else None


def _prepare_star(
    *,
    lines: list[OCRLine],
    level_line: OCRLine,
    image_array: Any,
    image_stem: str,
    config: CharacterSelectConfig,
) -> _PendingStar | None:
    region = box_to_region(
        level_line.box,
        above_height_multiplier=config.star_above_height_multiplier,
        width_multiplier=config.star_width_multiplier,
        bottom_padding_multiplier=config.star_bottom_padding_multiplier,
        left_trim_multiplier=config.star_left_trim_multiplier,
        right_trim_multiplier=config.star_right_trim_multiplier,
    )
    if region is None:
        return None

    normal_candidate = find_digit_candidate_above_lv(
        lines,
        level_line,
        above_height_multiplier=config.star_above_height_multiplier,
        width_multiplier=config.star_width_multiplier,
        bottom_padding_multiplier=config.star_bottom_padding_multiplier,
        left_trim_multiplier=config.star_left_trim_multiplier,
        right_trim_multiplier=config.star_right_trim_multiplier,
    )
    color_crop = crop_above_box(
        image_array,
        level_line.box,
        above_height_multiplier=config.star_above_height_multiplier,
        width_multiplier=config.star_width_multiplier,
        bottom_padding_multiplier=config.star_bottom_padding_multiplier,
        left_trim_multiplier=config.star_left_trim_multiplier,
        right_trim_multiplier=config.star_right_trim_multiplier,
    )
    star_color = detect_star_color(color_crop)

    return _PendingStar(
        level_line=level_line,
        region=region,
        color_crop=color_crop,
        star_color=star_color,
        normal_candidate=normal_candidate,
        image_stem=image_stem,
    )


def _extract_star_values(
    *,
    lines: list[OCRLine],
    level_lines: list[OCRLine],
    image_array: Any,
    image_stem: str,
    output_dir: Path | None,
    engine: OCREngine,
    config: CharacterSelectConfig,
    model_preset: OCRModelPreset | None,
) -> list[StarValueResult]:
    """Resolve stars in stable slot order with at most two mobile batches.

    Full-frame mobile evidence wins when it is valid for the detected badge
    colour.  The remaining crops share one normal digits batch; only its
    abstentions share a second fixed-threshold batch.
    """
    pending = [
        candidate
        for index, level_line in enumerate(level_lines, start=1)
        if (
            candidate := _prepare_star(
                lines=lines,
                level_line=level_line,
                image_array=image_array,
                image_stem=f"{image_stem}.slot_{index}",
                config=config,
            )
        ) is not None
    ]
    original_lines: dict[int, OCRLine | None] = {}
    unresolved: list[int] = []
    for index, candidate in enumerate(pending):
        normal = candidate.normal_candidate
        if normal is not None and _validate_star_value(
            normalize_to_digits(normal.text), candidate.star_color
        ):
            continue
        unresolved.append(index)
    if unresolved:
        recognized = engine.recognize_crops(
            [pending[index].color_crop for index in unresolved],
            profile="digits",
            model_preset=model_preset,
        )
        if len(recognized) != len(unresolved):
            raise ValueError("star recognizer returned a different result count")
        original_lines = dict(zip(unresolved, recognized, strict=True))

    threshold_lines: dict[int, OCRLine | None] = {}
    threshold_crops: dict[int, Any] = {}
    threshold_needed = [
        index
        for index in unresolved
        if not _validate_star_value(
            normalize_to_digits((original_lines.get(index).text if original_lines.get(index) else "")),
            pending[index].star_color,
        )
    ]
    if threshold_needed:
        for index in threshold_needed:
            gray = cv2.cvtColor(pending[index].color_crop, cv2.COLOR_BGR2GRAY)
            _, threshold_crops[index] = cv2.threshold(
                gray, 120, 255, cv2.THRESH_BINARY
            )
        recognized = engine.recognize_crops(
            [threshold_crops[index] for index in threshold_needed],
            profile="digits",
            model_preset=model_preset,
        )
        if len(recognized) != len(threshold_needed):
            raise ValueError("threshold star recognizer returned a different result count")
        threshold_lines = dict(zip(threshold_needed, recognized, strict=True))

    results: list[StarValueResult] = []
    for index, candidate in enumerate(pending):
        normal = candidate.normal_candidate
        original = original_lines.get(index)
        threshold = threshold_lines.get(index)
        normal_value = normal.text if normal is not None else ""
        original_value = original.text if original is not None else ""
        threshold_value = threshold.text if threshold is not None else ""
        chosen_value = _validate_star_value(normalize_to_digits(normal_value), candidate.star_color)
        chosen_source = "normal"
        if not chosen_value:
            chosen_value = _validate_star_value(normalize_to_digits(original_value), candidate.star_color)
            chosen_source = "specialized"
        if not chosen_value:
            chosen_value = _validate_star_value(normalize_to_digits(threshold_value), candidate.star_color)
            chosen_source = "thresholded"
        if not chosen_value:
            continue
        crop_file = None
        threshold_file = None
        if output_dir is not None and original is not None:
            crop_file = _write_star_crop_dump(
                output_dir, candidate.image_stem, candidate.color_crop, [original], "slot_lv"
            )
        if output_dir is not None and threshold is not None:
            threshold_file = _write_star_crop_dump(
                output_dir, candidate.image_stem, threshold_crops[index], [threshold], "slot_lv_threshold"
            )
        results.append(StarValueResult(
            lv_text=candidate.level_line.text,
            lv_box=candidate.level_line.box,
            region=[float(value) for value in candidate.region],
            normal_value=normal_value,
            normal_score=normal.score if normal is not None else None,
            crop_value=original_value,
            crop_score=original.score if original is not None else None,
            chosen_value=chosen_value,
            chosen_source=chosen_source,
            star_color=candidate.star_color,
            crop_file=crop_file,
            threshold_value=threshold_value,
            threshold_score=threshold.score if threshold is not None else None,
            threshold_file=threshold_file,
        ))
    return results


def _write_star_crop_dump(
    output_dir: Path,
    image_stem: str,
    crop: Any,
    lines: list[OCRLine],
    suffix: str,
) -> str:
    path = output_dir / f"{image_stem}.{suffix}.png"
    cv2.imwrite(str(path), crop)
    dump = OCRDump(path.name, len(lines), "\n".join(line.text for line in lines if line.text), lines)
    (output_dir / f"{image_stem}.{suffix}.json").write_text(
        json.dumps(asdict(dump), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (output_dir / f"{image_stem}.{suffix}.txt").write_text(
        render_text_dump(dump), encoding="utf-8"
    )
    return path.name


@dataclass
class SquadTabMeasurement:
    squad: int
    text: str
    # left, top, right, bottom of the tab label's OCR box (frame pixels).
    box: list[float]
    # Median luma inside that box; None when the box falls outside the frame.
    median_brightness: float | None


@dataclass
class SquadSelection:
    """Which 部隊 tab is selected on one formation frame (None: unknown)."""

    selected_squad: int | None
    # "selected", "too_few_tabs", "no_dark_tab" or "ambiguous".
    reason: str
    tabs: list[SquadTabMeasurement]
    # Darkest / second-darkest tab brightness over the median of the others.
    darkest_ratio: float | None = None
    second_ratio: float | None = None


def _visible_formation_lines(dump: OCRDump, image_stem: str = "") -> tuple[Any, list[OCRLine]]:
    """Drop OCR lines inside a recognised dialog panel; return (overlay, lines)."""
    lines = dump.lines
    overlay = detect_dialog_overlay(dump)
    overlay_box = overlay.box if overlay is not None else None
    if overlay_box is not None:
        lines = mask_lines_in_region(lines, overlay_box)
        logger.info(
            "Character select %s for %s: masked %d/%d lines",
            overlay.kind,
            image_stem,
            len(dump.lines) - len(lines),
            len(dump.lines),
        )
    return overlay, lines


def find_squad_tab_lines(
    lines: list[OCRLine], config: CharacterSelectSquadTabConfig
) -> dict[int, OCRLine]:
    """Map squad number -> its tab label line; a number read twice is dropped."""
    pattern = re.compile(config.label_pattern)
    found: dict[int, list[OCRLine]] = {}
    for line in lines:
        if not line.text or not line.box:
            continue
        text = re.sub(r"\s+", "", unicodedata.normalize("NFKC", line.text))
        match = pattern.fullmatch(text)
        if match is None:
            continue
        found.setdefault(int(match.group(1)), []).append(line)
    return {squad: hits[0] for squad, hits in found.items() if len(hits) == 1}


def classify_squad_tabs(
    brightness: dict[int, float], config: CharacterSelectSquadTabConfig
) -> tuple[int | None, str, float | None, float | None]:
    """Pick the selected tab from per-tab median brightness.

    Returns ``(squad, reason, darkest_ratio, second_ratio)``.  Selected when at
    least ``min_tabs_read`` tabs were measured, the darkest is at most
    ``selected_max_ratio`` of the median of the others, and the second darkest
    is at least ``unselected_min_ratio`` of that median.
    """
    if len(brightness) < config.min_tabs_read:
        return None, "too_few_tabs", None, None
    ordered = sorted(brightness.items(), key=lambda item: item[1])
    others = sorted(value for _, value in ordered[1:])
    middle = len(others) // 2
    reference = (
        others[middle] if len(others) % 2 else (others[middle - 1] + others[middle]) / 2.0
    )
    if reference <= 0.0:
        return None, "no_dark_tab", None, None
    darkest_ratio = ordered[0][1] / reference
    second_ratio = ordered[1][1] / reference
    if darkest_ratio > config.selected_max_ratio:
        return None, "no_dark_tab", darkest_ratio, second_ratio
    if second_ratio < config.unselected_min_ratio:
        return None, "ambiguous", darkest_ratio, second_ratio
    return ordered[0][0], "selected", darkest_ratio, second_ratio


def _median_luma(image: Any, box: list[float]) -> float | None:
    height, width = image.shape[:2]
    left = max(0, int(round(box[0])))
    top = max(0, int(round(box[1])))
    right = min(width, int(round(box[2])))
    bottom = min(height, int(round(box[3])))
    if right <= left or bottom <= top:
        return None
    crop = image[top:bottom, left:right]
    if crop.ndim == 2:
        luma = crop.astype(np.float32)
    else:
        crop = crop[..., :3].astype(np.float32)
        luma = 0.114 * crop[..., 0] + 0.587 * crop[..., 1] + 0.299 * crop[..., 2]
    return float(np.median(luma))


def detect_selected_squad(
    lines: list[OCRLine],
    image: Any,
    config: CharacterSelectSquadTabConfig,
) -> SquadSelection:
    """Read which 部隊N tab is selected from the tab labels' OCR boxes.

    Only the median is used: high percentiles land on the selected tab's
    yellow text.  ``lines`` should already exclude dialog-panel text (see
    :func:`detect_selected_squad_in_dump`).
    """
    tabs: list[SquadTabMeasurement] = []
    for squad, line in sorted(find_squad_tab_lines(lines, config).items()):
        box = list(bounds_from_box(line.box))
        tabs.append(SquadTabMeasurement(
            squad=squad,
            text=line.text,
            box=[round(value, 1) for value in box],
            median_brightness=_median_luma(image, box) if image is not None else None,
        ))
    brightness = {
        tab.squad: tab.median_brightness for tab in tabs if tab.median_brightness is not None
    }
    squad, reason, darkest_ratio, second_ratio = classify_squad_tabs(brightness, config)
    return SquadSelection(
        selected_squad=squad,
        reason=reason,
        tabs=tabs,
        darkest_ratio=round(darkest_ratio, 4) if darkest_ratio is not None else None,
        second_ratio=round(second_ratio, 4) if second_ratio is not None else None,
    )


def detect_selected_squad_in_dump(
    dump: OCRDump,
    image: Any,
    config: CharacterSelectConfig,
) -> SquadSelection:
    """:func:`detect_selected_squad` on the frame's lines outside dialog panels.

    A 部隊N string inside a recognised dialog panel is dialog text, never the
    tab column (which an opaque panel hides).  Dialogs of unknown extent mask
    nothing; their dim backdrop darkens every tab alike, which the ratio rule
    tolerates.
    """
    _, lines = _visible_formation_lines(dump)
    return detect_selected_squad(lines, image, config.squad_tab)


def extract_students(
    *,
    dump: OCRDump,
    image_array: Any,
    image_stem: str,
    output_dir: Path | None,
    engine: OCREngine,
    config: CharacterSelectConfig,
    model_preset: OCRModelPreset | None = None,
) -> tuple[list[StudentResult], list[StarValueResult]]:
    # Dialog content (e.g. start-skill cards with their own "Lv.90" text) must
    # never become roster slots; students hidden under the dialog are not
    # inferred.
    overlay, lines = _visible_formation_lines(dump, image_stem)
    overlay_box = overlay.box if overlay is not None else None
    visible_lines = lines

    top_boundary, bottom_boundary = find_boundary_anchors(lines, config.boundary)
    if top_boundary is not None and bottom_boundary is not None:
        lines = filter_lines_by_boundary(lines, top_boundary, bottom_boundary)
        logger.info(
            "Character select boundary for %s: top=%r bottom=%r filtered=%d/%d",
            image_stem,
            top_boundary.text,
            bottom_boundary.text,
            len(lines),
            len(dump.lines),
        )
        has_striker = any(
            normalize_match_text(line.text) and "striker" in normalize_match_text(line.text)
            for line in lines
            if line.text
        )
        if not has_striker:
            logger.info("Character select parse skipped for %s: STRIKER not found in boundary", image_stem)
            return [], []
    else:
        logger.info("Character select parse skipped for %s: boundary anchors not found", image_stem)
        return [], []

    slots = build_slots_from_lv_lines_no_anchor(lines, config)
    logger.info("Character select slots for %s: %d", image_stem, len(slots))

    known_names = load_student_names()

    students: list[StudentResult] = []
    star_results = _extract_star_values(
        lines=lines,
        level_lines=[slot.level_line for slot in slots],
        image_array=image_array,
        image_stem=image_stem,
        output_dir=output_dir,
        engine=engine,
        config=config,
        model_preset=model_preset,
    )
    star_by_level = {id(result.lv_box): result for result in star_results}
    hidden_region = overlay_box
    if overlay is not None and overlay_box is None:
        # A dialog of unknown extent may hide any badge: only positive
        # (badge seen) evidence is trusted on this frame.
        hidden_region = (-math.inf, -math.inf, math.inf, math.inf)
    eligibility = find_slot_eligibility(visible_lines, slots, config, hidden_region=hidden_region)
    resolved_by_slot: dict[int, tuple[str, str]] = {}
    for slot in slots:
        name_match = find_name_candidate_in_region(lines, slot.name_region, config.lv_pattern)
        raw_name = name_match.text if name_match is not None else ""
        resolved_by_slot[slot.slot_index] = (
            raw_name, resolve_name(raw_name, known_names) if raw_name else "")
    modes = find_slot_modes(
        visible_lines,
        slots,
        {index: resolved for index, (_, resolved) in resolved_by_slot.items()},
        config,
    )
    for slot in slots:
        raw_name, resolved = resolved_by_slot[slot.slot_index]

        star_result = star_by_level.get(id(slot.level_line.box))
        star_value = star_result.chosen_value if star_result is not None else ""
        star_color = star_result.star_color if star_result is not None else ""
        students.append(
            StudentResult(
                slot_index=slot.slot_index,
                name=resolved,
                level=extract_level_value(slot.level_line.text),
                star_yellow=star_value if star_color == "yellow" else None,
                star_blue=star_value if star_color == "blue" else None,
                raw_name=raw_name,
                eligible=eligibility.get(slot.slot_index),
                mode=modes.get(slot.slot_index),
                student_id=mode_student_id(resolved, modes.get(slot.slot_index), config),
            )
        )
    return students, star_results


def mask_lines_in_region(
    lines: list[OCRLine],
    region: tuple[float, float, float, float],
) -> list[OCRLine]:
    """Drop lines whose centre lies inside ``region`` (left, top, right, bottom)."""
    return [line for line in lines if not (line.box and box_center_in_region(line.box, region))]


def _slot_badge_area(slot: Slot, config: CharacterSelectConfig) -> tuple[float, float, float, float]:
    lv_left, lv_top, _, lv_bottom = bounds_from_box(slot.level_line.box)
    lv_height = max(1.0, lv_bottom - lv_top)
    return (
        lv_left,
        lv_top - lv_height * config.ineligible_badge_above_multiplier,
        slot.name_region[2],
        lv_bottom,
    )


def find_slot_eligibility(
    lines: list[OCRLine],
    slots: list[Slot],
    config: CharacterSelectConfig,
    *,
    hidden_region: tuple[float, float, float, float] | None = None,
) -> dict[int, bool | None]:
    """Per-slot eligibility from "参加不可" badges, before any name cleanup.

    Each badge goes to the one slot whose badge area (from its Lv line up to
    ``ineligible_badge_above_multiplier`` Lv heights above, and horizontally
    from the Lv line to the end of its name region) is nearest, allowing up to
    ``ineligible_badge_max_dx_multiplier`` Lv heights of horizontal slack (the
    special-row badge sits left of its Lv line).  Everything is relative to
    the slot's own Lv line, so overlays that rescale the game do not matter.
    """
    needles = [n for n in map(normalize_match_text, config.ineligible_badge_texts) if n]
    badges = [
        bounds_from_box(line.box)
        for line in lines
        if line.box and line.text and any(n in normalize_match_text(line.text) for n in needles)
    ]
    ineligible: set[int] = set()
    for badge_left, badge_top, badge_right, badge_bottom in badges:
        center_x = (badge_left + badge_right) / 2.0
        center_y = (badge_top + badge_bottom) / 2.0
        best: tuple[tuple[float, float], int] | None = None
        for slot in slots:
            area_left, area_top, area_right, area_bottom = _slot_badge_area(slot, config)
            if not area_top <= center_y <= area_bottom:
                continue
            _, lv_top, _, lv_bottom = bounds_from_box(slot.level_line.box)
            lv_height = max(1.0, lv_bottom - lv_top)
            dx = max(0.0, area_left - center_x, center_x - area_right)
            if dx > lv_height * config.ineligible_badge_max_dx_multiplier:
                continue
            key = (dx, abs(center_y - (lv_top + lv_bottom) / 2.0))
            if best is None or key < best[0]:
                best = (key, slot.slot_index)
        if best is not None:
            ineligible.add(best[1])

    result: dict[int, bool | None] = {}
    for slot in slots:
        if slot.slot_index in ineligible:
            result[slot.slot_index] = False
        elif hidden_region is not None and _regions_overlap(
            _slot_badge_area(slot, config), hidden_region
        ):
            result[slot.slot_index] = None
        else:
            result[slot.slot_index] = True
    return result


def _mode_student_ids(name: str, config: CharacterSelectConfig) -> tuple[int, int] | None:
    normalized = normalize_match_text(name or "")
    if not normalized:
        return None
    for student, ids in config.mode_badge_students:
        if normalize_match_text(student) == normalized:
            return ids
    return None


def is_mode_badge_student(name: str, config: CharacterSelectConfig) -> bool:
    return _mode_student_ids(name, config) is not None


def mode_student_id(name: str, mode: int | None, config: CharacterSelectConfig) -> int | None:
    """Student id of a two-mode student in mode 1 or 2; None otherwise."""
    ids = _mode_student_ids(name, config)
    if ids is None or mode not in (1, 2):
        return None
    return ids[mode - 1]


def _nearest_badge_slot(
    center_x: float,
    center_y: float,
    slots: list[Slot],
    config: CharacterSelectConfig,
) -> int | None:
    """The slot whose Lv-relative badge area is nearest to a badge centre."""
    best: tuple[tuple[float, float], int] | None = None
    for slot in slots:
        area_left, area_top, area_right, area_bottom = _slot_badge_area(slot, config)
        if not area_top <= center_y <= area_bottom:
            continue
        _, lv_top, _, lv_bottom = bounds_from_box(slot.level_line.box)
        lv_height = max(1.0, lv_bottom - lv_top)
        dx = max(0.0, area_left - center_x, center_x - area_right)
        if dx > lv_height * config.ineligible_badge_max_dx_multiplier:
            continue
        key = (dx, abs(center_y - (lv_top + lv_bottom) / 2.0))
        if best is None or key < best[0]:
            best = (key, slot.slot_index)
    return best[1] if best is not None else None


def find_slot_modes(
    lines: list[OCRLine],
    slots: list[Slot],
    names: dict[int, str],
    config: CharacterSelectConfig,
) -> dict[int, int | None]:
    """Battle mode of each two-mode student from its 「1番」/「2番」 tag.

    Starts from the students, not the tags: only slots whose resolved name is
    in ``mode_badge_students`` get an entry, and a tag only counts for the
    slot whose badge area (see :func:`_slot_badge_area`) is nearest to it.
    No tag, or tags disagreeing, leaves the mode ``None`` -- "not read", never
    "no tag".  Slots of other students are absent from the result.
    """
    targets = [slot for slot in slots if is_mode_badge_student(names.get(slot.slot_index, ""), config)]
    if not targets:
        return {}
    pattern = re.compile(config.mode_badge_pattern)
    found: dict[int, set[int]] = {}
    for line in lines:
        if not line.box or not line.text:
            continue
        match = pattern.search(re.sub(r"\s+", "", unicodedata.normalize("NFKC", line.text)))
        if match is None:
            continue
        left, top, right, bottom = bounds_from_box(line.box)
        owner = _nearest_badge_slot((left + right) / 2.0, (top + bottom) / 2.0, slots, config)
        if owner is not None:
            found.setdefault(owner, set()).add(int(match.group(1)))
    result: dict[int, int | None] = {}
    for slot in targets:
        values = found.get(slot.slot_index, set())
        result[slot.slot_index] = next(iter(values)) if len(values) == 1 else None
    return result


def _regions_overlap(
    first: tuple[float, float, float, float],
    second: tuple[float, float, float, float],
) -> bool:
    return (
        min(first[2], second[2]) > max(first[0], second[0])
        and min(first[3], second[3]) > max(first[1], second[1])
    )


def find_boundary_anchors(
    lines: list[OCRLine],
    config: CharacterSelectBoundaryConfig,
) -> tuple[OCRLine | None, OCRLine | None]:
    """Find the top (部隊4) and bottom (出撃) boundary anchors.

    Returns (top_anchor, bottom_anchor) where each may be None if not found.
    Uses normalized containment check rather than fuzzy matching for speed;
    every configured spelling of an anchor is accepted.
    """
    norm_tops = [n for n in map(normalize_match_text, config.top_keywords) if n]
    norm_bottoms = [n for n in map(normalize_match_text, config.bottom_keywords) if n]

    top_anchor: OCRLine | None = None
    bottom_anchor: OCRLine | None = None

    for line in lines:
        if not line.text or not line.box:
            continue
        norm = normalize_match_text(line.text)
        if not norm:
            continue
        if any(keyword in norm for keyword in norm_tops):
            top_anchor = line
        if any(keyword in norm for keyword in norm_bottoms):
            bottom_anchor = line

    return top_anchor, bottom_anchor


def filter_lines_by_boundary(
    lines: list[OCRLine],
    top_anchor: OCRLine,
    bottom_anchor: OCRLine,
) -> list[OCRLine]:
    """Keep only lines whose vertical center is between the bottom edge of
    top_anchor and the top edge of bottom_anchor."""
    _, _, _, top_boundary = bounds_from_box(top_anchor.box)
    _, bottom_top, _, bottom_edge = bounds_from_box(bottom_anchor.box)
    bottom_height = max(1.0, bottom_edge - bottom_top)
    bottom_boundary = bottom_edge + (
        bottom_height * _DEPLOY_BOTTOM_MARGIN_HEIGHT_MULTIPLIER
    )

    filtered: list[OCRLine] = []
    for line in lines:
        if not line.box:
            continue
        _, line_top, _, line_bottom = bounds_from_box(line.box)
        center_y = (line_top + line_bottom) / 2.0
        if top_boundary <= center_y <= bottom_boundary:
            filtered.append(line)
    return filtered


def normalize_match_text(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text).lower()
    return re.sub(r"[\W_]+", "", normalized, flags=re.UNICODE)


def build_slots_from_lv_lines_no_anchor(
    lines: list[OCRLine],
    config: CharacterSelectConfig,
) -> list[Slot]:
    """Build slots from Lv lines without a STRIKER anchor.

    Rows are sorted top-to-bottom: the first row is striker, the rest are special.
    """
    pattern = re.compile(config.lv_pattern, re.IGNORECASE)
    lv_lines = [line for line in lines if line.box and pattern.search(line.text)]
    if not lv_lines:
        return []

    lv_heights = []
    for line in lv_lines:
        _, top, _, bottom = bounds_from_box(line.box)
        lv_heights.append(max(1.0, bottom - top))
    avg_lv_height = sum(lv_heights) / len(lv_heights)

    gap_threshold = avg_lv_height * config.row_gap_multiplier
    lv_with_y = []
    for line in lv_lines:
        _, top, _, bottom = bounds_from_box(line.box)
        center_y = (top + bottom) / 2.0
        lv_with_y.append((center_y, line))
    lv_with_y.sort(key=lambda item: item[0])

    rows: list[list[OCRLine]] = []
    current_row: list[OCRLine] = [lv_with_y[0][1]]
    current_y = lv_with_y[0][0]
    for center_y, line in lv_with_y[1:]:
        if abs(center_y - current_y) > gap_threshold:
            rows.append(current_row)
            current_row = [line]
            current_y = center_y
        else:
            current_row.append(line)
            current_y = (current_y * (len(current_row) - 1) + center_y) / len(current_row)
    rows.append(current_row)

    def row_center_y(row: list[OCRLine]) -> float:
        ys = []
        for line in row:
            _, top, _, bottom = bounds_from_box(line.box)
            ys.append((top + bottom) / 2.0)
        return sum(ys) / len(ys)

    rows.sort(key=row_center_y)

    def line_center_x(line: OCRLine) -> float:
        left, _, right, _ = bounds_from_box(line.box)
        return (left + right) / 2.0

    for row in rows:
        row.sort(key=line_center_x)

    slots: list[Slot] = []
    slot_index = 1
    for row_idx, row in enumerate(rows):
        role = "striker" if row_idx == 0 else "special"
        for i, lv_line in enumerate(row):
            lv_left, lv_top, lv_right, lv_bottom = bounds_from_box(lv_line.box)
            lv_height = max(1.0, lv_bottom - lv_top)

            name_left = lv_right
            if i + 1 < len(row):
                next_left, _, _, _ = bounds_from_box(row[i + 1].box)
                name_right = next_left
            else:
                if len(row) >= 2:
                    name_gaps = []
                    for j in range(len(row) - 1):
                        _, _, j_right, _ = bounds_from_box(row[j].box)
                        j_next_left, _, _, _ = bounds_from_box(row[j + 1].box)
                        name_gaps.append(j_next_left - j_right)
                    avg_name_gap = sum(name_gaps) / len(name_gaps)
                else:
                    avg_name_gap = lv_height * 8.0
                name_right = lv_right + avg_name_gap

            name_top = lv_top - (lv_height * config.name_above_multiplier)
            name_bottom = lv_bottom

            slots.append(
                Slot(
                    slot_index=slot_index,
                    role=role,
                    level_line=lv_line,
                    name_region=(name_left, name_top, name_right, name_bottom),
                )
            )
            slot_index += 1

    return slots


def find_name_candidate_in_region(
    lines: list[OCRLine],
    region: tuple[float, float, float, float],
    lv_pattern: str,
) -> NameMatch | None:
    region_left, region_top, region_right, region_bottom = region
    candidates = [
        line
        for line in lines
        if line.box
        and box_center_in_region(line.box, region)
        and _is_text_candidate(line, lv_pattern, min_length=1)
    ]
    if not candidates:
        return None

    # Group lines into rows by y overlap, then sort within each row by x
    rows: list[list[OCRLine]] = []
    for line in candidates:
        line_top = min(p[1] for p in line.box)
        line_bottom = max(p[1] for p in line.box)
        line_center_y = (line_top + line_bottom) / 2.0
        placed = False
        for row in rows:
            row_top = min(min(p[1] for p in r.box) for r in row)
            row_bottom = max(max(p[1] for p in r.box) for r in row)
            if row_top <= line_center_y <= row_bottom:
                row.append(line)
                placed = True
                break
        if not placed:
            rows.append([line])

    # Sort rows by y, lines within each row by x
    rows.sort(key=lambda row: min(min(p[1] for p in line.box) for line in row))
    for row in rows:
        row.sort(key=lambda line: min(p[0] for p in line.box))

    ordered = [line for row in rows for line in row]
    primary = ordered[0]
    name_text = "".join(line.text.strip() for line in ordered)
    name_text = name_text.replace("(", "（").replace(")", "）")
    secondary = ordered[1] if len(ordered) > 1 else None
    return NameMatch(text=name_text, primary_line=primary, secondary_line=secondary)


def _is_text_candidate(line: OCRLine, lv_pattern: str, min_length: int = 2) -> bool:
    if not line.text or not line.box:
        return False
    stripped = line.text.strip()
    if len(stripped) < min_length:
        return False
    if re.search(lv_pattern, stripped, re.IGNORECASE):
        return False
    if normalize_to_digits(stripped) == stripped and stripped:
        return False
    return True


def box_overlap_area(box: list[list[float]], region: tuple[float, float, float, float]) -> float:
    box_left, box_top, box_right, box_bottom = bounds_from_box(box)
    region_left, region_top, region_right, region_bottom = region
    overlap_width = max(0.0, min(box_right, region_right) - max(box_left, region_left))
    overlap_height = max(0.0, min(box_bottom, region_bottom) - max(box_top, region_top))
    return overlap_width * overlap_height


def annotate_vis_image(vis_path: Path, star_results: list[StarValueResult]) -> None:
    vis_image = cv2.imread(str(vis_path))
    if vis_image is None:
        return
    for star_result in star_results:
        draw_star_result(vis_image, star_result)
    cv2.imwrite(str(vis_path), vis_image)


def find_digit_candidate_above_lv(
    lines: list[OCRLine],
    lv_line: OCRLine,
    *,
    above_height_multiplier: float,
    width_multiplier: float,
    bottom_padding_multiplier: float,
    left_trim_multiplier: float,
    right_trim_multiplier: float,
) -> OCRLine | None:
    region = box_to_region(
        lv_line.box,
        above_height_multiplier=above_height_multiplier,
        width_multiplier=width_multiplier,
        bottom_padding_multiplier=bottom_padding_multiplier,
        left_trim_multiplier=left_trim_multiplier,
        right_trim_multiplier=right_trim_multiplier,
    )
    if region is None:
        return None

    candidates: list[OCRLine] = []
    for line in lines:
        if line is lv_line or not line.box:
            continue
        digits = normalize_to_digits(line.text)
        if not digits or not is_probable_digit_candidate(line.text, digits):
            continue
        if box_intersects_region(line.box, region):
            candidates.append(OCRLine(text=digits, score=line.score, box=line.box))

    if not candidates:
        return None

    candidates.sort(
        key=lambda item: (
            item.score if item.score is not None else -1.0,
            len(item.text),
        ),
        reverse=True,
    )
    return candidates[0]


def box_to_region(
    box: list[list[float]],
    *,
    above_height_multiplier: float,
    width_multiplier: float,
    bottom_padding_multiplier: float,
    left_trim_multiplier: float,
    right_trim_multiplier: float,
) -> tuple[float, float, float, float] | None:
    if not box:
        return None

    xs = [point[0] for point in box]
    ys = [point[1] for point in box]
    left = min(xs)
    right = max(xs)
    top = min(ys)
    bottom = max(ys)
    box_width = max(1.0, right - left)
    box_height = max(1.0, bottom - top)

    region_left = left + (box_width * left_trim_multiplier)
    region_right = left + (box_width * width_multiplier) - (box_width * right_trim_multiplier)
    region_top = top - (box_height * above_height_multiplier)
    region_bottom = top + (box_height * bottom_padding_multiplier)
    return (region_left, region_top, region_right, region_bottom)


def box_center_in_region(box: list[list[float]], region: tuple[float, float, float, float]) -> bool:
    """Check that the box's center point falls within the region."""
    if not box:
        return False
    left, top, right, bottom = region
    xs = [point[0] for point in box]
    ys = [point[1] for point in box]
    center_x = (min(xs) + max(xs)) / 2.0
    center_y = (min(ys) + max(ys)) / 2.0
    return left <= center_x <= right and top <= center_y <= bottom


def box_intersects_region(box: list[list[float]], region: tuple[float, float, float, float]) -> bool:
    if not box:
        return False
    left, top, right, bottom = region
    xs = [point[0] for point in box]
    ys = [point[1] for point in box]
    box_left = min(xs)
    box_right = max(xs)
    box_top = min(ys)
    box_bottom = max(ys)
    return not (
        box_right < left
        or box_left > right
        or box_bottom < top
        or box_top > bottom
    )


def draw_star_result(image: Any, star_result: StarValueResult) -> None:
    draw_polygon(image, star_result.lv_box, (255, 128, 0))
    if star_result.region:
        left, top, right, bottom = star_result.region
        cv2.rectangle(
            image,
            (int(round(left)), int(round(top))),
            (int(round(right)), int(round(bottom))),
            (0, 255, 255),
            2,
        )

    label = (
        f"{star_result.lv_text} N:{star_result.normal_value or '-'} "
        f"C:{star_result.crop_value or '-'} -> {star_result.chosen_value or '?'} "
        f"{star_result.star_color or '?'} "
        f"[{star_result.chosen_source}]"
    )
    anchor_x = int(round(min(point[0] for point in star_result.lv_box))) if star_result.lv_box else 0
    anchor_y = int(round(min(point[1] for point in star_result.lv_box))) - 10 if star_result.lv_box else 20
    anchor_y = max(anchor_y, 20)
    cv2.putText(
        image,
        label,
        (anchor_x, anchor_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 0, 255),
        2,
        cv2.LINE_AA,
    )


def draw_polygon(image: Any, box: list[list[float]], color: tuple[int, int, int]) -> None:
    if not box:
        return
    points = np.array([[int(round(x)), int(round(y))] for x, y in box], dtype=np.int32)
    cv2.polylines(image, [points], isClosed=True, color=color, thickness=2)


def crop_above_box(
    image: Any,
    box: list[list[float]],
    *,
    above_height_multiplier: float,
    width_multiplier: float,
    bottom_padding_multiplier: float,
    left_trim_multiplier: float,
    right_trim_multiplier: float,
) -> Any:
    if not box:
        raise ValueError("Cannot crop above an empty OCR box.")

    xs = [point[0] for point in box]
    ys = [point[1] for point in box]
    left = min(xs)
    right = max(xs)
    top = min(ys)
    bottom = max(ys)

    box_width = max(1.0, right - left)
    box_height = max(1.0, bottom - top)

    crop_left = max(0, int(round(left + (box_width * left_trim_multiplier))))
    crop_right = min(
        image.shape[1],
        int(round(left + (box_width * width_multiplier) - (box_width * right_trim_multiplier))),
    )
    crop_top = max(0, int(round(top - (box_height * above_height_multiplier))))
    crop_bottom = min(image.shape[0], int(round(top + (box_height * bottom_padding_multiplier))))

    if crop_right <= crop_left or crop_bottom <= crop_top:
        raise ValueError("Computed an empty crop for Lv.* region.")
    return image[crop_top:crop_bottom, crop_left:crop_right]


def normalize_to_digits(text: str) -> str:
    confusion_map = str.maketrans(
        {
            "O": "0",
            "o": "0",
            "Q": "0",
            "I": "1",
            "l": "1",
            "|": "1",
            "S": "5",
            "s": "5",
            "B": "8",
            "b": "6",
            "Z": "2",
        }
    )
    normalized = unicodedata.normalize("NFKC", text).translate(confusion_map)
    return "".join(character for character in normalized if "0" <= character <= "9")


def is_probable_digit_candidate(text: str, digits: str) -> bool:
    stripped = text.strip()
    if not digits or len(digits) > 2:
        return False
    allowed_non_digits = {".", " ", ":"}
    meaningful_characters = [
        character for character in stripped if not character.isspace()
    ]
    if not meaningful_characters:
        return False
    digit_like_count = sum(
        1
        for character in meaningful_characters
        if character.isdigit() or character.upper() in {"O", "Q", "I", "L", "S", "B", "Z", "|"}
    )
    other_count = sum(
        1
        for character in meaningful_characters
        if not (character.isdigit() or character.upper() in {"O", "Q", "I", "L", "S", "B", "Z", "|"} or character in allowed_non_digits)
    )
    return digit_like_count >= 1 and other_count == 0


def ensure_three_channel(image: Any) -> Any:
    if len(image.shape) == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 3:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)


def detect_star_color(crop: Any) -> str:
    crop_bgr = ensure_three_channel(crop)
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)

    yellow_mask = cv2.inRange(hsv, np.array([18, 80, 30]), np.array([45, 255, 255]))
    blue_mask = cv2.inRange(hsv, np.array([85, 70, 30]), np.array([135, 255, 255]))

    yellow_score = int(cv2.countNonZero(yellow_mask))
    blue_score = int(cv2.countNonZero(blue_mask))
    minimum_score = max(12, int(crop.shape[0] * crop.shape[1] * 0.01))

    if yellow_score < minimum_score and blue_score < minimum_score:
        return ""
    if yellow_score >= blue_score:
        return "yellow"
    return "blue"



def _validate_star_value(value: str, star_color: str) -> str:
    if not value or not value.isdigit():
        return ""
    n = int(value)
    if star_color == "yellow" and 1 <= n <= 5:
        return value
    if star_color == "blue" and 1 <= n <= 4:
        return value
    return ""


def extract_level_value(text: str) -> str:
    match = re.search(r"(\d+)", text)
    return match.group(1) if match else ""


def bounds_from_box(box: list[list[float]]) -> tuple[float, float, float, float]:
    xs = [point[0] for point in box]
    ys = [point[1] for point in box]
    return min(xs), min(ys), max(xs), max(ys)


def render_text_dump(dump: OCRDump) -> str:
    output_lines: list[str] = [f"image: {dump.image}", f"line_count: {dump.line_count}", ""]
    for index, line in enumerate(dump.lines, start=1):
        output_lines.append(f"[{index}] score={line.score}")
        output_lines.append(line.text)
        output_lines.append(json.dumps(line.box, ensure_ascii=False))
        output_lines.append("")
    return "\n".join(output_lines).strip() + "\n"
