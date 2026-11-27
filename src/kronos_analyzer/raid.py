from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from .schemas import OCRDump, OCRLine

_MIN_COST_VALUE = -11
_MAX_COST_VALUE = 11
_MINUS_TRANSLATION = str.maketrans({
    "−": "-",
    "－": "-",
    "ー": "-",
    "―": "-",
    "—": "-",
    "–": "-",
    "ｰ": "-",
})


@dataclass
class RaidSkillResult:
    detection_index: int
    box_xyxy: tuple[float, float, float, float]
    yolo_confidence: float
    class_id: int
    class_name: str
    empty_probability: float
    empty_flag: bool
    skill_card_id: str | None
    character_id: str | None
    similarity: float | None
    similarity_margin: float | None
    selected: bool = False
    x_slot: int | None = None
    rejection_reason: str | None = "pending_x_slot"
    raised_flag: bool = False
    raised_offset_ratio: float | None = None
    native_state: str = field(kw_only=True)
    state_probabilities: tuple[float, ...] = field(kw_only=True)
    copy_probability: float = field(kw_only=True)
    copy_flag: bool = field(kw_only=True)
    # Mean luma of the card's centre. While a card is held to target, the
    # screen dims except that card; None in analyses made before it was stored.
    card_luma: float | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        from kronos_shared.skill_state import EMPTY_SKILL_STATE_INDEX, NATIVE_SKILL_STATES
        import math
        if self.native_state not in NATIVE_SKILL_STATES:
            raise ValueError("Invalid native skill state")
        probabilities = self.state_probabilities
        if len(probabilities) != len(NATIVE_SKILL_STATES) or any(not math.isfinite(p) or not 0 <= p <= 1 for p in probabilities) or not math.isclose(sum(probabilities), 1.0, abs_tol=1e-5):
            raise ValueError("Skill state probabilities must contain five finite probabilities summing to one")
        state = NATIVE_SKILL_STATES[max(range(len(probabilities)), key=probabilities.__getitem__)]
        if state != self.native_state or self.empty_flag != (state == "empty") or not math.isclose(self.empty_probability, probabilities[EMPTY_SKILL_STATE_INDEX], abs_tol=1e-6):
            raise ValueError("Skill state, empty flag and probabilities disagree")
        if type(self.copy_flag) is not bool or not math.isfinite(self.copy_probability) or not 0 <= self.copy_probability <= 1 or (self.empty_flag and self.copy_flag):
            raise ValueError("Invalid native skill copy output")

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), **self.native_flags}

    @property
    def native_flags(self) -> dict[str, bool]:
        from kronos_shared.skill_state import derived_skill_flags
        return derived_skill_flags(self.native_state)

    @property
    def full_color_normal(self) -> bool:
        return self.native_state == "normal"

    @property
    def full_color_flash(self) -> bool:
        return self.native_state == "flash"

    @property
    def full_color_clock(self) -> bool:
        return self.native_state == "dim_gauge"

    @property
    def bw_clock(self) -> bool:
        return self.native_state == "disabled_gauge"

    @property
    def empty(self) -> bool:
        return self.native_state == "empty"


@dataclass
class RaidResult:
    boss_remaining_hp: int | None
    boss_total_hp: int | None
    timer: str
    cost: int | None = None
    frame_brightness: float | None = None
    brightness_state: Literal["normal", "dark"] = "normal"
    brightness_darkened_triggered: bool = False
    brightness_recovery_triggered: bool = False
    skills: list[RaidSkillResult] = field(default_factory=list)
    cost_gauge_raw: float | None = None


def extract_raid_fields(dump: OCRDump) -> RaidResult:
    hp_line = find_boss_hp_line(dump.lines)
    timer_line = find_timer_line(dump.lines)
    cost_label_line = find_cost_label_line(dump.lines)
    cost_value_line = find_cost_value_line(dump.lines, cost_label_line)
    remaining_hp, total_hp = parse_hp_pair(hp_line.text if hp_line is not None else "")
    return RaidResult(
        boss_remaining_hp=remaining_hp,
        boss_total_hp=total_hp,
        timer=extract_timer_value(timer_line.text if timer_line is not None else ""),
        cost=parse_cost_value(cost_value_line.text if cost_value_line is not None else ""),
    )


def find_boss_hp_line(lines: list[OCRLine]) -> OCRLine | None:
    candidates: list[tuple[float, OCRLine]] = []
    for line in lines:
        if "/" not in line.text:
            continue
        if len(re.findall(r"\d", line.text)) < 8:
            continue
        left, top, right, _ = bounds_from_box(line.box)
        center_x = (left + right) / 2.0
        score = abs(center_x - 1280.0) + (top * 0.5)
        candidates.append((score, line))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    return candidates[0][1]


def find_timer_line(lines: list[OCRLine]) -> OCRLine | None:
    candidates: list[tuple[float, OCRLine]] = []
    for line in lines:
        timer = extract_timer_value(line.text)
        if not timer:
            continue
        if not line.box:
            continue
        _, top, _, _ = bounds_from_box(line.box)
        score = top
        candidates.append((score, line))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    return candidates[0][1]


def find_cost_label_line(lines: list[OCRLine]) -> OCRLine | None:
    candidates = find_cost_label_lines(lines)
    if not candidates:
        return None
    candidates.sort(
        key=lambda line: -sum(bounds_from_box(line.box)[1::2]) / 2.0
    )
    return candidates[0]


def find_cost_label_lines(lines: list[OCRLine]) -> list[OCRLine]:
    """Return every boxed OCR line whose Latin letters normalize to COST."""
    candidates: list[OCRLine] = []
    for line in lines:
        normalized = re.sub(r"[^A-Z]", "", line.text.upper())
        if normalized != "COST":
            continue
        if not line.box:
            continue
        candidates.append(line)
    return candidates


def find_auto_line(
    lines: list[OCRLine],
    cost_label_line: OCRLine | None = None,
) -> OCRLine | None:
    cost_bounds = (
        bounds_from_box(cost_label_line.box)
        if cost_label_line is not None and cost_label_line.box
        else None
    )
    candidates: list[tuple[float, OCRLine]] = []
    for line in lines:
        if not line.box:
            continue
        normalized = re.sub(r"[^A-Z]", "", line.text.upper())
        if not normalized.endswith("AUTO") or len(normalized) > 6:
            continue
        left, top, right, bottom = bounds_from_box(line.box)
        center_y = (top + bottom) / 2.0
        if cost_bounds is None:
            score = -center_y
        else:
            cost_left, cost_top, cost_right, cost_bottom = cost_bounds
            cost_center_y = (cost_top + cost_bottom) / 2.0
            if right <= cost_left:
                continue
            horizontal_penalty = max(0.0, cost_right - left) * 4.0
            score = abs(center_y - cost_center_y) + horizontal_penalty
        candidates.append((score, line))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    return candidates[0][1]


def find_cost_value_line(lines: list[OCRLine], cost_label_line: OCRLine | None) -> OCRLine | None:
    if cost_label_line is None or not cost_label_line.box:
        return None

    anchor_left, anchor_top, anchor_right, anchor_bottom = bounds_from_box(cost_label_line.box)
    anchor_center_x = (anchor_left + anchor_right) / 2.0
    anchor_center_y = (anchor_top + anchor_bottom) / 2.0
    anchor_width = max(anchor_right - anchor_left, 1.0)

    candidates: list[tuple[float, OCRLine]] = []
    for line in lines:
        if line is cost_label_line or not line.box:
            continue
        if parse_cost_value(line.text) is None:
            continue

        left, top, right, bottom = bounds_from_box(line.box)
        center_x = (left + right) / 2.0
        center_y = (top + bottom) / 2.0
        width = max(right - left, 1.0)
        overlap = max(0.0, min(anchor_right, right) - max(anchor_left, left))
        overlap_ratio = overlap / min(anchor_width, width)
        center_x_delta = abs(center_x - anchor_center_x)
        vertical_gap = top - anchor_bottom

        if center_y <= anchor_center_y:
            continue
        if vertical_gap > 140:
            continue
        if overlap_ratio < 0.35 and center_x_delta > max(anchor_width * 0.75, 40.0):
            continue

        score = max(vertical_gap, 0.0) * 2.0 + center_x_delta - (overlap_ratio * 25.0)
        candidates.append((score, line))

    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    return candidates[0][1]


def parse_hp_pair(text: str) -> tuple[int | None, int | None]:
    if not text or "/" not in text:
        return None, None
    left_text, right_text = text.split("/", maxsplit=1)
    return normalize_number(left_text), normalize_number(right_text)


def normalize_number(text: str) -> int | None:
    digits = re.sub(r"\D", "", text)
    return int(digits) if digits else None


def extract_timer_value(text: str) -> str:
    match = re.search(r"\d{2}:\d{2}\.\d{3}", text)
    return match.group(0) if match else ""


def parse_cost_value(text: str) -> int | None:
    normalized = text.translate(_MINUS_TRANSLATION).replace(" ", "").strip()
    if not re.fullmatch(r"-?\d{1,2}", normalized):
        return None
    value = int(normalized)
    if value < _MIN_COST_VALUE or value > _MAX_COST_VALUE:
        return None
    return value


def bounds_from_box(box: list[list[float]]) -> tuple[float, float, float, float]:
    xs = [point[0] for point in box]
    ys = [point[1] for point in box]
    return min(xs), min(ys), max(xs), max(ys)
