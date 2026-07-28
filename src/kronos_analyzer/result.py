from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from .schemas import OCRDump, OCRLine


ResultOutcome = Literal["victory", "defeat", "unknown"]
_INLINE_RANKING_POINT_PATTERN = re.compile(
    r"ranking[\W_]*point\s*[:：]?\s*([0-9][0-9,\.\s]*)",
    re.IGNORECASE,
)
_BATTLE_TIME_PATTERN = re.compile(
    r"(?<!\d)(\d{1,2}):(\d{2})\.(\d{3})(?!\d)"
)


@dataclass
class ResultSceneResult:
    outcome: ResultOutcome
    ranking_point: int | None
    battle_time_ms: int | None


def extract_result_fields(dump: OCRDump) -> ResultSceneResult:
    ranking_label = find_line_containing(dump.lines, "rankingpoint")
    ranking_point = find_ranking_point(dump.lines, ranking_label)
    timer_label = find_line_containing(dump.lines, "戦闘時間")
    timer_line = find_battle_time_line(dump.lines, timer_label)
    return ResultSceneResult(
        outcome=extract_result_outcome(dump.lines, ranking_point),
        ranking_point=ranking_point,
        battle_time_ms=parse_battle_time_ms(
            timer_line.text if timer_line is not None else ""
        ),
    )


def find_line_containing(lines: list[OCRLine], needle: str) -> OCRLine | None:
    normalized_needle = normalize_label(needle)
    for line in lines:
        if normalized_needle in normalize_label(line.text):
            return line
    return None


def extract_result_outcome(
    lines: list[OCRLine],
    ranking_point: int | None,
) -> ResultOutcome:
    has_victory_evidence = ranking_point is not None or any(
        line_contains_label(line, "battlecomplete") for line in lines
    )
    has_defeat_evidence = any(
        line_contains_label(line, "defeat") for line in lines
    )
    if has_victory_evidence and has_defeat_evidence:
        return "unknown"
    if has_defeat_evidence:
        return "defeat"
    if has_victory_evidence:
        return "victory"
    return "unknown"


def line_contains_label(line: OCRLine, label: str) -> bool:
    return normalize_label(label) in normalize_label(line.text)


def normalize_label(text: str) -> str:
    return "".join(character for character in text.casefold() if character.isalnum())


def find_ranking_point(lines: list[OCRLine], label: OCRLine | None) -> int | None:
    if label is None:
        return None
    inline_value = parse_inline_ranking_point(label.text)
    if inline_value is not None:
        return inline_value
    if not label.box:
        return None
    _, anchor_top, anchor_right, anchor_bottom = bounds_from_box(label.box)
    anchor_center_y = (anchor_top + anchor_bottom) / 2.0
    candidates: list[tuple[float, int]] = []
    for line in lines:
        if line is label or not line.box:
            continue
        value = parse_ranking_value(line.text)
        if value is None:
            continue
        left, top, _, bottom = bounds_from_box(line.box)
        center_y = (top + bottom) / 2.0
        x_gap = left - anchor_right
        if x_gap < -30 or abs(center_y - anchor_center_y) > 80:
            continue
        candidates.append((abs(center_y - anchor_center_y) + x_gap, value))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    return candidates[0][1]


def parse_inline_ranking_point(text: str) -> int | None:
    match = _INLINE_RANKING_POINT_PATTERN.search(text)
    return normalize_number(match.group(1)) if match is not None else None


def parse_ranking_value(text: str) -> int | None:
    if ":" in text or parse_battle_time_ms(text) is not None:
        return None
    return normalize_number(text)


def find_battle_time_line(
    lines: list[OCRLine],
    label: OCRLine | None,
) -> OCRLine | None:
    if label is not None and parse_battle_time_ms(label.text) is not None:
        return label
    if label is not None and label.box:
        _, anchor_top, anchor_right, anchor_bottom = bounds_from_box(label.box)
        anchor_center_y = (anchor_top + anchor_bottom) / 2.0
        candidates: list[tuple[float, OCRLine]] = []
        for line in lines:
            if line is label or not line.box or parse_battle_time_ms(line.text) is None:
                continue
            left, top, _, bottom = bounds_from_box(line.box)
            center_y = (top + bottom) / 2.0
            x_gap = left - anchor_right
            if x_gap < -30 or abs(center_y - anchor_center_y) > 80:
                continue
            candidates.append((abs(center_y - anchor_center_y) + x_gap, line))
        if candidates:
            candidates.sort(key=lambda item: item[0])
            return candidates[0][1]
    return next(
        (line for line in lines if parse_battle_time_ms(line.text) is not None),
        None,
    )


def normalize_number(text: str) -> int | None:
    digits = re.sub(r"\D", "", text)
    return int(digits) if digits else None


def parse_battle_time_ms(text: str) -> int | None:
    match = _BATTLE_TIME_PATTERN.search(text)
    if match is None:
        return None
    minutes, seconds, milliseconds = (int(part) for part in match.groups())
    if seconds >= 60:
        return None
    return (minutes * 60_000) + (seconds * 1000) + milliseconds


def bounds_from_box(box: list[list[float]]) -> tuple[float, float, float, float]:
    xs = [point[0] for point in box]
    ys = [point[1] for point in box]
    return min(xs), min(ys), max(xs), max(ys)
