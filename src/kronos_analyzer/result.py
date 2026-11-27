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
    """Read the ranking point beside its label, or None if the digits look partial.

    OCR sometimes splits the number into touching fragments ("49," + "616,905"),
    so fragments that continue the value are joined before it is validated.
    """
    if label is None:
        return None
    inline_text = parse_inline_ranking_text(label.text)
    if not label.box:
        return _validated_ranking_number(inline_text) if inline_text is not None else None
    _, anchor_top, anchor_right, anchor_bottom = bounds_from_box(label.box)
    anchor_center_y = (anchor_top + anchor_bottom) / 2.0
    candidates: list[tuple[float, float, OCRLine]] = []
    for line in lines:
        if line is label or not line.box or parse_ranking_value(line.text) is None:
            continue
        left, top, _, bottom = bounds_from_box(line.box)
        center_y = (top + bottom) / 2.0
        x_gap = left - anchor_right
        if x_gap < -30 or abs(center_y - anchor_center_y) > 80:
            continue
        candidates.append((abs(center_y - anchor_center_y) + x_gap, left, line))
    if inline_text is not None:
        # The value starts inside the label line; only fragments after it can continue it.
        anchor, prefix = label, inline_text
    elif candidates:
        anchor, prefix = min(candidates, key=lambda item: item[0])[2], ""
    else:
        return None
    chain = [anchor] + [line for _, _, line in candidates
                        if line is not anchor and _same_row(line, anchor)]
    chain.sort(key=lambda line: bounds_from_box(line.box)[0])
    # Keep the run of horizontally touching fragments that contains the anchor.
    start = end = next(index for index, line in enumerate(chain) if line is anchor)
    while start > 0 and anchor is not label and _touching(chain[start - 1], chain[start]):
        start -= 1
    while end + 1 < len(chain) and _touching(chain[end], chain[end + 1]):
        end += 1
    pieces = [prefix if line is label else line.text.strip() for line in chain[start:end + 1]]
    return _validated_ranking_number("".join(pieces))


def _same_row(line: OCRLine, anchor: OCRLine) -> bool:
    _, top, _, bottom = bounds_from_box(line.box)
    _, anchor_top, _, anchor_bottom = bounds_from_box(anchor.box)
    return abs((top + bottom) - (anchor_top + anchor_bottom)) / 2.0 <= (anchor_bottom - anchor_top) / 2.0


def _touching(left_line: OCRLine, right_line: OCRLine) -> bool:
    gap = bounds_from_box(right_line.box)[0] - bounds_from_box(left_line.box)[2]
    return abs(gap) <= _RANKING_FRAGMENT_MAX_GAP_PX


_RANKING_FRAGMENT_MAX_GAP_PX = 30
# OCR renders the comma as "," "." or occasionally "-" ("52.048-104").
_RANKING_SEPARATORS = "[,.\\-]"
_RANKING_NUMBER_PATTERN = re.compile(rf"\d+(?:{_RANKING_SEPARATORS}\d+)*")


def _validated_ranking_number(text: str) -> int | None:
    """Digits with thousands separators, of which OCR may drop some ("52.048104").

    Every group after a separator must hold a multiple of three digits, so
    truncated fade-in/out reads such as "39.9" or "49," are rejected.
    """
    compact = re.sub(r"\s+", "", text)
    if not _RANKING_NUMBER_PATTERN.fullmatch(compact):
        return None
    if any(len(group) % 3 for group in re.split(_RANKING_SEPARATORS, compact)[1:]):
        return None
    return normalize_number(compact)


def parse_inline_ranking_text(text: str) -> str | None:
    match = _INLINE_RANKING_POINT_PATTERN.search(text)
    return match.group(1).strip() if match is not None else None


def parse_inline_ranking_point(text: str) -> int | None:
    value = parse_inline_ranking_text(text)
    return _validated_ranking_number(value) if value is not None else None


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
