from __future__ import annotations

from dataclasses import asdict
from typing import Any, Sequence

from .schemas import OCRDump, OCRLine


def ocr_line_payloads(lines: Sequence[OCRLine]) -> list[dict[str, Any]]:
    return [asdict(line) for line in lines]


def line_reference(lines: Sequence[OCRLine], line: OCRLine | None) -> dict[str, Any] | None:
    if line is None:
        return None
    try:
        index = next(index for index, candidate in enumerate(lines) if candidate is line)
    except StopIteration:
        try:
            index = list(lines).index(line)
        except ValueError:
            index = None
    return {
        "line_index": index,
        "text": line.text,
        "score": line.score,
        "box": line.box,
    }


def build_character_select_diagnostics(
    dump: OCRDump,
    *,
    star_results: Sequence[Any],
    squad_selection: Any = None,
) -> dict[str, Any]:
    from .character_select import find_boundary_anchors
    from .config import CHARACTER_SELECT_CONFIG

    top, bottom = find_boundary_anchors(dump.lines, CHARACTER_SELECT_CONFIG.boundary)
    return {
        "fields": [],
        "regions": [
            {
                "name": f"star[{index}]",
                "xyxy": list(result.region),
            }
            for index, result in enumerate(star_results, start=1)
        ],
        "boundary_anchors": {
            "top": line_reference(dump.lines, top),
            "bottom": line_reference(dump.lines, bottom),
        },
        "star_values": [asdict(result) for result in star_results],
        # Selected 部隊 tab with the per-tab brightness it was decided from.
        "squad_tab": asdict(squad_selection) if squad_selection is not None else None,
    }


def build_raid_diagnostics(
    dump: OCRDump,
    result: Any,
    *,
    field_evidence: dict[str, Any] | None = None,
) -> dict[str, Any]:
    from .raid import (
        find_auto_line,
        find_boss_hp_line,
        find_cost_label_line,
        find_timer_line,
    )

    hp_line = find_boss_hp_line(dump.lines)
    timer_line = find_timer_line(dump.lines)
    cost_label = find_cost_label_line(dump.lines)
    auto_line = find_auto_line(dump.lines, cost_label)
    fields = [
        _field("boss_hp", [result.boss_remaining_hp, result.boss_total_hp], dump, hp_line),
        _field("timer", result.timer, dump, timer_line),
        # Cost digits in the OCR dump are intentionally not candidate evidence.
        _field("cost", result.cost, dump, cost_label),
    ]
    if field_evidence is not None:
        fields = [
            _evidence_field(name, field_evidence[name])
            for name in ("boss_hp", "timer", "cost")
        ]
    return {
        "fields": fields,
        "regions": [],
        "anchors": {
            "cost_label": line_reference(dump.lines, cost_label),
            "auto": line_reference(dump.lines, auto_line),
        },
    }


def _evidence_field(name: str, evidence: dict[str, Any]) -> dict[str, Any]:
    selected_source = str(evidence.get("selected_source", "missing"))
    primary = evidence.get("primary")
    fallback = evidence.get("fallback")
    selected = (
        primary
        if selected_source == "primary"
        else fallback if selected_source == "fallback" else None
    )
    selected_lines = list((selected or {}).get("lines") or [])
    fallback_lines = list((fallback or {}).get("lines") or [])
    return {
        "name": name,
        "value": evidence.get("final_value"),
        "source": selected_source,
        "selected_source": selected_source,
        "lines": selected_lines,
        "region_xyxy": (
            (evidence.get("classifier") or {}).get("region_xyxy")
            if selected_source == "classifier"
            else
            (fallback or {}).get("region_xyxy")
            if selected_source == "fallback"
            else None
        ),
        "fallback_lines": fallback_lines,
        "issue": evidence.get("final_issue"),
        "primary": primary,
        "fallback": fallback,
        "color_evidence": evidence.get("color_evidence"),
        "fallback_bbox_state": evidence.get("fallback_bbox_state"),
        "bbox_skew_degrees": evidence.get("bbox_skew_degrees"),
        "fallback_method": evidence.get("fallback_method"),
        "local_detection_candidates": evidence.get(
            "local_detection_candidates"
        ),
        "anchor": evidence.get("anchor"),
        "localizer": evidence.get("localizer"),
        "classifier": evidence.get("classifier"),
    }


def build_result_diagnostics(dump: OCRDump, result: Any) -> dict[str, Any]:
    from .result import find_battle_time_line, find_line_containing

    ranking_label = find_line_containing(dump.lines, "rankingpoint")
    timer_label = find_line_containing(dump.lines, "戦闘時間")
    timer_line = find_battle_time_line(dump.lines, timer_label)
    outcome_lines = [
        line_reference(dump.lines, line)
        for line in dump.lines
        if any(token in line.text.casefold() for token in ("defeat", "battle complete"))
    ]
    return {
        "fields": [
            {
                "name": "outcome",
                "value": result.outcome,
                "source": "derived",
                "lines": outcome_lines,
                "issue": "conflicting_evidence" if result.outcome == "unknown" else None,
            },
            {
                "name": "ranking_point",
                "value": result.ranking_point,
                "source": "full_frame_ocr" if result.ranking_point is not None else "none",
                "lines": [line_reference(dump.lines, ranking_label)] if ranking_label else [],
                "issue": None if result.ranking_point is not None else "not_recognized",
            },
            _field("battle_time_ms", result.battle_time_ms, dump, timer_line),
        ],
        "regions": [],
        "anchors": {
            "ranking_label": line_reference(dump.lines, ranking_label),
            "battle_time_label": line_reference(dump.lines, timer_label),
        },
    }


def _field(name: str, value: Any, dump: OCRDump, line: OCRLine | None) -> dict[str, Any]:
    return {
        "name": name,
        "value": value,
        "source": "full_frame_ocr" if line is not None else "none",
        "lines": [line_reference(dump.lines, line)] if line is not None else [],
        "region_xyxy": None,
        "fallback_lines": [],
        "issue": None if value not in (None, "", [None, None]) else "not_recognized",
    }


__all__ = [
    "build_character_select_diagnostics",
    "build_raid_diagnostics",
    "build_result_diagnostics",
    "line_reference",
    "ocr_line_payloads",
]
