"""Data-driven OCR scene classification.

Keywords, blocker screens and dialog kinds live in
``data/scene_definitions.json``; this module only owns the matching policy
(substring hit, or rapidfuzz ratio above ``fuzzy_min_score``) and the
precedence between scenes.  Classification is purely content based: it never
looks at fixed screen positions, because many recordings rescale or offset the
game inside an overlay.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from importlib.resources import files
from typing import Any

from .schemas import OCRDump, OCRLine

_DEFINITIONS_RESOURCE = "data/scene_definitions.json"


@dataclass(frozen=True)
class SceneDetectionResult:
    scene: str | None
    matched_keywords: dict[str, list[dict[str, object]]]
    matched_scenes: list[str]
    failure_reason: str | None
    # Kind of modal dialog drawn over a character-select frame
    # (``dialog.kinds`` in the definitions); ``None`` when there is none.
    overlay: str | None = None


@dataclass(frozen=True)
class NotificationRule:
    scene: str
    contains: tuple[str, ...]


@dataclass(frozen=True)
class PauseRule:
    scene: str
    requires: str
    keyword: str


@dataclass(frozen=True)
class BlockerRule:
    """Non-gameplay screen that wins over raid/raid_pause keywords.

    Fires on a line starting with any ``line_prefixes`` entry (case
    insensitive), on any fuzzy ``keywords`` match, or when every text of one
    ``co_occurring`` group is present in the frame.
    """

    name: str
    line_prefixes: tuple[str, ...] = ()
    keywords: tuple[str, ...] = ()
    co_occurring: tuple[tuple[str, ...], ...] = ()


@dataclass(frozen=True)
class DialogKind:
    name: str
    markers: tuple[str, ...]
    titles: tuple[str, ...] = ()


@dataclass(frozen=True)
class DialogRule:
    button_texts: tuple[str, ...]
    default_kind: str
    close_texts: tuple[str, ...]
    kinds: tuple[DialogKind, ...]


@dataclass(frozen=True)
class SceneDefinitions:
    fuzzy_min_score: float
    notification: NotificationRule
    scenes: dict[str, tuple[str, ...]]
    pause: PauseRule
    dialog: DialogRule
    blockers: tuple[BlockerRule, ...] = ()


@dataclass(frozen=True)
class DialogOverlay:
    """A modal dialog over the frame.

    ``box`` is ``(left, top, right, bottom)`` in frame pixels, derived only
    from the dialog's own OCR lines (title/marker down to its button row), or
    ``None`` when the dialog extent cannot be established.
    """

    kind: str
    box: tuple[float, float, float, float] | None


def _str_tuple(value: Any, label: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(item, str) and item for item in value):
        raise ValueError(f"Scene definitions: {label} must be a list of non-empty strings")
    return tuple(value)


def parse_scene_definitions(payload: Any) -> SceneDefinitions:
    if not isinstance(payload, dict):
        raise ValueError("Scene definitions must be a JSON object")
    scenes_raw = payload.get("scenes")
    if not isinstance(scenes_raw, dict) or not scenes_raw:
        raise ValueError("Scene definitions: scenes must be a non-empty object")
    scenes = {
        str(name): _str_tuple(keywords, f"scenes.{name}")
        for name, keywords in scenes_raw.items()
    }
    notification = payload.get("notification") or {}
    pause = payload.get("pause") or {}
    dialog = payload.get("dialog") or {}
    if pause.get("requires") not in scenes:
        raise ValueError("Scene definitions: pause.requires must name a keyword scene")
    blockers: list[BlockerRule] = []
    for raw in payload.get("blockers", []):
        if not isinstance(raw, dict) or not isinstance(raw.get("name"), str):
            raise ValueError("Scene definitions: blockers entries need a name")
        rule = BlockerRule(
            name=raw["name"],
            line_prefixes=_str_tuple(raw.get("line_prefixes", []), "blockers.line_prefixes"),
            keywords=_str_tuple(raw.get("keywords", []), "blockers.keywords"),
            co_occurring=tuple(
                _str_tuple(group, "blockers.co_occurring")
                for group in raw.get("co_occurring", [])
            ),
        )
        if not (rule.line_prefixes or rule.keywords or rule.co_occurring):
            raise ValueError(f"Scene definitions: blocker {rule.name!r} has no rule")
        if rule.name in scenes:
            raise ValueError(f"Scene definitions: blocker {rule.name!r} shadows a scene")
        blockers.append(rule)
    kinds = tuple(
        DialogKind(
            name=str(raw["name"]),
            markers=_str_tuple(raw["markers"], "dialog.kinds.markers"),
            titles=_str_tuple(raw.get("titles", []), "dialog.kinds.titles"),
        )
        for raw in dialog.get("kinds", [])
    )
    return SceneDefinitions(
        fuzzy_min_score=float(payload.get("fuzzy_min_score", 80)),
        notification=NotificationRule(
            scene=str(notification["scene"]),
            contains=_str_tuple(notification["contains"], "notification.contains"),
        ),
        scenes=scenes,
        pause=PauseRule(
            scene=str(pause["scene"]),
            requires=str(pause["requires"]),
            keyword=str(pause["keyword"]),
        ),
        dialog=DialogRule(
            button_texts=_str_tuple(dialog["button_texts"], "dialog.button_texts"),
            default_kind=str(dialog.get("default_kind", "generic_dialog")),
            close_texts=_str_tuple(dialog.get("close_texts", []), "dialog.close_texts"),
            kinds=kinds,
        ),
        blockers=tuple(blockers),
    )


@lru_cache(maxsize=1)
def load_scene_definitions() -> SceneDefinitions:
    payload = json.loads(
        files("kronos_analyzer").joinpath(_DEFINITIONS_RESOURCE).read_text(encoding="utf-8")
    )
    return parse_scene_definitions(payload)


def _keyword_score(upper_keyword: str, text: str) -> float:
    from rapidfuzz import fuzz

    upper_text = text.upper()
    if upper_keyword in upper_text:
        return 100.0
    return float(fuzz.ratio(upper_keyword, upper_text))


def best_keyword_match(keyword: str, lines: list[OCRLine]) -> tuple[int, OCRLine, float]:
    """Best line for ``keyword``: substring hit scores 100, else rapidfuzz ratio."""
    upper = keyword.upper()
    return max(
        [(index, line, _keyword_score(upper, line.text)) for index, line in enumerate(lines)],
        key=lambda match: match[2],
    )


def _match_entry(keyword: str, index: int | None, line: OCRLine | None, score: float) -> dict[str, object]:
    return {
        "keyword": keyword,
        "score": float(score),
        "line_index": index,
        "line_text": line.text if line is not None else None,
    }


def classify_scene(
    dump: OCRDump,
    definitions: SceneDefinitions | None = None,
) -> SceneDetectionResult:
    """Classify one frame.

    Precedence: notification, character_select (a modal dialog only sets
    ``overlay``), result, blocker screens (scene ``None`` with the blocker
    name as ``failure_reason``), raid_pause, raid.
    """
    definitions = definitions or load_scene_definitions()
    if dump.line_count == 0:
        return SceneDetectionResult(
            scene=None,
            matched_keywords={},
            matched_scenes=[],
            failure_reason="no_ocr_lines",
        )

    notification = definitions.notification
    for index, line in enumerate(dump.lines):
        keyword = next((text for text in notification.contains if text in line.text), None)
        if keyword is not None:
            return SceneDetectionResult(
                scene=notification.scene,
                matched_keywords={
                    notification.scene: [_match_entry(keyword, index, line, 100.0)]
                },
                matched_scenes=[notification.scene],
                failure_reason=None,
            )

    threshold = definitions.fuzzy_min_score
    matched_keywords: dict[str, list[dict[str, object]]] = {}
    for scene, scene_keywords in definitions.scenes.items():
        for keyword in scene_keywords:
            index, line, score = best_keyword_match(keyword, dump.lines)
            if score > threshold:
                matched_keywords.setdefault(scene, []).append(
                    _match_entry(keyword, index, line, score)
                )

    pause = definitions.pause
    pause_index, pause_line, pause_score = best_keyword_match(pause.keyword, dump.lines)
    pause_matched = pause_score > threshold
    matched_scenes = [scene for scene in definitions.scenes if scene in matched_keywords]

    overlay: DialogOverlay | None = None
    blocker: str | None = None
    if "character_select" in matched_keywords:
        # A modal dialog (start-skill picker, support request, ...) does not
        # change the underlying scene; extraction masks the dialog instead.
        scene: str | None = "character_select"
        overlay = detect_dialog_overlay(dump, definitions)
    elif "result" in matched_keywords:
        scene = "result"
    elif (blocker_match := match_blocker(dump, definitions)) is not None:
        blocker, entry = blocker_match
        matched_keywords[blocker] = [entry]
        scene = None
    elif pause.requires in matched_keywords and pause_matched:
        scene = pause.scene
        matched_keywords[scene] = [
            _match_entry(pause.keyword, pause_index, pause_line, pause_score)
        ]
        matched_scenes.append(scene)
    elif "raid" in matched_keywords:
        scene = "raid"
    else:
        scene = None

    return SceneDetectionResult(
        scene=scene,
        matched_keywords=matched_keywords,
        matched_scenes=matched_scenes,
        failure_reason=(
            None if scene is not None else (blocker or "no_scene_keyword_match")
        ),
        overlay=overlay.kind if overlay is not None else None,
    )


def match_blocker(
    dump: OCRDump,
    definitions: SceneDefinitions,
) -> tuple[str, dict[str, object]] | None:
    """First blocker rule that fires, with the evidence that fired it."""
    threshold = definitions.fuzzy_min_score
    for rule in definitions.blockers:
        prefixes = tuple(prefix.upper() for prefix in rule.line_prefixes)
        for index, line in enumerate(dump.lines):
            text = line.text.strip().upper()
            prefix = next((item for item in prefixes if text.startswith(item)), None)
            if prefix is not None:
                return rule.name, _match_entry(prefix, index, line, 100.0)
        for keyword in rule.keywords:
            index, line, score = best_keyword_match(keyword, dump.lines)
            if score > threshold:
                return rule.name, _match_entry(keyword, index, line, score)
        for group in rule.co_occurring:
            if all(text in dump.combined_text for text in group):
                return rule.name, _match_entry("+".join(group), None, None, 100.0)
    return None


def line_bounds(line: OCRLine) -> tuple[float, float, float, float]:
    xs = [float(point[0]) for point in line.box]
    ys = [float(point[1]) for point in line.box]
    return min(xs), min(ys), max(xs), max(ys)


def _matching_lines(keyword: str, lines: list[OCRLine], threshold: float) -> list[OCRLine]:
    upper = keyword.upper()
    return [line for line in lines if _keyword_score(upper, line.text) > threshold]


def _center_x(bounds: tuple[float, float, float, float]) -> float:
    return (bounds[0] + bounds[2]) / 2.0


def _center_y(bounds: tuple[float, float, float, float]) -> float:
    return (bounds[1] + bounds[3]) / 2.0


def _button_row(
    lines: list[OCRLine],
    button_texts: tuple[str, ...],
    threshold: float,
) -> list[tuple[float, float, float, float]] | None:
    """Bounds of one line per button text, all on one row, tightest row wins."""
    candidates = [
        [line_bounds(line) for line in _matching_lines(text, lines, threshold)]
        for text in button_texts
    ]
    if not candidates or any(not group for group in candidates):
        return None
    # Anchor on the longest label: it is the least ambiguous OCR hit.
    anchor_index = max(range(len(button_texts)), key=lambda i: len(button_texts[i]))
    best: list[tuple[float, float, float, float]] | None = None
    best_spread = float("inf")
    for anchor in candidates[anchor_index]:
        row = [anchor]
        for index, group in enumerate(candidates):
            if index == anchor_index:
                continue
            same_row = [b for b in group if anchor[1] <= _center_y(b) <= anchor[3]]
            if not same_row:
                row = []
                break
            row.append(min(same_row, key=lambda b: abs(_center_x(b) - _center_x(anchor))))
        if not row:
            continue
        spread = max(b[2] for b in row) - min(b[0] for b in row)
        if spread < best_spread:
            best, best_spread = row, spread
    return best


def detect_dialog_overlay(
    dump: OCRDump,
    definitions: SceneDefinitions | None = None,
) -> DialogOverlay | None:
    """Recognise a modal dialog from its button texts plus a kind marker.

    A dialog is present when every ``dialog.button_texts`` entry occurs in the
    frame text.  For a known kind the box spans from the kind's title (or its
    marker) down to the button row, horizontally symmetric around the button
    row centre and wide enough to hold every dialog anchor (including a close
    glyph right of centre).  Generic dialogs get no box: their extent cannot be
    established from text alone.
    """
    definitions = definitions or load_scene_definitions()
    rule = definitions.dialog
    if not rule.button_texts or not all(text in dump.combined_text for text in rule.button_texts):
        return None
    threshold = definitions.fuzzy_min_score
    lines = [line for line in dump.lines if line.box and line.text]

    kind: DialogKind | None = None
    marker: tuple[float, float, float, float] | None = None
    for candidate in rule.kinds:
        hits = [
            line_bounds(line)
            for keyword in candidate.markers
            for line in _matching_lines(keyword, lines, threshold)
        ]
        if hits:
            kind, marker = candidate, hits[0]
            break
    if kind is None or marker is None:
        return DialogOverlay(kind=rule.default_kind, box=None)

    buttons = _button_row(lines, rule.button_texts, threshold)
    if buttons is None:
        return DialogOverlay(kind=kind.name, box=None)
    buttons_left = min(b[0] for b in buttons)
    buttons_right = max(b[2] for b in buttons)
    buttons_top = min(b[1] for b in buttons)
    buttons_bottom = max(b[3] for b in buttons)
    if marker[3] > buttons_top or marker[2] < buttons_left or marker[0] > buttons_right:
        # The marker is not the body of the dialog that owns this button row.
        return DialogOverlay(kind=kind.name, box=None)

    anchors = [*buttons, marker]
    titles = [
        bounds
        for keyword in kind.titles
        for line in _matching_lines(keyword, lines, threshold)
        if (bounds := line_bounds(line))[3] <= marker[1]
        and buttons_left <= _center_x(bounds) <= buttons_right
    ]
    if titles:
        # The nearest title above the marker belongs to this dialog.
        anchors.append(max(titles, key=lambda bounds: bounds[3]))
    top = min(bounds[1] for bounds in anchors)
    center_x = (buttons_left + buttons_right) / 2.0
    marker_height = max(1.0, marker[3] - marker[1])
    close_texts = {text.upper() for text in rule.close_texts}
    for line in lines:
        if line.text.strip().upper() not in close_texts:
            continue
        bounds = line_bounds(line)
        if top - marker_height <= _center_y(bounds) <= marker[1] and bounds[0] > center_x:
            anchors.append(bounds)
    top = min(bounds[1] for bounds in anchors)
    half_width = max(max(abs(b[0] - center_x), abs(b[2] - center_x)) for b in anchors)
    return DialogOverlay(
        kind=kind.name,
        box=(center_x - half_width, top, center_x + half_width, buttons_bottom),
    )
