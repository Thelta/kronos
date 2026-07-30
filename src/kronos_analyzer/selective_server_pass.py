"""Policy for the one-shot server OCR refinement pass."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Callable, Iterable, Mapping, Sequence

from .offline_runtime import MessageKey
from .raid import extract_timer_value
from .raid_timer_normalization import TimerNormalizationResult
from .schemas import OCRLine
from .session_aggregator import (
    RaidFieldCandidateEvidence,
    RaidFieldEvidence,
    SceneObservation,
)
from .timer_crop_arena import TimerCropArena


TIER1_TIMER_METHODS = frozenset({"held_previous", "pre_start_unresolved"})


@dataclass(frozen=True, slots=True)
class ServerPassResult:
    timer_lines: Mapping[MessageKey, OCRLine]
    character_select_runs: Mapping[MessageKey, Any]
    character_select_results: Mapping[MessageKey, Any]
    timer_selection_reasons: Mapping[MessageKey, str]
    character_select_selection_reasons: Mapping[MessageKey, str]


def select_tier1_timer_records(
    provisional: TimerNormalizationResult,
    arena: TimerCropArena,
) -> tuple[tuple[MessageKey, int, str], ...]:
    """Select only provisional Tier 1 methods that have preserved crops."""

    record_by_frame = {record.frame_index: record for record in arena.records}
    selected: list[tuple[MessageKey, int, str]] = []
    stream_by_frame = {record.frame_index: record.stream_id for record in arena.records}
    for resolution in provisional.records:
        if resolution.resolution_method not in TIER1_TIMER_METHODS:
            continue
        crop_record = record_by_frame.get(resolution.frame_index)
        if crop_record is None:
            continue
        key = MessageKey(stream_by_frame[resolution.frame_index], resolution.frame_index)
        selected.append(
            (
                key,
                crop_record.record_id,
                f"tier1:{resolution.resolution_method}",
            )
        )
    return tuple(sorted(selected, key=lambda item: item[0]))


def run_selective_server_pass(
    *,
    engine: Any,
    timer_requests: Sequence[tuple[MessageKey, int, str]],
    timer_arena: TimerCropArena,
    character_select_keys: Iterable[MessageKey],
    replay_frame: Callable[[MessageKey], Any],
    process_character_select: Callable[[MessageKey, Any, Any], Any] | None = None,
) -> ServerPassResult:
    """Load server OCR once, process both work classes, and unload once."""

    timer_lines: dict[MessageKey, OCRLine] = {}
    character_runs: dict[MessageKey, Any] = {}
    character_results: dict[MessageKey, Any] = {}
    timer_reasons = {key: reason for key, _, reason in timer_requests}
    character_keys = tuple(sorted(set(character_select_keys)))
    character_reasons = {
        key: "mobile_positive_character_select" for key in character_keys
    }
    try:
        # Recognition-only crop batching: no server detector is called here.
        if timer_requests:
            crops = [
                timer_arena.read(record_id)
                for _, record_id, _ in timer_requests
            ]
            lines = engine.recognize_crops(
                crops,
                profile="digits",
                model_preset="server",
            )
            if len(lines) != len(timer_requests):
                raise ValueError(
                    "server timer recognizer returned a different result count"
                )
            timer_lines = {
                key: line
                for (key, _, _), line in zip(timer_requests, lines, strict=True)
            }
        for key in character_keys:
            image = replay_frame(key)
            run = engine.run(
                image,
                f"{key.stream_id}.frame_{key.frame_index:06d}.png",
                model_preset="server",
            )
            character_runs[key] = run
            if process_character_select is not None:
                character_results[key] = process_character_select(
                    key, image, run
                )
    finally:
        unload = getattr(engine, "unload", None)
        if callable(unload):
            unload()
    return ServerPassResult(
        timer_lines=timer_lines,
        character_select_runs=character_runs,
        character_select_results=character_results,
        timer_selection_reasons=timer_reasons,
        character_select_selection_reasons=character_reasons,
    )


def apply_server_timer_evidence(
    observations: Iterable[SceneObservation],
    timer_lines: Mapping[MessageKey, OCRLine],
    *,
    stream_id: str,
) -> tuple[SceneObservation, ...]:
    """Overlay server candidates before the final ordered normalization."""

    refined: list[SceneObservation] = []
    for observation in observations:
        line = timer_lines.get(MessageKey(stream_id, observation.frame_index))
        if line is None or observation.raid is None:
            refined.append(observation)
            continue
        parsed = extract_timer_value(line.text)
        if not parsed:
            # Rejected server evidence is still explicit in the fallback
            # candidate, while the mobile-selected value remains unchanged.
            final_timer = observation.raid.timer
            issue = "timer_parse_failure"
        else:
            final_timer = parsed
            issue = None
        existing = (observation.raid_field_evidence or {}).get("timer")
        primary = (
            existing.primary
            if existing is not None
            else RaidFieldCandidateEvidence(
                value=observation.raid.timer,
                confidence=None,
                issue=None,
                lines=(),
            )
        )
        fallback = RaidFieldCandidateEvidence(
            value=parsed or None,
            confidence=line.score,
            issue=issue,
            lines=(
                {
                    "text": line.text,
                    "score": line.score,
                    "box": line.box,
                    "provenance": "rapidocr_server_recognition_only",
                    "candidate_reason": "tier1_provisional_timer_resolution",
                },
            ),
        )
        fields = dict(observation.raid_field_evidence or {})
        fields["timer"] = RaidFieldEvidence(
            primary=primary,
            fallback=fallback,
            selected_source="fallback" if parsed else (
                existing.selected_source if existing is not None else "missing"
            ),
            final_value=final_timer,
        )
        refined.append(
            replace(
                observation,
                raid=replace(observation.raid, timer=final_timer),
                raid_field_evidence=fields,
            )
        )
    return tuple(refined)


__all__ = [
    "ServerPassResult",
    "TIER1_TIMER_METHODS",
    "apply_server_timer_evidence",
    "run_selective_server_pass",
    "select_tier1_timer_records",
]
