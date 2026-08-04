"""Selection and overlay policy for mobile timer CTC evidence."""

from __future__ import annotations

from dataclasses import replace
from typing import Iterable, Mapping, Sequence

from .offline_runtime import MessageKey
from .raid_timer_normalization import TimerNormalizationResult
from .session_aggregator import (
    RaidFieldCandidateEvidence,
    RaidFieldEvidence,
    SceneObservation,
)
from .timer_crop_arena import TimerCropArena
from .timer_ctc import TimerCTCCandidate


TIER1_TIMER_METHODS = frozenset({"held_previous", "pre_start_unresolved"})
TIMER_CTC_MIN_MEAN_EMISSION = 0.85
TIMER_CTC_MIN_LOG_MARGIN = 1.0


def select_tier1_timer_records(
    provisional: TimerNormalizationResult,
    arena: TimerCropArena,
) -> tuple[tuple[MessageKey, int, str], ...]:
    record_by_frame = {record.frame_index: record for record in arena.records}
    stream_by_frame = {record.frame_index: record.stream_id for record in arena.records}
    selected: list[tuple[MessageKey, int, str]] = []
    for resolution in provisional.records:
        if resolution.resolution_method not in TIER1_TIMER_METHODS:
            continue
        crop_record = record_by_frame.get(resolution.frame_index)
        if crop_record is None:
            continue
        selected.append(
            (
                MessageKey(
                    stream_by_frame[resolution.frame_index],
                    resolution.frame_index,
                ),
                crop_record.record_id,
                f"tier1:{resolution.resolution_method}",
            )
        )
    return tuple(sorted(selected, key=lambda item: item[0]))


def mobile_timer_ctc_decision(
    candidates: Sequence[TimerCTCCandidate],
) -> tuple[TimerCTCCandidate | None, str]:
    if not candidates:
        return None, "no_grammar_candidate"
    best = candidates[0]
    margin = (
        float("inf")
        if len(candidates) == 1
        else best.log_probability - candidates[1].log_probability
    )
    if best.mean_emission_probability < TIMER_CTC_MIN_MEAN_EMISSION:
        return None, "weak_emission_evidence"
    if margin < TIMER_CTC_MIN_LOG_MARGIN:
        return None, "ambiguous_candidate_margin"
    return best, "accepted"


def accepted_mobile_timer_ctc_candidate(
    candidates: Sequence[TimerCTCCandidate],
) -> TimerCTCCandidate | None:
    return mobile_timer_ctc_decision(candidates)[0]


def apply_mobile_timer_ctc_evidence(
    observations: Iterable[SceneObservation],
    timer_candidates: Mapping[MessageKey, Sequence[TimerCTCCandidate]],
    *,
    stream_id: str,
) -> tuple[SceneObservation, ...]:
    refined: list[SceneObservation] = []
    for observation in observations:
        if observation.raid is None:
            refined.append(observation)
            continue
        candidates = timer_candidates.get(
            MessageKey(stream_id, observation.frame_index), ()
        )
        accepted = accepted_mobile_timer_ctc_candidate(candidates)
        if accepted is None:
            refined.append(observation)
            continue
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
        margin = (
            None
            if len(candidates) == 1
            else accepted.log_probability - candidates[1].log_probability
        )
        fallback = RaidFieldCandidateEvidence(
            value=accepted.text,
            confidence=accepted.mean_emission_probability,
            issue=None,
            lines=(
                {
                    "text": accepted.text,
                    "score": accepted.mean_emission_probability,
                    "box": [],
                    "provenance": "rapidocr_mobile_ctc_grammar",
                    "ctc_log_probability": accepted.log_probability,
                    "ctc_log_margin": margin,
                    "candidate_reason": "tier1_provisional_timer_resolution",
                },
            ),
        )
        fields = dict(observation.raid_field_evidence or {})
        fields["timer"] = RaidFieldEvidence(
            primary=primary,
            fallback=fallback,
            selected_source="fallback",
            final_value=accepted.text,
        )
        refined.append(
            replace(
                observation,
                raid=replace(observation.raid, timer=accepted.text),
                raid_field_evidence=fields,
            )
        )
    return tuple(refined)


__all__ = [
    "TIER1_TIMER_METHODS",
    "TIMER_CTC_MIN_LOG_MARGIN",
    "TIMER_CTC_MIN_MEAN_EMISSION",
    "accepted_mobile_timer_ctc_candidate",
    "apply_mobile_timer_ctc_evidence",
    "mobile_timer_ctc_decision",
    "select_tier1_timer_records",
]
