"""Grammar-constrained CTC evidence for the fixed raid timer alphabet."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np

@dataclass(frozen=True, slots=True)
class TimerCTCCandidate:
    """One recognizer-backed timer path, ordered by CTC probability."""

    text: str
    log_probability: float
    mean_emission_probability: float


def decode_timer_ctc_candidates(
    token_indices: np.ndarray,
    token_scores: np.ndarray,
    characters: Sequence[str],
    *,
    timer_max_ms: int,
    max_candidates: int = 3,
    beam_width: int = 2048,
) -> tuple[TimerCTCCandidate, ...]:
    """Decode only CTC paths that contain an observed ``MM:SS.mmm`` token.

    ``token_indices`` and ``token_scores`` contain a compact per-timestep
    selection made from the recognizer output. Missing characters are never
    inserted: every emitted timer character must be present in this evidence.
    """

    indices = np.asarray(token_indices)
    scores = np.asarray(token_scores)
    if indices.ndim != 2 or scores.shape != indices.shape:
        raise ValueError("Timer CTC evidence must have equal [time, top_k] arrays")
    if timer_max_ms <= 0:
        raise ValueError("timer_max_ms must be positive")
    if max_candidates <= 0 or beam_width <= 0:
        raise ValueError("Timer CTC candidate and beam limits must be positive")

    # state -> (summed log probability, emitted probabilities for the best
    # individual path reaching the state). ``last`` is the previous raw CTC
    # token; blank resets it so a repeated character can be emitted.
    beams: dict[tuple[str, int | None], tuple[float, tuple[float, ...]]] = {
        ("", None): (0.0, ())
    }
    for timestep_indices, timestep_scores in zip(indices, scores, strict=True):
        next_beams: dict[
            tuple[str, int | None], tuple[float, tuple[float, ...]]
        ] = {}
        for (prefix, last), (path_logp, emissions) in beams.items():
            for raw_index, raw_score in zip(
                timestep_indices, timestep_scores, strict=True
            ):
                index = int(raw_index)
                probability = float(raw_score)
                if probability <= 0.0 or not math.isfinite(probability):
                    continue
                step_logp = path_logp + math.log(probability)
                if index == 0:
                    _merge_beam(next_beams, (prefix, None), step_logp, emissions)
                    continue
                if not 0 <= index < len(characters):
                    continue
                character = str(characters[index])
                if character not in "0123456789:.":
                    continue
                if index == last:
                    _merge_beam(
                        next_beams,
                        (prefix, last),
                        step_logp,
                        emissions,
                    )
                    continue
                candidate_prefix = prefix + character
                if not _valid_timer_prefix(candidate_prefix, timer_max_ms):
                    continue
                _merge_beam(
                    next_beams,
                    (candidate_prefix, index),
                    step_logp,
                    emissions + (probability,),
                )
        beams = dict(
            sorted(
                next_beams.items(),
                key=lambda item: (-item[1][0], item[0][0], item[0][1] or -1),
            )[:beam_width]
        )
        if not beams:
            break

    completed: dict[str, tuple[float, tuple[float, ...]]] = {}
    for (text, _last), evidence in beams.items():
        if len(text) != 9 or not _valid_timer_prefix(text, timer_max_ms):
            continue
        existing = completed.get(text)
        if existing is None:
            completed[text] = evidence
        else:
            completed[text] = (
                _logaddexp(existing[0], evidence[0]),
                existing[1] if existing[0] >= evidence[0] else evidence[1],
            )
    ordered = sorted(completed.items(), key=lambda item: (-item[1][0], item[0]))
    return tuple(
        TimerCTCCandidate(
            text=text,
            log_probability=logp,
            mean_emission_probability=(
                sum(emissions) / len(emissions) if emissions else 0.0
            ),
        )
        for text, (logp, emissions) in ordered[:max_candidates]
    )


def _merge_beam(
    target: dict[tuple[str, int | None], tuple[float, tuple[float, ...]]],
    state: tuple[str, int | None],
    log_probability: float,
    emissions: tuple[float, ...],
) -> None:
    existing = target.get(state)
    if existing is None:
        target[state] = (log_probability, emissions)
        return
    target[state] = (
        _logaddexp(existing[0], log_probability),
        existing[1] if existing[0] >= log_probability else emissions,
    )


def _logaddexp(left: float, right: float) -> float:
    maximum = max(left, right)
    return maximum + math.log(math.exp(left - maximum) + math.exp(right - maximum))


def _valid_timer_prefix(text: str, timer_max_ms: int) -> bool:
    if len(text) > 9:
        return False
    for position, character in enumerate(text):
        expected = ":" if position == 2 else "." if position == 5 else "digit"
        if expected == "digit":
            if character not in "0123456789":
                return False
            if position == 3 and character > "5":
                return False
        elif character != expected:
            return False
    if len(text) == 9:
        minutes = int(text[:2])
        seconds = int(text[3:5])
        millis = int(text[6:])
        return minutes * 60_000 + seconds * 1000 + millis <= timer_max_ms
    return True


__all__ = ["TimerCTCCandidate", "decode_timer_ctc_candidates"]
