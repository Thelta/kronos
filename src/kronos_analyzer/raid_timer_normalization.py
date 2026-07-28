from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import combinations, product
import re
from typing import Iterable, Sequence

from .raid import RaidResult
from .session_aggregator import SceneObservation, parse_raid_timer_ms


_STRICT_TOKEN_RE = re.compile(r"(?<!\d)(\d{2}:\d{2}\.\d{3})(?!\d)")
_PARTIAL_TOKEN_RE = re.compile(r"(?<!\d)([A-Za-z]?\d{0,2}:\d{2}[.,]\d{3})(?!\d)")


@dataclass(frozen=True)
class TimerResolutionRecord:
    frame_index: int
    video_time_ms: int
    raw_ocr_text: str | None
    raw_ocr_confidence: float | None
    raw_token_text: str | None
    raw_timer_ms: int | None
    candidate_source: str
    validation_status: str
    resolved_timer_text: str | None
    resolved_timer_ms: int | None
    resolution_method: str
    anchor_before_frame_index: int | None
    anchor_after_frame_index: int | None
    reset_status: str
    attempt_index: int | None = None
    team_index: int | None = None


@dataclass(frozen=True)
class TimerNormalizationResult:
    observations: tuple[SceneObservation, ...]
    records: tuple[TimerResolutionRecord, ...]
    confirmed_reset_frames: frozenset[int]


@dataclass(frozen=True)
class _Candidate:
    observation_index: int
    epoch: int
    frame_index: int
    video_time_ms: int
    raw_ocr_text: str | None
    raw_ocr_confidence: float | None
    raw_token_text: str | None
    raw_timer_ms: int | None
    source: str
    initial_status: str


def format_raid_timer_ms(value: int) -> str:
    if value < 0:
        raise ValueError("Raid timer milliseconds must be nonnegative")
    minutes, remainder = divmod(value, 60_000)
    seconds, millis = divmod(remainder, 1000)
    return f"{minutes:02d}:{seconds:02d}.{millis:03d}"


def resolve_raid_timers(
    observations: Iterable[SceneObservation],
    *,
    timer_max_ms: int,
    reset_min_increase_ms: int = 3_000,
    reset_confirmation_ticks: int = 3,
    reset_start_tolerance_ms: int = 15_000,
    countdown_jitter_ms: int = 250,
    max_countdown_rate: float = 2.0,
    repair_max_edits: int = 2,
) -> TimerNormalizationResult:
    ordered = tuple(sorted(observations, key=lambda item: item.frame_index))
    if timer_max_ms <= 0:
        raise ValueError("timer_max_ms must be positive")
    candidates = _collect_candidates(ordered, timer_max_ms)
    confirmed, rejected, epoch_anchors = _confirmed_resets(
        candidates,
        timer_max_ms=timer_max_ms,
        min_increase_ms=reset_min_increase_ms,
        confirmation_ticks=reset_confirmation_ticks,
        start_tolerance_ms=reset_start_tolerance_ms,
        jitter_ms=countdown_jitter_ms,
        max_countdown_rate=max_countdown_rate,
    )
    records_by_observation: dict[int, TimerResolutionRecord] = {}
    by_segment: list[list[_Candidate]] = []
    current: list[_Candidate] = []
    previous_epoch: int | None = None
    for candidate in candidates:
        if (
            current
            and (candidate.epoch != previous_epoch or candidate.frame_index in confirmed)
        ):
            by_segment.append(current)
            current = []
        current.append(candidate)
        previous_epoch = candidate.epoch
    if current:
        by_segment.append(current)

    for segment in by_segment:
        _resolve_segment(
            segment,
            records_by_observation,
            timer_max_ms=timer_max_ms,
            jitter_ms=countdown_jitter_ms,
            max_countdown_rate=max_countdown_rate,
            repair_max_edits=repair_max_edits,
            confirmed=confirmed,
            rejected=rejected,
            epoch_anchors=epoch_anchors,
        )

    normalized: list[SceneObservation] = []
    records: list[TimerResolutionRecord] = []
    for index, observation in enumerate(ordered):
        record = records_by_observation.get(index)
        if record is None or observation.raid is None:
            normalized.append(observation)
            continue
        timer_text = record.resolved_timer_text or ""
        normalized.append(
            replace(
                observation,
                raid=replace(observation.raid, timer=timer_text),
                timer_validation_status=record.validation_status,
                timer_resolution_method=record.resolution_method,
                timer_reset_status=record.reset_status,
            )
        )
        records.append(record)
    return TimerNormalizationResult(tuple(normalized), tuple(records), frozenset(confirmed))


def _collect_candidates(
    observations: Sequence[SceneObservation], timer_max_ms: int
) -> list[_Candidate]:
    result: list[_Candidate] = []
    epoch = 0
    boundary_pending = False
    saw_raid = False
    for index, observation in enumerate(observations):
        if observation.scene == "result":
            if saw_raid:
                boundary_pending = True
            continue
        if observation.scene == "character_select":
            if saw_raid:
                boundary_pending = True
            continue
        if observation.scene != "raid" or observation.raid is None:
            continue
        if boundary_pending:
            epoch += 1
            boundary_pending = False
        saw_raid = True
        raw_text, token, source, confidence = _timer_candidate(observation)
        parsed = parse_raid_timer_ms(token or "")
        if not token:
            status = "missing"
        elif parsed is None:
            status = "grammar_invalid"
        elif parsed > timer_max_ms:
            status = "out_of_range"
        else:
            status = "valid"
        result.append(
            _Candidate(
                observation_index=index,
                epoch=epoch,
                frame_index=observation.frame_index,
                video_time_ms=observation.video_time_ms,
                raw_ocr_text=raw_text,
                raw_ocr_confidence=confidence,
                raw_token_text=token,
                raw_timer_ms=parsed,
                source=source,
                initial_status=status,
            )
        )
    return result


def _timer_candidate(
    observation: SceneObservation,
) -> tuple[str | None, str | None, str, float | None]:
    evidence = (observation.raid_field_evidence or {}).get("timer")
    if evidence is not None:
        for source, candidate in (("primary", evidence.primary), ("fallback", evidence.fallback)):
            if candidate is None:
                continue
            line_text = _first_line_text(candidate.lines)
            value = candidate.value if isinstance(candidate.value, str) else None
            raw = line_text or value
            token = _strict_or_partial_token(value or "") or _strict_or_partial_token(raw or "")
            if value or raw:
                return raw, token, source, candidate.confidence
    plausible = [line for line in observation.ocr_lines if _strict_or_partial_token(getattr(line, "text", ""))]
    if plausible:
        plausible.sort(key=_line_position_key)
        line = plausible[0]
        text = str(getattr(line, "text", ""))
        return text, _strict_or_partial_token(text), "ocr_line", getattr(line, "score", None)
    if observation.ocr_evidence_available:
        return None, None, "missing", None
    timer = observation.raid.timer if observation.raid is not None else ""
    return (
        timer or None,
        _strict_or_partial_token(timer),
        "legacy" if timer else "missing",
        None,
    )


def _strict_or_partial_token(text: str) -> str | None:
    strict = _STRICT_TOKEN_RE.search(text)
    if strict:
        return strict.group(1)
    partial = _PARTIAL_TOKEN_RE.search(text)
    return partial.group(1) if partial else None


def _first_line_text(lines: tuple[dict[str, object], ...]) -> str | None:
    for line in lines:
        value = line.get("text")
        if isinstance(value, str) and value:
            return value
    return None


def _line_position_key(line: object) -> tuple[float, float]:
    box = getattr(line, "box", None) or []
    ys = [float(point[1]) for point in box if isinstance(point, (list, tuple)) and len(point) >= 2]
    xs = [float(point[0]) for point in box if isinstance(point, (list, tuple)) and len(point) >= 2]
    return (min(ys) if ys else float("inf"), min(xs) if xs else float("inf"))


def _confirmed_resets(
    candidates: Sequence[_Candidate],
    *,
    timer_max_ms: int,
    min_increase_ms: int,
    confirmation_ticks: int,
    start_tolerance_ms: int,
    jitter_ms: int,
    max_countdown_rate: float,
) -> tuple[set[int], set[int], dict[int, int]]:
    confirmed: set[int] = set()
    rejected: set[int] = set()
    epoch_anchors: dict[int, int] = {}
    by_epoch: dict[int, list[_Candidate]] = {}
    for candidate in candidates:
        by_epoch.setdefault(candidate.epoch, []).append(candidate)
    for epoch_candidates in by_epoch.values():
        fresh = [item for item in epoch_candidates if item.initial_status == "valid"]
        epoch = epoch_candidates[0].epoch
        if epoch > 0:
            for position in range(len(fresh)):
                run = fresh[position : position + confirmation_ticks]
                if (
                    len(run) == confirmation_ticks
                    and run[0].raw_timer_ms is not None
                    and run[0].raw_timer_ms >= timer_max_ms - start_tolerance_ms
                    and all(
                        _plausible_pair(left, right, jitter_ms, max_countdown_rate)
                        for left, right in zip(run, run[1:])
                    )
                ):
                    epoch_anchors[epoch] = run[0].frame_index
                    fresh = fresh[position:]
                    break
        previous: _Candidate | None = None
        for position, candidate in enumerate(fresh):
            if previous is None or candidate.raw_timer_ms is None or previous.raw_timer_ms is None:
                previous = candidate
                continue
            increase = candidate.raw_timer_ms - previous.raw_timer_ms
            if increase < min_increase_ms:
                if candidate.raw_timer_ms <= previous.raw_timer_ms:
                    previous = candidate
                continue
            run = fresh[position : position + confirmation_ticks]
            valid_run = (
                len(run) == confirmation_ticks
                and candidate.raw_timer_ms >= timer_max_ms - start_tolerance_ms
                and all(
                    _plausible_pair(left, right, jitter_ms, max_countdown_rate)
                    for left, right in zip(run, run[1:])
                )
            )
            if valid_run:
                confirmed.add(candidate.frame_index)
                previous = run[-1]
            else:
                rejected.add(candidate.frame_index)
    return confirmed, rejected, epoch_anchors


def _plausible_pair(
    left: _Candidate, right: _Candidate, jitter_ms: int, max_countdown_rate: float
) -> bool:
    if left.raw_timer_ms is None or right.raw_timer_ms is None:
        return False
    drop = left.raw_timer_ms - right.raw_timer_ms
    return 0 <= drop <= int(
        (right.video_time_ms - left.video_time_ms) * max_countdown_rate
    ) + jitter_ms


def _resolve_segment(
    segment: Sequence[_Candidate],
    target: dict[int, TimerResolutionRecord],
    *,
    timer_max_ms: int,
    jitter_ms: int,
    max_countdown_rate: float,
    repair_max_edits: int,
    confirmed: set[int],
    rejected: set[int],
    epoch_anchors: dict[int, int],
) -> None:
    accepted: dict[int, int] = {}
    previous_position: int | None = None
    epoch_anchor_frame = epoch_anchors.get(segment[0].epoch)
    for position, candidate in enumerate(segment):
        if epoch_anchor_frame is not None and candidate.frame_index < epoch_anchor_frame:
            continue
        if candidate.initial_status != "valid" or candidate.raw_timer_ms is None:
            continue
        if previous_position is None:
            accepted[position] = candidate.raw_timer_ms
            previous_position = position
            continue
        previous = segment[previous_position]
        previous_ms = accepted[previous_position]
        drop = previous_ms - candidate.raw_timer_ms
        allowed = int(
            (candidate.video_time_ms - previous.video_time_ms) * max_countdown_rate
        ) + jitter_ms
        if 0 <= drop <= allowed:
            accepted[position] = candidate.raw_timer_ms
            previous_position = position

    accepted_positions = sorted(accepted)
    for position, candidate in enumerate(segment):
        before_position = next((item for item in reversed(accepted_positions) if item < position), None)
        after_position = next((item for item in accepted_positions if item > position), None)
        before_epoch_start = (
            epoch_anchor_frame is not None and candidate.frame_index < epoch_anchor_frame
        )
        if before_epoch_start:
            status = "pre_start"
            resolved_ms = None
            method = "pre_start_unresolved"
        elif position in accepted:
            resolved_ms = accepted[position]
            method = "observed_fallback" if candidate.source == "fallback" else "observed_primary"
            status = "valid"
        else:
            status = candidate.initial_status
            if candidate.initial_status == "valid" and before_position is not None:
                before_ms = accepted[before_position]
                status = "increased" if candidate.raw_timer_ms is not None and candidate.raw_timer_ms > before_ms else "decreased_too_fast"
            resolved_ms = _repair_candidate(
                candidate,
                segment,
                accepted,
                before_position,
                after_position,
                timer_max_ms=timer_max_ms,
                jitter_ms=jitter_ms,
                max_countdown_rate=max_countdown_rate,
                repair_max_edits=repair_max_edits,
            )
            if resolved_ms is not None:
                method = "repaired_ocr"
            elif before_position is not None:
                resolved_ms = accepted[before_position]
                method = "held_previous"
            else:
                method = "pre_start_unresolved"
        target[candidate.observation_index] = TimerResolutionRecord(
            frame_index=candidate.frame_index,
            video_time_ms=candidate.video_time_ms,
            raw_ocr_text=candidate.raw_ocr_text,
            raw_ocr_confidence=candidate.raw_ocr_confidence,
            raw_token_text=candidate.raw_token_text,
            raw_timer_ms=candidate.raw_timer_ms,
            candidate_source=candidate.source,
            validation_status=status,
            resolved_timer_text=format_raid_timer_ms(resolved_ms) if resolved_ms is not None else None,
            resolved_timer_ms=resolved_ms,
            resolution_method=method,
            anchor_before_frame_index=segment[before_position].frame_index if before_position is not None else None,
            anchor_after_frame_index=segment[after_position].frame_index if after_position is not None else None,
            reset_status=(
                "confirmed_start" if candidate.frame_index in confirmed
                else "scene_start" if candidate.frame_index == epoch_anchor_frame
                else "rejected" if candidate.frame_index in rejected
                else "none"
            ),
        )


def _repair_candidate(
    candidate: _Candidate,
    segment: Sequence[_Candidate],
    accepted: dict[int, int],
    before_position: int | None,
    after_position: int | None,
    *,
    timer_max_ms: int,
    jitter_ms: int,
    max_countdown_rate: float,
    repair_max_edits: int,
) -> int | None:
    raw = candidate.raw_token_text or candidate.raw_ocr_text
    if not raw:
        return None
    lower = 0
    upper = timer_max_ms
    expected: float | None = None
    if before_position is not None:
        before = segment[before_position]
        before_ms = accepted[before_position]
        elapsed = candidate.video_time_ms - before.video_time_ms
        lower = max(lower, before_ms - int(elapsed * max_countdown_rate) - jitter_ms)
        upper = min(upper, before_ms)
        expected = float(max(lower, before_ms - elapsed))
    if after_position is not None:
        after = segment[after_position]
        after_ms = accepted[after_position]
        elapsed = after.video_time_ms - candidate.video_time_ms
        lower = max(lower, after_ms)
        upper = min(upper, after_ms + int(elapsed * max_countdown_rate) + jitter_ms)
        if before_position is not None:
            before = segment[before_position]
            span = after.video_time_ms - before.video_time_ms
            fraction = 0.0 if span <= 0 else (candidate.video_time_ms - before.video_time_ms) / span
            expected = accepted[before_position] + (after_ms - accepted[before_position]) * fraction
        elif expected is None:
            expected = float(min(upper, after_ms + elapsed))
    if lower > upper:
        return None
    expected = expected if expected is not None else float((lower + upper) // 2)
    scored: list[tuple[int, float, int]] = []
    for text, edits in _valid_timer_strings_near(
        raw, timer_max_ms=timer_max_ms, max_edits=repair_max_edits
    ):
        value = parse_raid_timer_ms(text)
        if value is not None and lower <= value <= upper:
            scored.append((edits, abs(value - expected), value))
    return min(scored)[2] if scored else None


def _valid_timer_strings_near(
    raw: str, *, timer_max_ms: int, max_edits: int
) -> Iterable[tuple[str, int]]:
    """Enumerate a fixed edit-radius around raw, then apply the timer grammar."""
    if max_edits > 2:
        raise ValueError("Timer repair supports an edit radius of at most two")
    alphabet = "0123456789:."
    bases: set[tuple[str, int]] = set()
    length_delta = len(raw) - 9
    if length_delta == 0:
        bases.add((raw, 0))
        if max_edits >= 2:
            # A delete+insert can repair a one-character shift while retaining
            # the same total length.
            for delete_at in range(len(raw)):
                shortened = raw[:delete_at] + raw[delete_at + 1 :]
                for insert_at in range(10):
                    for character in alphabet:
                        bases.add((shortened[:insert_at] + character + shortened[insert_at:], 2))
    elif length_delta == 1 and max_edits >= 1:
        for delete_at in range(len(raw)):
            bases.add((raw[:delete_at] + raw[delete_at + 1 :], 1))
    elif length_delta == -1 and max_edits >= 1:
        for insert_at in range(9):
            for character in alphabet:
                bases.add((raw[:insert_at] + character + raw[insert_at:], 1))
    elif length_delta == 2 and max_edits >= 2:
        for first, second in combinations(range(len(raw)), 2):
            bases.add(("".join(char for index, char in enumerate(raw) if index not in {first, second}), 2))
    elif length_delta == -2 and max_edits >= 2:
        for first in range(8):
            for second in range(first, 9):
                for left_char in alphabet:
                    for right_char in alphabet:
                        once = raw[:first] + left_char + raw[first:]
                        bases.add((once[:second] + right_char + once[second:], 2))

    max_minutes = timer_max_ms // 60_000
    domains: tuple[tuple[str, ...], ...] = (
        tuple(str(value) for value in range(max_minutes // 10 + 1)),
        tuple(str(value) for value in range(10)),
        (":",),
        tuple(str(value) for value in range(6)),
        tuple(str(value) for value in range(10)),
        (".",),
        tuple(str(value) for value in range(10)),
        tuple(str(value) for value in range(10)),
        tuple(str(value) for value in range(10)),
    )
    candidates: set[str] = set()
    for base, base_cost in bases:
        remaining = max_edits - base_cost
        candidates.add(base)
        for count in range(1, remaining + 1):
            for positions in combinations(range(9), count):
                for replacements in product(*(domains[position] for position in positions)):
                    value = list(base)
                    for position, character in zip(positions, replacements):
                        value[position] = character
                    candidates.add("".join(value))
    for text in candidates:
        if any(text[position] not in domains[position] for position in range(9)):
            continue
        parsed = parse_raid_timer_ms(text)
        if parsed is None or parsed > timer_max_ms:
            continue
        edits = _levenshtein(raw, text)
        if edits <= max_edits:
            yield text, edits


def _levenshtein(left: str, right: str) -> int:
    previous = list(range(len(right) + 1))
    for row, left_char in enumerate(left, 1):
        current = [row]
        for column, right_char in enumerate(right, 1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[column] + 1,
                    previous[column - 1] + (left_char != right_char),
                )
            )
        previous = current
    return previous[-1]


__all__ = [
    "TimerNormalizationResult",
    "TimerResolutionRecord",
    "format_raid_timer_ms",
    "resolve_raid_timers",
]
