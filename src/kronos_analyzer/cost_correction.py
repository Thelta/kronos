"""Gauge-first, team-local cost timeline correction.

Raw gauge and badge values remain available on every result.  This module only
selects a downstream value and marks whether adjacent values are safe evidence
for skill-use inference; it never rewrites source observations.
"""
from __future__ import annotations

from dataclasses import dataclass
from importlib.resources import files
import json
import math
from typing import Any, Iterable, Literal, Mapping, Sequence

from .cost_gauge_capacity import GaugeSample, bar_from_gauge_diagnostics, refit_team_gauge


CostSource = Literal["gauge", "temporal_repair", "badge_fallback", "unresolved"]


@dataclass(frozen=True, slots=True)
class CostObservation:
    frame_index: int
    video_time_ms: int
    battle_time_ms: int | None
    gauge_value: float | None
    badge_value: float | None
    badge_reliable: bool = False
    gauge_reliable: bool = True
    gauge_capacity: float | None = None


@dataclass(frozen=True, slots=True)
class RosterCostContext:
    canonical_sids: tuple[str, ...] = ()
    complete: bool = False
    skill_levels_by_sid: Mapping[str, int] | None = None


@dataclass(frozen=True, slots=True)
class CostCorrectionRules:
    schema_version: int
    policy_version: str
    capacity: float
    badge_maximum: float
    minimum_value: float
    value_tolerance: float
    maximum_repair_span_ms: int
    maximum_source_gap_ms: int
    maximum_passive_regen_per_second: float
    opening_window_ms: int
    maximum_opening_grant: float
    maximum_conditional_recovery: float
    maximum_stack_recovery: float
    negative_cost_sids: frozenset[str]
    opening_grant_sids: frozenset[str]
    opening_grants_by_sid: Mapping[str, float]
    conditional_recovery_sids: frozenset[str]
    stack_recovery_sids: frozenset[str]


@dataclass(frozen=True, slots=True)
class ResolvedCostPoint:
    frame_index: int
    video_time_ms: int
    battle_time_ms: int | None
    raw_gauge_value: float | None
    raw_badge_value: float | None
    value: float | None
    source: CostSource
    reason: str
    safe_for_inference: bool


def load_cost_correction_rules() -> CostCorrectionRules:
    payload = json.loads(files("kronos_analyzer").joinpath(
        "data/cost_correction_rules.json"
    ).read_text(encoding="utf-8"))
    mechanics = payload["mechanics"]
    return CostCorrectionRules(
        schema_version=int(payload["schema_version"]),
        policy_version=str(payload["policy_version"]),
        capacity=float(payload["capacity"]),
        badge_maximum=float(payload["badge_maximum"]),
        minimum_value=float(payload["minimum_value"]),
        value_tolerance=float(payload["value_tolerance"]),
        maximum_repair_span_ms=int(payload["maximum_repair_span_ms"]),
        maximum_source_gap_ms=int(payload["maximum_source_gap_ms"]),
        maximum_passive_regen_per_second=float(payload["maximum_passive_regen_per_second"]),
        opening_window_ms=int(payload["opening_window_ms"]),
        maximum_opening_grant=float(payload["maximum_opening_grant"]),
        maximum_conditional_recovery=float(payload["maximum_conditional_recovery"]),
        maximum_stack_recovery=float(payload["maximum_stack_recovery"]),
        negative_cost_sids=frozenset(mechanics["negative_cost_overload"]["student_ids"]),
        opening_grant_sids=frozenset(mechanics["opening_cost_grant"]["student_ids"]),
        opening_grants_by_sid={
            str(sid): float(value)
            for sid, value in mechanics["opening_cost_grant"]["maximum_by_student_id"].items()
        },
        conditional_recovery_sids=frozenset(mechanics["conditional_cost_recovery"]["student_ids"]),
        stack_recovery_sids=frozenset(mechanics["stack_ex_cost_recovery"]["student_ids"]),
    )


DEFAULT_COST_CORRECTION_RULES = load_cost_correction_rules()


def resolve_team_costs(
    observations: Iterable[CostObservation],
    *,
    roster: RosterCostContext | None = None,
    rules: CostCorrectionRules | None = None,
) -> tuple[ResolvedCostPoint, ...]:
    """Resolve one already-segmented team's cost observations.

    Gauge readings win.  Only an isolated, bounded gauge anomaly with valid
    gauge support on both sides is interpolated.  A badge value is considered
    only when its producer explicitly marked it reliable.
    """
    effective = rules or DEFAULT_COST_CORRECTION_RULES
    context = roster or RosterCostContext()
    ordered = sorted(observations, key=lambda item: (item.video_time_ms, item.frame_index))
    candidates: list[tuple[float | None, CostSource, str]] = []
    for item in ordered:
        gauge = _finite(item.gauge_value) if item.gauge_reliable else None
        if gauge is not None and _in_range(
            gauge, effective, context, maximum=item.gauge_capacity or effective.capacity,
        ):
            candidates.append((gauge, "gauge", "gauge_accepted"))
        elif gauge is None:
            candidates.append((None, "unresolved", "gauge_missing"))
        else:
            candidates.append((None, "unresolved", "gauge_out_of_range"))

    # Repair a short negative flash run bracketed by non-negative gauge
    # readings.  CostOverload can produce real negative values, so duration
    # and support on both sides matter: sustained negative runs are retained.
    index = 0
    while index < len(ordered):
        value, source, _ = candidates[index]
        raw = _finite(ordered[index].gauge_value)
        if not ordered[index].gauge_reliable or raw is None or raw >= effective.minimum_value:
            index += 1
            continue
        start = index
        while index + 1 < len(ordered):
            next_raw = _finite(ordered[index + 1].gauge_value)
            if not ordered[index + 1].gauge_reliable or next_raw is None or next_raw >= effective.minimum_value:
                break
            index += 1
        end = index
        left, right = start - 1, end + 1
        if left >= 0 and right < len(ordered):
            before, after = candidates[left], candidates[right]
            span = ordered[right].video_time_ms - ordered[left].video_time_ms
            battle_span = _battle_delta_ms(ordered[left], ordered[right])
            if (
                before[1] == after[1] == "gauge"
                and before[0] is not None and after[0] is not None
                and before[0] >= effective.minimum_value
                and after[0] >= effective.minimum_value
                and 0 < span <= effective.maximum_repair_span_ms
                and battle_span is not None and battle_span > 0
                and after[0] >= before[0] - effective.value_tolerance
                and _plausible_rise(before[0], after[0], battle_span, effective, context,
                                    ordered[right].battle_time_ms)
            ):
                for repaired_index in range(start, end + 1):
                    if _negative_possible(context, effective):
                        candidates[repaired_index] = (
                            None, "unresolved", "ambiguous_short_negative_gauge_run",
                        )
                    else:
                        ratio = ((ordered[repaired_index].video_time_ms - ordered[left].video_time_ms) / span)
                        repaired = before[0] + (after[0] - before[0]) * ratio
                        candidates[repaired_index] = (
                            repaired, "temporal_repair", "short_negative_gauge_flash",
                        )
        index += 1

    # Repair only the centre of a three-reading out-of-range gauge run.  This
    # does not flatten an accepted spend or refill.
    for index in range(1, len(ordered) - 1):
        raw = _finite(ordered[index].gauge_value)
        if candidates[index][0] is not None or raw is None or not ordered[index].gauge_reliable:
            continue
        if raw < effective.minimum_value and _negative_possible(context, effective):
            continue
        before, after = candidates[index - 1], candidates[index + 1]
        if before[1] != "gauge" or after[1] != "gauge":
            continue
        span = ordered[index + 1].video_time_ms - ordered[index - 1].video_time_ms
        battle_span = _battle_delta_ms(ordered[index - 1], ordered[index + 1])
        if span <= 0 or span > effective.maximum_repair_span_ms:
            continue
        before_value, after_value = before[0], after[0]
        assert before_value is not None and after_value is not None
        if (
            battle_span is None or battle_span <= 0
            or after_value < before_value - effective.value_tolerance
            or not _plausible_rise(
            before_value, after_value, battle_span, effective, context,
            ordered[index + 1].battle_time_ms,
        )):
            continue
        ratio = ((ordered[index].video_time_ms - ordered[index - 1].video_time_ms) / span)
        repaired = before_value + (after_value - before_value) * ratio
        candidates[index] = (repaired, "temporal_repair", "isolated_gauge_anomaly")

    # Repair a one-frame in-range spike, or a dip whose immediate recovery is
    # impossible through passive regeneration. Recovery-capable or incomplete
    # rosters make such a pattern ambiguous, so those points become barriers.
    recovery_possible = _recovery_possible(context, effective)
    for index in range(1, len(ordered) - 1):
        centre = candidates[index]
        before, after = candidates[index - 1], candidates[index + 1]
        if not all(value[1] == "gauge" and value[0] is not None for value in (before, centre, after)):
            continue
        span = ordered[index + 1].video_time_ms - ordered[index - 1].video_time_ms
        battle_span = _battle_delta_ms(ordered[index - 1], ordered[index + 1])
        if span <= 0 or span > effective.maximum_repair_span_ms:
            continue
        if battle_span is None or battle_span <= 0:
            continue
        before_value, centre_value, after_value = before[0], centre[0], after[0]
        assert before_value is not None and centre_value is not None and after_value is not None
        spike = centre_value - max(before_value, after_value) >= 0.75
        dip = min(before_value, after_value) - centre_value >= 0.75
        return_rise_plausible = _plausible_rise(
            centre_value, after_value,
            _battle_delta_ms(ordered[index], ordered[index + 1]) or 0,
            effective, context,
            ordered[index + 1].battle_time_ms,
        )
        if not spike and not (dip and not return_rise_plausible):
            continue
        if recovery_possible:
            candidates[index] = (None, "unresolved", "ambiguous_short_gauge_excursion")
        else:
            ratio = ((ordered[index].video_time_ms - ordered[index - 1].video_time_ms) / span)
            candidates[index] = (
                before_value + (after_value - before_value) * ratio,
                "temporal_repair", "isolated_gauge_spike" if spike else "impossible_short_gauge_dip",
            )

    # Badge is last, after every defensible gauge repair has been attempted.
    for index, item in enumerate(ordered):
        if candidates[index][0] is not None:
            continue
        badge = _finite(item.badge_value)
        if (
            item.badge_reliable and badge is not None
            and _in_range(badge, effective, context, maximum=effective.badge_maximum)
            and _badge_temporally_supported(ordered, index, badge, effective.maximum_repair_span_ms)
        ):
            candidates[index] = (badge, "badge_fallback", "reliable_badge_fallback")

    results: list[ResolvedCostPoint] = []
    conditional_recoveries_seen = 0
    for index, (item, candidate) in enumerate(zip(ordered, candidates)):
        value, source, reason = candidate
        safe = value is not None
        if safe and source == "badge_fallback":
            safe = bool(
                index and results[-1].source == "badge_fallback"
                and results[-1].value is not None
            )
            if not safe:
                reason = f"{reason};source_barrier"
        if safe and index:
            previous = results[-1]
            gap = item.video_time_ms - previous.video_time_ms
            battle_gap = _battle_delta_ms(ordered[index - 1], item)
            same_family = (
                previous.source == source
                or {previous.source, source} <= {"gauge", "temporal_repair"}
            )
            if not same_family:
                safe = False
                reason = f"{reason};source_barrier"
            elif previous.value is None or gap > effective.maximum_source_gap_ms:
                safe = False
                reason = f"{reason};after_gap"
            elif (
                ordered[index - 1].battle_time_ms is not None
                and item.battle_time_ms is not None
                and item.battle_time_ms < ordered[index - 1].battle_time_ms
            ):
                safe = False
                reason = f"{reason};battle_timer_reset"
            elif (
                battle_gap == 0
                and abs(value - previous.value) > effective.value_tolerance
            ):
                safe = False
                reason = f"{reason};battle_time_stationary"
            elif not _plausible_rise(
                previous.value, value,
                battle_gap if battle_gap is not None else gap,
                effective, context,
                item.battle_time_ms,
                conditional_recoveries_seen=conditional_recoveries_seen,
            ):
                # Keep the measured value for display/export, but prevent the
                # discontinuity from becoming a fabricated skill event.
                safe = False
                reason = f"{reason};unexplained_upward_jump"
            elif battle_gap is None:
                reason = f"{reason};battle_time_unknown"
            elif value > previous.value + (
                effective.maximum_passive_regen_per_second * battle_gap / 1000
                + effective.value_tolerance
            ) and set(context.canonical_sids) & effective.conditional_recovery_sids:
                conditional_recoveries_seen += 1
        results.append(ResolvedCostPoint(
            frame_index=item.frame_index,
            video_time_ms=item.video_time_ms,
            battle_time_ms=item.battle_time_ms,
            raw_gauge_value=_finite(item.gauge_value),
            raw_badge_value=_finite(item.badge_value),
            value=value,
            source=source,
            reason=reason,
            safe_for_inference=safe,
        ))
    return tuple(results)


def observations_from_scene_raids(raids: Sequence[Any]) -> tuple[CostObservation, ...]:
    """Adapt SceneObservation-like values without importing runtime-heavy code.

    The gauge value is refit to one capacity for the whole team (see
    ``cost_gauge_capacity``); the tracker's own value stays in the raw column.
    """
    staged: list[tuple[Any, int | None, bool, bool, float | None]] = []
    samples: list[GaugeSample] = []
    for item in raids:
        raid = getattr(item, "raid", None)
        if raid is None:
            continue
        diagnostics = getattr(item, "scene_diagnostics", None) or {}
        gauge_diagnostics = diagnostics.get("cost_gauge")
        gauge_reliable = (
            not isinstance(gauge_diagnostics, dict)
            or (gauge_diagnostics.get("accepted") is True and gauge_diagnostics.get("issue") is None)
        )
        gauge_capacity = (
            _finite(gauge_diagnostics.get("capacity"))
            if isinstance(gauge_diagnostics, dict)
            else None
        )
        fields = diagnostics.get("fields") if isinstance(diagnostics.get("fields"), list) else []
        cost_diagnostics = next((field for field in fields if field.get("name") == "cost"), {})
        classifier = cost_diagnostics.get("classifier") or {}
        anchor = cost_diagnostics.get("anchor") or {}
        badge_reliable = (
            cost_diagnostics.get("selected_source") == "classifier"
            and cost_diagnostics.get("issue") is None
            and classifier.get("accepted") is True
            and classifier.get("issue") is None
            and (_finite(classifier.get("magnitude_confidence")) or 0.0) >= 0.9
            and anchor.get("usable") is not False
        )
        timer_ms = _parse_timer_ms(getattr(raid, "timer", ""))
        staged.append((item, timer_ms, badge_reliable, gauge_reliable, gauge_capacity))
        badge = _finite(getattr(raid, "cost", None))
        samples.append(GaugeSample(
            raw=_finite(getattr(raid, "cost_gauge_raw", None)) if gauge_reliable else None,
            badge=None if badge is None else int(round(badge)),
            bar=bar_from_gauge_diagnostics(gauge_diagnostics) if gauge_reliable else None,
        ))
    refit = refit_team_gauge(samples)
    maximum_timer = max(
        (timer for _, timer, _, _, _ in staged if timer is not None), default=None,
    )
    result: list[CostObservation] = []
    for position, (item, timer_ms, badge_reliable, gauge_reliable, gauge_capacity) in enumerate(staged):
        raid = item.raid
        elapsed_ms = (
            maximum_timer - timer_ms
            if maximum_timer is not None and timer_ms is not None
            else None
        )
        gauge_value = getattr(raid, "cost_gauge_raw", None)
        if samples[position].bar is not None and refit.capacity is not None:
            gauge_value = refit.values[position]
            gauge_capacity = refit.capacity
        result.append(CostObservation(
            frame_index=int(item.frame_index),
            video_time_ms=int(item.video_time_ms),
            battle_time_ms=elapsed_ms,
            gauge_value=gauge_value,
            badge_value=getattr(raid, "cost", None),
            badge_reliable=badge_reliable,
            gauge_reliable=gauge_reliable,
            gauge_capacity=gauge_capacity,
        ))
    return tuple(result)


def resolve_scene_observation_costs(
    raids: Sequence[Any], *, roster: RosterCostContext | None = None,
    rules: CostCorrectionRules | None = None,
) -> tuple[ResolvedCostPoint, ...]:
    return resolve_team_costs(
        observations_from_scene_raids(raids), roster=roster, rules=rules,
    )


def _finite(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _in_range(
    value: float, rules: CostCorrectionRules, roster: RosterCostContext, *, maximum: float,
) -> bool:
    lower = -rules.capacity if _negative_possible(roster, rules) else rules.minimum_value
    return lower - rules.value_tolerance <= value <= maximum + rules.value_tolerance


def _negative_possible(roster: RosterCostContext, rules: CostCorrectionRules) -> bool:
    # An incomplete roster cannot prove that CostOverload is absent.
    return not roster.complete or bool(set(roster.canonical_sids) & rules.negative_cost_sids)


def _badge_temporally_supported(
    observations: Sequence[CostObservation], index: int, value: float, window_ms: int,
) -> bool:
    """Require a second accepted classifier reading; one badge frame is not evidence."""
    current = observations[index]
    return any(
        other_index != index
        and other.badge_reliable
        and _finite(other.badge_value) == value
        and abs(other.video_time_ms - current.video_time_ms) <= window_ms
        for other_index, other in enumerate(observations)
    )


def _plausible_rise(
    before: float, after: float, elapsed_ms: int,
    rules: CostCorrectionRules, roster: RosterCostContext,
    team_elapsed_ms: int | None,
    *, conditional_recoveries_seen: int = 0,
) -> bool:
    if after <= before + rules.value_tolerance:
        return True
    sids = set(roster.canonical_sids)
    allowed = rules.maximum_passive_regen_per_second * max(0, elapsed_ms) / 1000
    if (
        sids & rules.opening_grant_sids
        and team_elapsed_ms is not None
        and team_elapsed_ms <= rules.opening_window_ms
    ):
        # CH0355_02 is suppressed when another opening generator is present,
        # so overlapping eligibility uses the largest one, never their sum.
        allowed += max(
            (rules.opening_grants_by_sid[sid]
             for sid in sids if sid in rules.opening_grants_by_sid),
            default=0.0,
        )
    if sids & rules.conditional_recovery_sids and conditional_recoveries_seen < 3:
        allowed += rules.maximum_conditional_recovery
    if sids & rules.stack_recovery_sids:
        allowed += rules.maximum_stack_recovery
    # An incomplete roster may hide one known recovery mechanic, but it still
    # receives the largest configured finite event allowance rather than an
    # unlimited exemption. Unknown skill levels use the same upper bound.
    if not roster.complete:
        allowed += max(rules.maximum_opening_grant, rules.maximum_conditional_recovery,
                       rules.maximum_stack_recovery)
    return after - before <= allowed + rules.value_tolerance


def _recovery_possible(roster: RosterCostContext, rules: CostCorrectionRules) -> bool:
    if not roster.complete:
        return True
    sids = set(roster.canonical_sids)
    return bool(sids & (rules.conditional_recovery_sids | rules.stack_recovery_sids))


def _parse_timer_ms(text: str) -> int | None:
    try:
        minutes, rest = text.split(":", 1)
        seconds, millis = rest.split(".", 1)
        return int(minutes) * 60_000 + int(seconds) * 1_000 + int(millis[:3].ljust(3, "0"))
    except (AttributeError, ValueError):
        return None


def _battle_delta_ms(before: CostObservation, after: CostObservation) -> int | None:
    if before.battle_time_ms is None or after.battle_time_ms is None:
        return None
    delta = after.battle_time_ms - before.battle_time_ms
    return delta if delta >= 0 else None


__all__ = [
    "CostCorrectionRules", "CostObservation", "CostSource",
    "DEFAULT_COST_CORRECTION_RULES", "ResolvedCostPoint", "RosterCostContext",
    "load_cost_correction_rules", "observations_from_scene_raids",
    "resolve_scene_observation_costs", "resolve_team_costs",
]
