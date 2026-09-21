"""Change-first, pure-Python inference of raid skill-card uses.

Occupancies and deductions are evidence, not uses. Every transition survives in
our diagnostics; only a supported, unambiguous decision becomes a public use.
"""
from __future__ import annotations

from collections import Counter, defaultdict, deque
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
import statistics
from typing import Iterable, Literal, Mapping, Sequence

from .analysis_reader import load_video_analysis
from .config import RAID_SKILL_CONFIG
from .cost_correction import (
    ResolvedCostPoint, observations_from_scene_raids, resolve_scene_observation_costs,
)
from .phase_normalization import aggregate_observations
from .session_aggregator import SceneObservation, SessionSummary, parse_raid_timer_ms

SKILL_USE_ALGORITHM_VERSION = "change-first-v4-restored-v2-selection-attempts"


@dataclass(frozen=True, slots=True)
class SkillCardUseInferenceConfig:
    identity_confirmation_window_ms: int = 1_000
    identity_min_observations: int = 3
    cost_confirmation_window_ms: int = 800
    cost_min_value: int = -5
    cost_max_value: int = 11
    cost_min_observations: int = 2
    raised_group_gap_ms: int = 400
    position_only_proximity_ms: int = 1_000
    skill_recognition_fps: int = 5

    def __post_init__(self) -> None:
        for name in (
            "identity_confirmation_window_ms", "identity_min_observations",
            "cost_confirmation_window_ms", "cost_min_observations",
            "raised_group_gap_ms", "position_only_proximity_ms", "skill_recognition_fps",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.cost_min_value > self.cost_max_value:
            raise ValueError("cost_min_value must not exceed cost_max_value")

    def to_dict(self) -> dict[str, int | str]:
        return {**asdict(self), "algorithm_version": SKILL_USE_ALGORITHM_VERSION}


@dataclass(frozen=True, slots=True)
class SkillCardUse:
    attempt_index: int
    team_index: int
    frame_index: int
    video_time_ms: int
    raid_timer_text: str | None
    raid_timer_ms: int | None
    x_slot: int
    skill_card_id: str
    character_id: str | None
    cost_before: float | None
    cost_after: float | None
    inferred_use_cost: float | None
    evidence_start_frame_index: int
    evidence_start_video_time_ms: int
    evidence_end_frame_index: int
    evidence_end_video_time_ms: int
    raised_evidence: bool
    brightness_evidence: bool
    cost_evidence: bool
    evidence_status: str


@dataclass(frozen=True, slots=True)
class SkillCardUseInferenceResult:
    uses: tuple[SkillCardUse, ...]
    diagnostics: tuple[dict, ...]
    config: SkillCardUseInferenceConfig

    def to_dict(self) -> dict:
        return {
            "algorithm_version": SKILL_USE_ALGORITHM_VERSION,
            "config": self.config.to_dict(),
            "uses": [asdict(use) for use in self.uses],
            "teams": list(self.diagnostics),
        }


@dataclass(frozen=True, slots=True)
class _Identity:
    skill_card_id: str
    character_id: str | None = field(compare=False)


@dataclass(frozen=True, slots=True)
class _CostPoint:
    value: float
    frame_index: int
    video_time_ms: int
    evidence_start_frame_index: int
    evidence_start_video_time_ms: int
    continuity_run: int = 0


@dataclass(slots=True)
class _Occupancy:
    id: int
    slot: int
    identity: _Identity
    observations: list[SceneObservation] = field(default_factory=list)
    gaps: list[dict] = field(default_factory=list)
    raised: list[list[SceneObservation]] = field(default_factory=list)
    cancelled_raises: set[int] = field(default_factory=set)
    resting_after_raise: SceneObservation | None = None
    confirmed: SceneObservation | None = None

    @property
    def started(self) -> SceneObservation:
        return self.observations[0]


@dataclass(frozen=True, slots=True)
class _Transition:
    old: _Occupancy
    new: _Occupancy


@dataclass(frozen=True, slots=True)
class _Deduction:
    before: _CostPoint
    after: _CostPoint
    point_index: int
    source: str = "resolved"


def _key(item) -> tuple[int, int]:
    return item.video_time_ms, item.frame_index


def _stamp(item) -> dict:
    return {"frame_index": item.frame_index, "video_time_ms": item.video_time_ms}


def infer_video_skill_card_uses(
    path: str | Path, *, config: SkillCardUseInferenceConfig | None = None,
    resolved_costs_by_team: Mapping[tuple[int, int], Sequence[ResolvedCostPoint]] | None = None,
    cost_policy: Literal["corrected", "legacy_badge"] = "corrected",
    observations: Sequence[SceneObservation] | None = None,
    summaries: Sequence[SessionSummary] | None = None,
) -> tuple[SkillCardUse, ...]:
    """Compatibility API: return only supported uses, sorted by execution time."""
    return infer_video_skill_card_uses_detailed(
        path, config=config, resolved_costs_by_team=resolved_costs_by_team,
        cost_policy=cost_policy, observations=observations, summaries=summaries,
    ).uses


def infer_video_skill_card_uses_detailed(
    path: str | Path, *, config: SkillCardUseInferenceConfig | None = None,
    resolved_costs_by_team: Mapping[tuple[int, int], Sequence[ResolvedCostPoint]] | None = None,
    cost_policy: Literal["corrected", "legacy_badge"] = "corrected",
    observations: Sequence[SceneObservation] | None = None,
    summaries: Sequence[SessionSummary] | None = None,
) -> SkillCardUseInferenceResult:
    """Return uses and every transition decision without rewriting input evidence.

    Preloaded observations and summaries must be supplied together. Diagnostics
    contain occupancies (including gaps and all raised bursts), deductions, and
    transition decisions, scoped to each attempt/team.
    """
    effective = config or SkillCardUseInferenceConfig()
    if cost_policy not in {"corrected", "legacy_badge"}:
        raise ValueError(f"Unsupported cost policy: {cost_policy}")
    if resolved_costs_by_team is not None and cost_policy == "legacy_badge":
        raise ValueError("resolved_costs_by_team cannot be combined with legacy_badge")
    if (observations is None) != (summaries is None):
        raise ValueError("observations and summaries must be supplied together")
    if observations is None:
        loaded = load_video_analysis(path)
        effective = config or replace(effective, skill_recognition_fps=loaded.analysis_fps)
        observations = loaded.observations
        summaries = aggregate_observations(observations)
    assert summaries is not None
    raids = [item for item in observations if item.scene == "raid" and item.raid is not None]
    uses, diagnostics = [], []
    for summary in summaries:
        for team in summary.team_segments:
            team_raids = [item for item in raids
                          if team.started_at_frame_index <= item.frame_index <= team.ended_at_frame_index]
            result = _infer_team_detailed(
                team_raids, summary.attempt_index, team.segment_index, effective,
                resolved_costs=(resolved_costs_by_team or {}).get((summary.attempt_index, team.segment_index)),
                use_legacy_badge=cost_policy == "legacy_badge",
            )
            uses.extend(result.uses)
            for diagnostic in result.diagnostics:
                diagnostic.update(start_frame=team.started_at_frame_index, end_frame=team.ended_at_frame_index)
                diagnostics.append(diagnostic)
    return SkillCardUseInferenceResult(
        tuple(sorted(uses, key=lambda use: (*_key(use), use.x_slot))), tuple(diagnostics), effective,
    )


def _raised_slot(observation: SceneObservation) -> int | None:
    skills = [skill for skill in observation.raid.skills if skill.x_slot in (0, 1, 2)] if observation.raid else []
    heights = [skill.box_xyxy[3] - skill.box_xyxy[1] for skill in skills
               if skill.box_xyxy[3] > skill.box_xyxy[1]]
    if len(skills) < 2 or not heights:
        return None
    ordered = sorted(skills, key=lambda skill: skill.box_xyxy[1])
    # A previously selected card can still be moving down when the next rises.
    # Compare the highest card to the resting card, not to the moving runner-up.
    offset = (ordered[-1].box_xyxy[1] - ordered[0].box_xyxy[1]) / statistics.median(heights)
    return ordered[0].x_slot if offset >= RAID_SKILL_CONFIG.raised_card_top_offset_ratio else None


def _track_occupancies(
    raids: Sequence[SceneObservation], config: SkillCardUseInferenceConfig,
) -> tuple[list[_Occupancy], list[_Transition]]:
    occupancies, transitions = [], []
    current = {}
    windows = defaultdict(deque)
    for row in raids:
        detected = {skill.x_slot: skill for skill in row.raid.skills if skill.x_slot in (0, 1, 2)}
        raised_slot = _raised_slot(row)
        for slot in (0, 1, 2):
            skill = detected.get(slot)
            if skill is None or skill.empty_flag or not skill.skill_card_id:
                if slot in current:
                    reason = "missing" if skill is None else "empty" if skill.empty_flag else "unknown"
                    current[slot].gaps.append({**_stamp(row), "reason": reason})
                continue
            identity = _Identity(skill.skill_card_id, skill.character_id)
            old = current.get(slot)
            if old is None or identity != old.identity:
                occupancy = _Occupancy(len(occupancies), slot, identity)
                occupancies.append(occupancy)
                if old is not None:
                    transitions.append(_Transition(old, occupancy))
                current[slot] = occupancy
                windows[slot].clear()
            occupancy = current[slot]
            occupancy.observations.append(row)
            window = windows[slot]
            window.append(row.video_time_ms)
            while window and window[0] < row.video_time_ms - config.identity_confirmation_window_ms:
                window.popleft()
            if occupancy.confirmed is None and len(window) >= config.identity_min_observations:
                occupancy.confirmed = row
            if raised_slot == slot:
                if occupancy.raised and occupancy.resting_after_raise is not None:
                    # The same card was visibly retained at rest and selected
                    # again. Its earlier selection did not consume this card.
                    occupancy.cancelled_raises.add(len(occupancy.raised) - 1)
                if (not occupancy.raised or occupancy.resting_after_raise is not None
                        or row.video_time_ms - occupancy.raised[-1][-1].video_time_ms > config.raised_group_gap_ms):
                    occupancy.raised.append([])
                occupancy.raised[-1].append(row)
                occupancy.resting_after_raise = None
            elif occupancy.raised and _observed_at_rest(row, slot):
                occupancy.resting_after_raise = row
    return occupancies, transitions


def _observed_at_rest(row: SceneObservation, slot: int) -> bool:
    """Positive resting geometry, not merely failure to detect a raised card.

    Require three visible, nonempty cards and agreement with their median top.
    Missing/unknown geometry and a card moving below the baseline are not rest.
    """
    skills = [s for s in row.raid.skills
              if s.x_slot in (0, 1, 2) and not s.empty_flag and s.skill_card_id]
    if len({s.x_slot for s in skills}) != 3:
        return False
    height = statistics.median(s.box_xyxy[3] - s.box_xyxy[1] for s in skills)
    top = next(s.box_xyxy[1] for s in skills if s.x_slot == slot)
    return height > 0 and abs(top - statistics.median(s.box_xyxy[1] for s in skills)) < height * RAID_SKILL_CONFIG.raised_card_top_offset_ratio / 2


def _position_is_close(anchor, replacement, raids, config, row_indexes):
    interval = raids[row_indexes[_key(anchor)]:row_indexes[_key(replacement)] + 1]
    timers = [parse_raid_timer_ms(row.raid.timer or "") for row in interval]
    reliable = all(timer is not None and row.timer_validation_status in (None, "valid")
                   and row.timer_resolution_method != "held_previous"
                   for row, timer in zip(interval, timers))
    if reliable and all(a >= b for a, b in zip(timers, timers[1:])):
        return timers[0] - timers[-1] <= config.position_only_proximity_ms
    samples = sum(bool(row.raid.skills) for row in interval[1:])
    return samples > 0 and samples * 1000 <= config.position_only_proximity_ms * config.skill_recognition_fps


def _deduction_key(point):
    return point.evidence_start_video_time_ms, point.evidence_start_frame_index


def _compatible_burst(
    transition: _Transition, deduction: _Deduction, config: SkillCardUseInferenceConfig,
) -> list[SceneObservation] | None:
    # Movement must overlap the deduction's observed interval. An old canceled
    # selection cannot claim a later spend merely because its card is still held.
    # Geometry can first become recognizable one sample after the spend (e.g.
    # the outgoing animation); this tolerance is not a replacement deadline.
    for index in reversed(range(len(transition.old.raised))):
        if index in transition.old.cancelled_raises:
            continue
        burst = transition.old.raised[index]
        if _burst_overlaps_deduction(burst, deduction, config):
            return burst
    return None


def _disappeared_at_deduction(transition: _Transition, deduction: _Deduction, config) -> bool:
    """Localize a spend when the outgoing slot vanishes but raising was missed."""
    last = _key(transition.old.observations[-1])
    before = _deduction_key(deduction.before)
    after_ms = deduction.after.evidence_start_video_time_ms
    return any(
        gap["reason"] in {"missing", "empty"}
        and max(last, before) < (gap["video_time_ms"], gap["frame_index"])
        and gap["video_time_ms"] <= after_ms + 1000 / config.skill_recognition_fps
        for gap in transition.old.gaps
    )


def _badge_fallback_deductions(raids, resolved, config) -> list[_Deduction]:
    """Independent, reliable badge evidence at a gauge-to-badge source switch.

    Do not subtract badge values from fractional gauge values or cross unresolved
    costs. Both adjacent classifier readings must be reliable; the lower badge
    must repeat, and correction must explicitly identify a reliable fallback
    whose only inference barrier is the source switch. Other unsafe reasons stay
    barriers. The gauge corroborates the pre-spend integer reading.
    """
    observations = observations_from_scene_raids(raids)
    by_frame = {point.frame_index: point for point in resolved}
    result = []
    for index, (before, after) in enumerate(zip(observations, observations[1:]), 1):
        pre = by_frame.get(before.frame_index)
        post = by_frame.get(after.frame_index)
        if (pre is None or post is None or not pre.safe_for_inference
                or pre.source != "gauge" or post.source != "badge_fallback"
                or set(post.reason.split(";")) != {"reliable_badge_fallback", "source_barrier"}
                or not before.badge_reliable or not after.badge_reliable
                or before.badge_value is None or after.badge_value is None
                or pre.value is None or not 0 <= after.badge_value < before.badge_value
                or int(pre.value) != before.badge_value
                or after.video_time_ms - before.video_time_ms > 1000 / config.skill_recognition_fps + 1):
            continue
        # A reliable lower badge must persist, without crossing a missing,
        # rejected, changed, or unresolved observation during confirmation.
        support = 1
        for following in observations[index + 1:]:
            if following.video_time_ms - after.video_time_ms > config.cost_confirmation_window_ms:
                break
            corrected = by_frame.get(following.frame_index)
            if (not following.badge_reliable or following.badge_value != after.badge_value
                    or corrected is None or corrected.value is None):
                break
            support += 1
            if support >= max(2, config.cost_min_observations):
                break
        if support < max(2, config.cost_min_observations):
            continue
        run = -index
        first = _CostPoint(float(before.badge_value), before.frame_index, before.video_time_ms,
                           before.frame_index, before.video_time_ms, run)
        last = _CostPoint(float(after.badge_value), after.frame_index, after.video_time_ms,
                          after.frame_index, after.video_time_ms, run)
        result.append(_Deduction(first, last, index, "reliable_badge"))
    return result


def _burst_overlaps_deduction(burst, deduction, config):
    return (burst[0].video_time_ms <= deduction.after.evidence_start_video_time_ms + 1000 / config.skill_recognition_fps
            and _key(burst[-1]) >= _deduction_key(deduction.before))


def _infer_team(
    raids: Sequence[SceneObservation], attempt_index: int, team_index: int,
    config: SkillCardUseInferenceConfig, resolved_costs: Sequence[ResolvedCostPoint] | None = None,
    use_legacy_badge: bool = False,
) -> list[SkillCardUse]:
    return list(_infer_team_detailed(
        raids, attempt_index, team_index, config, resolved_costs, use_legacy_badge,
    ).uses)


def _infer_team_detailed(
    raids: Sequence[SceneObservation], attempt_index: int, team_index: int,
    config: SkillCardUseInferenceConfig, resolved_costs: Sequence[ResolvedCostPoint] | None = None,
    use_legacy_badge: bool = False,
) -> SkillCardUseInferenceResult:
    raids = sorted((row for row in raids if row.raid is not None), key=_key)
    if not raids:
        return SkillCardUseInferenceResult((), (), config)
    occupancies, transitions = _track_occupancies(raids, config)
    resolved = (() if use_legacy_badge else tuple(resolved_costs) if resolved_costs is not None
                else resolve_scene_observation_costs(raids))
    points = _reconcile_costs(raids, config, resolved_costs=resolved, use_legacy_badge=use_legacy_badge)
    deductions = [_Deduction(before, after, index)
                  for index, (before, after) in enumerate(zip(points, points[1:]), 1)
                  if before.continuity_run == after.continuity_run and before.value - after.value >= .75]
    if not use_legacy_badge:
        deductions.extend(_badge_fallback_deductions(raids, resolved, config))
    deductions.sort(key=lambda deduction: _deduction_key(deduction.after))
    incoming_occupancies = {transition.new.id for transition in transitions}
    by_key = {_key(row): row for row in raids}
    row_indexes = {_key(row): index for index, row in enumerate(raids)}
    owners = defaultdict(list)
    candidates_by_transition = defaultdict(list)
    deduction_details = []
    for deduction_id, deduction in enumerate(deductions):
        candidates, preferred, disappeared, cancelled = [], [], [], []
        for index, transition in enumerate(transitions):
            if not (_key(transition.old.started) <= _deduction_key(deduction.before)
                    and _key(transition.old.started) < _deduction_key(deduction.after) <= _key(transition.new.started)):
                continue
            candidates_by_transition[index].append(deduction_id)
            burst = _compatible_burst(transition, deduction, config)
            if burst is None and any(
                _burst_overlaps_deduction(transition.old.raised[i], deduction, config)
                for i in transition.old.cancelled_raises
            ):
                # Do not re-admit an excluded selection through cost-only
                # matching merely because its card changes much later.
                cancelled.append(index)
                continue
            # A short replacement needs independent position AND cost support.
            outgoing_supported = (transition.old.confirmed is not None
                                  or transition.old.id not in incoming_occupancies)
            if ((transition.new.confirmed is not None or burst is not None)
                    and (outgoing_supported or burst is not None)):
                candidates.append(index)
                if burst is not None:
                    preferred.append(index)
                elif _disappeared_at_deduction(transition, deduction, config):
                    disappeared.append(index)
        eligible = preferred or disappeared or candidates
        owner = eligible[0] if len(eligible) == 1 else None
        if owner is not None:
            owners[owner].append(deduction_id)
        deduction_details.append({
            "id": deduction_id, "before": asdict(deduction.before), "after": asdict(deduction.after),
            "source": deduction.source,
            "candidate_transition_ids": candidates, "position_supported_transition_ids": preferred,
            "disappearance_supported_transition_ids": disappeared,
            "cancelled_selection_transition_ids": cancelled,
            "assigned_transition_id": owner,
            "reason": "unique_position_match" if owner is not None and preferred else
                      "unique_disappearance_match" if owner is not None and disappeared else
                      "unique_temporal_match" if owner is not None else
                      "ambiguous_ownership" if eligible else "no_supported_transition",
        })
    uses, decisions = [], []
    for index, transition in enumerate(transitions):
        old, new = transition.old, transition.new
        assigned = owners[index]
        # Disjoint deductions within one occupancy do not establish which spend
        # consumed it. Only consecutive uniquely-owned decreases may be grouped.
        consecutive = all(deductions[b].point_index == deductions[a].point_index + 1
                          and deductions[a].source == deductions[b].source
                          and deductions[a].after.continuity_run == deductions[b].before.continuity_run
                          for a, b in zip(assigned, assigned[1:]))
        if not consecutive:
            for deduction_id in assigned:
                deduction_details[deduction_id].update(assigned_transition_id=None, reason="multiple_separate_deductions")
            assigned = []
        selected_burst = old.raised[-1] if old.raised else None
        position_close = bool(selected_burst and _position_is_close(selected_burst[-1], new.started, raids, config, row_indexes))
        cost_supported = bool(assigned)
        if cost_supported:
            selected_burst = _compatible_burst(transition, deductions[assigned[0]], config)
        position_supported = bool(selected_burst) if cost_supported else position_close
        outgoing_supported = old.confirmed is not None or old.id not in incoming_occupancies
        supported = ((cost_supported and (outgoing_supported or position_supported))
                     or (position_close and new.confirmed is not None and outgoing_supported))
        decision = {
            "id": index, "x_slot": old.slot, "outgoing_occupancy_id": old.id,
            "incoming_occupancy_id": new.id, "outgoing_card_id": old.identity.skill_card_id,
            "incoming_card_id": new.identity.skill_card_id,
            "last_outgoing_observation": _stamp(old.observations[-1]),
            "replacement_onset": _stamp(new.started),
            "replacement_confirmation": _stamp(new.confirmed) if new.confirmed else None,
            "candidate_deduction_ids": candidates_by_transition[index], "deduction_ids": assigned,
            "status": "confirmed" if supported else "ambiguous" if candidates_by_transition[index] else "unsupported",
            "reason": "cost_and_position" if cost_supported and position_supported else
                      "cost_only" if cost_supported else "position_only" if supported else
                      "multiple_separate_deductions" if not consecutive else
                      "outgoing_identity_unconfirmed" if not outgoing_supported else
                      "replacement_unconfirmed" if new.confirmed is None else
                      "ambiguous_cost_ownership" if candidates_by_transition[index] else
                      "position_too_distant" if old.raised else "no_use_evidence",
            "selection_start": _stamp(selected_burst[0]) if selected_burst else None,
            "outgoing_identity_confirmed": old.confirmed is not None,
            "disappearance_evidence": any(
                _disappeared_at_deduction(transition, deductions[deduction_id], config)
                for deduction_id in assigned
            ),
            "timing_method": None, "execution_interval": None, "use": None,
        }
        if supported:
            before = after = inferred = None
            if cost_supported:
                first, last = deductions[assigned[0]], deductions[assigned[-1]]
                anchor = by_key[_deduction_key(first.after)]
                before, after = first.before.value, last.after.value
                inferred = round(before - after, 2)
                lower = {"frame_index": first.before.evidence_start_frame_index,
                         "video_time_ms": first.before.evidence_start_video_time_ms}
                upper = _stamp(anchor)
                timing_method = "cost_deduction"
            else:
                anchor = selected_burst[-1]
                lower, upper = _stamp(anchor), _stamp(new.started)
                timing_method = "position_estimate"
            evidence_start = selected_burst[0] if selected_burst else anchor
            evidence_start_key = min(_key(evidence_start), (lower["video_time_ms"], lower["frame_index"]))
            end = new.confirmed or new.started
            timer = anchor.raid.timer or None
            use = SkillCardUse(
                attempt_index, team_index, anchor.frame_index, anchor.video_time_ms,
                timer, parse_raid_timer_ms(timer or ""), old.slot, old.identity.skill_card_id,
                old.identity.character_id, before, after, inferred,
                evidence_start_key[1], evidence_start_key[0],
                end.frame_index, end.video_time_ms, position_supported,
                bool(selected_burst and any(row.raid.brightness_darkened_triggered for row in selected_burst)),
                cost_supported, "confirmed",
            )
            uses.append(use)
            decision.update(timing_method=timing_method, execution_interval={"start": lower, "end": upper}, use=asdict(use))
        decisions.append(decision)
    diagnostic = {
        "attempt_index": attempt_index, "team_index": team_index,
        "occupancies": [{
            "id": occupancy.id, "x_slot": occupancy.slot, **asdict(occupancy.identity),
            "observations": [_stamp(row) for row in occupancy.observations],
            "confirmation": _stamp(occupancy.confirmed) if occupancy.confirmed else None,
            "gaps": occupancy.gaps,
            "raised_bursts": [[_stamp(row) for row in burst] for burst in occupancy.raised],
            "cancelled_raise_indices": sorted(occupancy.cancelled_raises),
        } for occupancy in occupancies],
        "deductions": deduction_details, "transitions": decisions,
    }
    return SkillCardUseInferenceResult(tuple(sorted(uses, key=lambda use: (*_key(use), use.x_slot))), (diagnostic,), config)


def _reconcile_costs(
    raids: Iterable[SceneObservation], config: SkillCardUseInferenceConfig,
    *, resolved_costs: Sequence[ResolvedCostPoint] | None = None,
    use_legacy_badge: bool = False,
) -> list[_CostPoint]:
    raids = list(raids)
    explicitly_resolved = resolved_costs is not None
    if not use_legacy_badge:
        resolved = tuple(resolved_costs) if explicitly_resolved else resolve_scene_observation_costs(raids)
        points: list[_CostPoint] = []
        continuity_run = 0
        previous_was_safe = False
        for item in resolved:
            safe = (
                item.value is not None and item.safe_for_inference
            )
            if not safe:
                previous_was_safe = False
                continue
            if not previous_was_safe:
                continuity_run += 1
            points.append(_CostPoint(
                value=float(item.value), frame_index=item.frame_index,
                video_time_ms=item.video_time_ms,
                evidence_start_frame_index=item.frame_index,
                evidence_start_video_time_ms=item.video_time_ms,
                continuity_run=continuity_run,
            ))
            previous_was_safe = True
        return points
    # Explicit compatibility mode for v2 analysis-only season databases.
    window: list[tuple[SceneObservation, int]] = []
    current: int | None = None
    points: list[_CostPoint] = []
    for observation in raids:
        value = observation.raid.cost if observation.raid else None
        cutoff = observation.video_time_ms - config.cost_confirmation_window_ms
        window[:] = [item for item in window if item[0].video_time_ms >= cutoff]
        if value is None or not config.cost_min_value <= value <= config.cost_max_value:
            continue
        window.append((observation, value))
        counts = Counter(item[1] for item in window)
        # Cost confirmation is local to the displayed value.  A previous
        # stable reading still present in the tolerance window must not force
        # a third sample of the new value.
        if counts[value] < config.cost_min_observations:
            continue
        winner = value
        if winner == current:
            continue
        evidence = next(item for item in window if item[1] == winner)[0]
        points.append(_CostPoint(
            value=winner, frame_index=observation.frame_index,
            video_time_ms=observation.video_time_ms,
            evidence_start_frame_index=evidence.frame_index,
            evidence_start_video_time_ms=evidence.video_time_ms,
        ))
        current = winner
    return points
