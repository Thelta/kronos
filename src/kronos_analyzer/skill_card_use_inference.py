"""Constrained, pure-Python inference of raid skill-card uses."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field, replace
from functools import lru_cache
from pathlib import Path
import statistics
from typing import Iterable, Literal, Mapping, Sequence

from .analysis_reader import load_video_analysis
from .config import RAID_SKILL_CONFIG
from .cost_correction import ResolvedCostPoint, resolve_scene_observation_costs
from .phase_normalization import aggregate_observations
from .session_aggregator import SceneObservation, SessionSummary, parse_raid_timer_ms


@dataclass(frozen=True, slots=True)
class SkillCardUseInferenceConfig:
    identity_confirmation_window_ms: int = 1_000
    identity_min_observations: int = 3
    cost_confirmation_window_ms: int = 800
    cost_min_value: int = -5
    cost_max_value: int = 11
    cost_min_observations: int = 2
    raised_group_gap_ms: int = 400
    cost_lookback_ms: int = 2_000
    # Last raised frame -> replacement card is typically 400-900 ms on S89 footage.
    replacement_horizon_ms: int = 1_000
    rio_replacement_horizon_ms: int = 4_400
    skill_recognition_fps: int = 5

    def __post_init__(self) -> None:
        positive = (
            "identity_confirmation_window_ms", "identity_min_observations",
            "cost_confirmation_window_ms", "cost_min_observations",
            "raised_group_gap_ms",
            "cost_lookback_ms", "replacement_horizon_ms",
            "rio_replacement_horizon_ms", "skill_recognition_fps",
        )
        for name in positive:
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.cost_min_value > self.cost_max_value:
            raise ValueError("cost_min_value must not exceed cost_max_value")

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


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
class _Identity:
    skill_card_id: str
    # Card identity drives reconciliation.  Character metadata may be absent
    # or distorted independently without making the same card a replacement.
    character_id: str | None = field(compare=False)


@dataclass(frozen=True, slots=True)
class _StateChange:
    slot: int
    old: _Identity | None
    new: _Identity
    frame_index: int
    video_time_ms: int
    evidence_start_frame_index: int
    evidence_start_video_time_ms: int


@dataclass(frozen=True, slots=True)
class _CostPoint:
    value: float
    frame_index: int
    video_time_ms: int
    evidence_start_frame_index: int
    evidence_start_video_time_ms: int
    continuity_run: int = 0


@dataclass(slots=True)
class _CostEpisode:
    before: _CostPoint
    minimum: _CostPoint
    start_frame_index: int
    start_video_time_ms: int
    end_frame_index: int
    end_video_time_ms: int


@dataclass(slots=True)
class _RaisedGroup:
    slot: int
    observations: list[SceneObservation]
    brightness: bool = False


@dataclass(slots=True)
class _SlotState:
    identity: _Identity
    started: SceneObservation
    raised: _RaisedGroup | None = None


@dataclass(slots=True)
class _MatchedUse:
    identity: _Identity
    slot: int
    anchor: SceneObservation
    replacement: _StateChange
    evidence_start_frame_index: int
    evidence_start_video_time_ms: int
    raised: bool
    brightness: bool
    cost_episode: _CostEpisode | None = None


def infer_video_skill_card_uses(
    path: str | Path,
    *,
    config: SkillCardUseInferenceConfig | None = None,
    resolved_costs_by_team: Mapping[tuple[int, int], Sequence[ResolvedCostPoint]] | None = None,
    cost_policy: Literal["corrected", "legacy_badge"] = "corrected",
    observations: Sequence[SceneObservation] | None = None,
    summaries: Sequence[SessionSummary] | None = None,
) -> tuple[SkillCardUse, ...]:
    """Infer reconciled uses from an artifact or already-loaded analysis.

    ``observations`` and ``summaries`` must be supplied together.  Reviewed
    export can pass the values it already loaded to avoid reading and
    aggregating the same artifact a second time.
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
        if config is None:
            effective = replace(effective, skill_recognition_fps=loaded.analysis_fps)
        effective_observations: Sequence[SceneObservation] = loaded.observations
        effective_summaries: Sequence[SessionSummary] = aggregate_observations(
            loaded.observations
        )
    else:
        effective_observations = observations
        assert summaries is not None
        effective_summaries = summaries
    uses: list[SkillCardUse] = []
    raids = [
        item for item in effective_observations
        if item.scene == "raid" and item.raid is not None
    ]
    for summary in effective_summaries:
        for team in summary.team_segments:
            team_raids = [
                item for item in raids
                if team.started_at_frame_index <= item.frame_index <= team.ended_at_frame_index
            ]
            uses.extend(_infer_team(
                team_raids, summary.attempt_index, team.segment_index, effective,
                resolved_costs=(resolved_costs_by_team or {}).get(
                    (summary.attempt_index, team.segment_index)
                ),
                use_legacy_badge=cost_policy == "legacy_badge",
            ))
    return tuple(sorted(uses, key=lambda item: (item.video_time_ms, item.frame_index, item.x_slot)))


def _infer_team(
    raids: list[SceneObservation],
    attempt_index: int,
    team_index: int,
    config: SkillCardUseInferenceConfig,
    resolved_costs: Sequence[ResolvedCostPoint] | None = None,
    use_legacy_badge: bool = False,
) -> list[SkillCardUse]:
    if not raids:
        return []
    raids.sort(key=lambda item: (item.video_time_ms, item.frame_index))
    cost_points = _reconcile_costs(
        raids, config, resolved_costs=resolved_costs,
        use_legacy_badge=use_legacy_badge,
    )
    episodes = _cost_episodes(cost_points, raids[-1])
    matched = _track_slot_uses(raids, episodes, config)
    _attach_unique_cost_evidence(matched, episodes, cost_points, config)
    matched = [item for item in matched if item.raised or item.cost_episode is not None]
    return [
        _public_use(item, attempt_index, team_index, cost_points, config)
        for item in matched
    ]


def _reconcile_identities(
    raids: Iterable[SceneObservation], config: SkillCardUseInferenceConfig,
) -> list[_StateChange]:
    # Raw per-frame identities turn single-frame misreads into replacements.
    if True:
        return _reconcile_confirmed_identities(raids, config)
    current: dict[int, _Identity] = {}
    changes: list[_StateChange] = []
    for observation in raids:
        for skill in observation.raid.skills if observation.raid else ():
            if skill.x_slot not in (0, 1, 2) or skill.empty_flag or not skill.skill_card_id:
                continue
            identity = _Identity(skill.skill_card_id, skill.character_id)
            old = current.get(skill.x_slot)
            if old == identity:
                continue
            changes.append(_StateChange(
                slot=skill.x_slot, old=old, new=identity,
                frame_index=observation.frame_index, video_time_ms=observation.video_time_ms,
                evidence_start_frame_index=observation.frame_index,
                evidence_start_video_time_ms=observation.video_time_ms,
            ))
            current[skill.x_slot] = identity
    return changes


def _reconcile_confirmed_identities(
    raids: Iterable[SceneObservation], config: SkillCardUseInferenceConfig,
) -> list[_StateChange]:
    windows: dict[int, list[tuple[SceneObservation, _Identity]]] = defaultdict(list)
    current: dict[int, _Identity] = {}
    changes: list[_StateChange] = []
    for observation in raids:
        detected: dict[int, _Identity] = {}
        for skill in observation.raid.skills if observation.raid else ():
            if skill.x_slot not in (0, 1, 2) or skill.empty_flag or not skill.skill_card_id:
                continue
            detected[skill.x_slot] = _Identity(skill.skill_card_id, skill.character_id)
        for slot, identity in detected.items():
            window = windows[slot]
            window.append((observation, identity))
            cutoff = observation.video_time_ms - config.identity_confirmation_window_ms
            window[:] = [item for item in window if item[0].video_time_ms >= cutoff]
            counts = Counter(item[1] for item in window)
            highest = max(counts.values(), default=0)
            winners = [value for value, count in counts.items() if count == highest]
            if highest < config.identity_min_observations or len(winners) != 1:
                continue
            winner = winners[0]
            if current.get(slot) == winner:
                continue
            evidence = next(item for item in window if item[1] == winner)[0]
            changes.append(_StateChange(
                slot=slot, old=current.get(slot), new=winner,
                frame_index=observation.frame_index, video_time_ms=observation.video_time_ms,
                evidence_start_frame_index=evidence.frame_index,
                evidence_start_video_time_ms=evidence.video_time_ms,
            ))
            current[slot] = winner
    return _collapse_identity_flicker(changes, config.identity_confirmation_window_ms)


def _collapse_identity_flicker(
    changes: list[_StateChange], window_ms: int,
) -> list[_StateChange]:
    """Remove a briefly confirmed intermediate label and reconnect its run."""
    by_slot: dict[int, list[_StateChange]] = defaultdict(list)
    for change in changes:
        by_slot[change.slot].append(change)
    collapsed: list[_StateChange] = []
    for slot_changes in by_slot.values():
        rebuilt: list[_StateChange] = []
        for change in slot_changes:
            if (
                rebuilt
                and rebuilt[-1].old is not None
                and change.video_time_ms - rebuilt[-1].video_time_ms <= window_ms
            ):
                transient = rebuilt.pop()
                change = _StateChange(
                    slot=change.slot, old=transient.old, new=change.new,
                    frame_index=change.frame_index, video_time_ms=change.video_time_ms,
                    evidence_start_frame_index=change.evidence_start_frame_index,
                    evidence_start_video_time_ms=change.evidence_start_video_time_ms,
                )
            rebuilt.append(change)
        collapsed.extend(rebuilt)
    return sorted(collapsed, key=lambda item: (item.video_time_ms, item.frame_index, item.slot))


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


def _cost_episodes(points: list[_CostPoint], last: SceneObservation) -> list[_CostEpisode]:
    episodes: list[_CostEpisode] = []
    active: _CostEpisode | None = None
    previous: _CostPoint | None = None
    for point in points:
        if previous is not None and point.continuity_run != previous.continuity_run:
            if active is not None:
                active.end_frame_index = previous.frame_index
                active.end_video_time_ms = previous.video_time_ms
                episodes.append(active)
                active = None
            previous = point
            continue
        if previous is None:
            previous = point
            continue
        # Gauge values are unrounded and naturally noisy. A sub-unit reversal
        # is not enough evidence for an EX spend.
        if previous.value - point.value >= 0.75:
            if active is None:
                active = _CostEpisode(
                    before=previous, minimum=point,
                    start_frame_index=point.evidence_start_frame_index,
                    start_video_time_ms=point.evidence_start_video_time_ms,
                    end_frame_index=point.frame_index, end_video_time_ms=point.video_time_ms,
                )
            elif point.value < active.minimum.value:
                active.minimum = point
            active.end_frame_index = point.frame_index
            active.end_video_time_ms = point.video_time_ms
        elif point.value > previous.value and active is not None:
            active.end_frame_index = point.evidence_start_frame_index
            active.end_video_time_ms = point.evidence_start_video_time_ms
            episodes.append(active)
            active = None
        previous = point
    if active is not None:
        active.end_frame_index = last.frame_index
        active.end_video_time_ms = last.video_time_ms
        episodes.append(active)
    return episodes








@lru_cache(maxsize=1)
def _rio_card_ids() -> frozenset[str]:
    from .roster_review.join import load_join

    join = load_join()
    rio = join.sid_for_portrait("Skill_Portrait_rio")
    return frozenset(card for card, student in join.portraits.items()
                     if rio is not None and student.sid == rio.sid)


def _within_replacement_cutoff(
    anchor: SceneObservation,
    change: _StateChange,
    raids: list[SceneObservation],
    config: SkillCardUseInferenceConfig,
) -> bool:
    """Bound replacement onset by game time, or recognition sample count."""
    start_key = (anchor.video_time_ms, anchor.frame_index)
    end_key = (change.evidence_start_video_time_ms, change.evidence_start_frame_index)
    if end_key <= start_key:
        return False
    interval = [item for item in raids
                if start_key <= (item.video_time_ms, item.frame_index) <= end_key]
    if not interval or (interval[-1].video_time_ms, interval[-1].frame_index) != end_key:
        return False
    cutoff = (
        config.rio_replacement_horizon_ms
        if change.old is not None and change.old.skill_card_id in _rio_card_ids()
        else config.replacement_horizon_ms
    )
    timers = [parse_raid_timer_ms(item.raid.timer or "") if item.raid else None
              for item in interval]
    reliable = all(
        timer is not None and item.timer_validation_status in (None, "valid")
        and item.timer_resolution_method != "held_previous"
        for item, timer in zip(interval, timers)
    )
    if reliable:
        values = [value for value in timers if value is not None]
        if all(before >= after for before, after in zip(values, values[1:])):
            return values[0] - values[-1] <= cutoff
    # Count recognition samples, not source-video frame_index values.
    samples = sum(bool(item.raid and item.raid.skills) for item in interval[1:])
    return samples > 0 and samples * 1_000 <= cutoff * config.skill_recognition_fps






def _raised_slot(observation: SceneObservation) -> int | None:
    """Geometry only; ownership is assigned by the slot state machine."""
    skills = [skill for skill in observation.raid.skills if skill.x_slot in (0, 1, 2)] if observation.raid else []
    heights = [skill.box_xyxy[3] - skill.box_xyxy[1] for skill in skills
               if skill.box_xyxy[3] > skill.box_xyxy[1]]
    if len(skills) < 2 or not heights:
        return None
    ordered = sorted(skills, key=lambda skill: skill.box_xyxy[1])
    offset = (ordered[1].box_xyxy[1] - ordered[0].box_xyxy[1]) / statistics.median(heights)
    return ordered[0].x_slot if offset >= RAID_SKILL_CONFIG.raised_card_top_offset_ratio else None


def _track_slot_uses(
    raids: list[SceneObservation], episodes: list[_CostEpisode],
    config: SkillCardUseInferenceConfig,
) -> list[_MatchedUse]:
    """Follow each card occupancy through raising and replacement in its slot.

    Replacements close the outgoing occupancy BEFORE the incoming card's
    geometry is processed. Unknown recognition never creates a replacement or
    extends a known card's raised evidence. Optional confirmation is handled by
    _reconcile_identities; confirmed changes are replayed at their evidence onset.
    """
    changes_at: dict[tuple[int, int], list[_StateChange]] = defaultdict(list)
    for change in _reconcile_identities(raids, config):
        changes_at[(change.evidence_start_video_time_ms, change.evidence_start_frame_index)].append(change)
    by_frame = {(item.video_time_ms, item.frame_index): item for item in raids}
    states: dict[int, _SlotState] = {}
    uses: list[_MatchedUse] = []
    unraised: list[tuple[_StateChange, SceneObservation]] = []
    for observation in raids:
        key = (observation.video_time_ms, observation.frame_index)
        for change in changes_at.get(key, ()):
            previous = states.get(change.slot)
            if previous is not None and previous.identity == change.old and change.old != change.new:
                group = previous.raised
                if group is not None:
                    if _within_replacement_cutoff(group.observations[-1], change, raids, config):
                        anchor = group.observations[0]
                        uses.append(_MatchedUse(
                            identity=previous.identity, slot=change.slot, anchor=anchor,
                            replacement=change, evidence_start_frame_index=anchor.frame_index,
                            evidence_start_video_time_ms=anchor.video_time_ms,
                            raised=True, brightness=group.brightness,
                        ))
                    # A late raised activation cannot bypass its deadline through cost fallback.
                else:
                    unraised.append((change, previous.started))
            states[change.slot] = _SlotState(change.new, observation)

        raised_slot = _raised_slot(observation)
        if raised_slot is None or raised_slot not in states or observation.raid is None:
            continue
        state = states[raised_slot]
        detected = next((skill for skill in observation.raid.skills
                         if skill.x_slot == raised_slot and not skill.empty_flag), None)
        if detected is None or detected.skill_card_id != state.identity.skill_card_id:
            continue
        group = state.raised
        if group is None or observation.video_time_ms - group.observations[-1].video_time_ms > config.raised_group_gap_ms:
            group = _RaisedGroup(raised_slot, [])
            state.raised = group
        group.observations.append(observation)
        group.brightness |= observation.raid.brightness_darkened_triggered

    # An unraised replacement is only a candidate. Cost can support it when
    # exactly one drop belongs to that occupancy and exactly one replacement
    # belongs to the drop. Other slots do not invalidate occupancy transitions.
    candidates: dict[int, list[int]] = defaultdict(list)
    reverse: dict[int, list[int]] = defaultdict(list)
    for index, (change, started) in enumerate(unraised):
        for episode_index, episode in enumerate(episodes):
            if episode.start_video_time_ms < started.video_time_ms:
                continue
            anchor = by_frame[(episode.start_video_time_ms, episode.start_frame_index)]
            if _within_replacement_cutoff(anchor, change, raids, config):
                candidates[index].append(episode_index)
                reverse[episode_index].append(index)
    for index, episode_indexes in candidates.items():
        if len(episode_indexes) != 1 or len(reverse[episode_indexes[0]]) != 1:
            continue
        change, _ = unraised[index]
        episode = episodes[episode_indexes[0]]
        anchor = by_frame[(episode.start_video_time_ms, episode.start_frame_index)]
        assert change.old is not None
        uses.append(_MatchedUse(
            identity=change.old, slot=change.slot, anchor=anchor, replacement=change,
            evidence_start_frame_index=anchor.frame_index,
            evidence_start_video_time_ms=anchor.video_time_ms,
            raised=False, brightness=False, cost_episode=episode,
        ))
    return uses


def _attach_unique_cost_evidence(
    uses: list[_MatchedUse],
    episodes: list[_CostEpisode],
    points: list[_CostPoint],
    config: SkillCardUseInferenceConfig,
) -> None:
    possible: dict[int, list[int]] = defaultdict(list)
    reverse: dict[int, list[int]] = defaultdict(list)
    preset = {index: use.cost_episode for index, use in enumerate(uses)}
    for use in uses:
        use.cost_episode = None
    for use_index, use in enumerate(uses):
        if preset[use_index] is not None:
            episode_index = episodes.index(preset[use_index])
            possible[use_index].append(episode_index)
            reverse[episode_index].append(use_index)
            continue
        for episode_index, episode in enumerate(episodes):
            if (
                episode.start_video_time_ms <= use.replacement.video_time_ms
                and episode.end_video_time_ms >= use.anchor.video_time_ms
            ):
                possible[use_index].append(episode_index)
                reverse[episode_index].append(use_index)
    for use_index, episode_indexes in possible.items():
        if len(episode_indexes) != 1:
            continue
        episode_index = episode_indexes[0]
        if len(reverse[episode_index]) != 1:
            continue
        use = uses[use_index]
        episode = episodes[episode_index]
        run = episode.before.continuity_run
        before = _latest_cost_before(
            points, use.anchor.video_time_ms, config.cost_lookback_ms,
            continuity_run=run,
        )
        minimum = min(
            (point for point in points
             if point.continuity_run == run
             and use.anchor.video_time_ms <= point.video_time_ms <= use.replacement.video_time_ms),
            key=lambda item: item.value,
            default=None,
        )
        if use.raised and (before is None or minimum is None or before.value <= minimum.value):
            continue
        use.cost_episode = episodes[episode_index]


def _latest_cost_before(
    points: list[_CostPoint], time_ms: int, lookback_ms: int,
    *, continuity_run: int | None = None,
) -> _CostPoint | None:
    return next((
        point for point in reversed(points)
        if time_ms - lookback_ms <= point.video_time_ms <= time_ms
        and (continuity_run is None or point.continuity_run == continuity_run)
    ), None)


def _public_use(
    use: _MatchedUse,
    attempt_index: int,
    team_index: int,
    points: list[_CostPoint],
    config: SkillCardUseInferenceConfig,
) -> SkillCardUse:
    before: float | None = None
    after: float | None = None
    inferred: float | None = None
    if use.cost_episode is not None:
        run = use.cost_episode.before.continuity_run
        if use.raised:
            before_point = _latest_cost_before(
                points, use.anchor.video_time_ms, config.cost_lookback_ms,
                continuity_run=run,
            )
            minimum = min(
                (point for point in points
                 if point.continuity_run == run
                 and use.anchor.video_time_ms <= point.video_time_ms <= use.replacement.video_time_ms),
                key=lambda item: item.value,
                default=None,
            )
        else:
            before_point = use.cost_episode.before
            minimum = use.cost_episode.minimum
        if before_point is not None and minimum is not None and before_point.value > minimum.value:
            before, after = before_point.value, minimum.value
            # The endpoints retain full gauge precision. The derived net spend
            # is rounded only to suppress meaningless floating-point tails.
            inferred = round(before - after, 2)
    raid = use.anchor.raid
    timer_text = raid.timer if raid and raid.timer else None
    return SkillCardUse(
        attempt_index=attempt_index, team_index=team_index,
        frame_index=use.anchor.frame_index, video_time_ms=use.anchor.video_time_ms,
        raid_timer_text=timer_text, raid_timer_ms=parse_raid_timer_ms(timer_text or ""),
        x_slot=use.slot, skill_card_id=use.identity.skill_card_id,
        character_id=use.identity.character_id,
        cost_before=before, cost_after=after, inferred_use_cost=inferred,
        evidence_start_frame_index=use.evidence_start_frame_index,
        evidence_start_video_time_ms=use.evidence_start_video_time_ms,
        evidence_end_frame_index=use.replacement.frame_index,
        evidence_end_video_time_ms=use.replacement.video_time_ms,
        raised_evidence=use.raised, brightness_evidence=use.brightness,
        cost_evidence=inferred is not None,
        evidence_status="confirmed",
    )


__all__ = [
    "SkillCardUse", "SkillCardUseInferenceConfig", "infer_video_skill_card_uses",
]
