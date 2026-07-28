"""Constrained, pure-Python inference of raid skill-card uses."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
import statistics
from typing import Iterable

from .analysis_reader import load_video_analysis
from .config import RAID_SKILL_CONFIG
from .phase_normalization import aggregate_observations
from .session_aggregator import SceneObservation, parse_raid_timer_ms


@dataclass(frozen=True, slots=True)
class SkillCardUseInferenceConfig:
    identity_confirmation_window_ms: int = 1_000
    identity_min_observations: int = 3
    cost_confirmation_window_ms: int = 800
    cost_min_value: int = -5
    cost_max_value: int = 11
    cost_min_observations: int = 2
    raised_group_gap_ms: int = 400
    raised_min_observations: int = 2
    cost_lookback_ms: int = 2_000
    replacement_horizon_ms: int = 20_000

    def __post_init__(self) -> None:
        positive = (
            "identity_confirmation_window_ms", "identity_min_observations",
            "cost_confirmation_window_ms", "cost_min_observations",
            "raised_group_gap_ms", "raised_min_observations",
            "cost_lookback_ms", "replacement_horizon_ms",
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
    cost_before: int | None
    cost_after: int | None
    inferred_use_cost: int | None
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
    value: int
    frame_index: int
    video_time_ms: int
    evidence_start_frame_index: int
    evidence_start_video_time_ms: int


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
) -> tuple[SkillCardUse, ...]:
    """Infer only fully reconciled uses from one schema-v5 artifact."""
    effective = config or SkillCardUseInferenceConfig()
    loaded = load_video_analysis(path)
    summaries = aggregate_observations(loaded.observations)
    uses: list[SkillCardUse] = []
    raids = [item for item in loaded.observations if item.scene == "raid" and item.raid is not None]
    for summary in summaries:
        for team in summary.team_segments:
            team_raids = [
                item for item in raids
                if team.started_at_frame_index <= item.frame_index <= team.ended_at_frame_index
            ]
            uses.extend(_infer_team(team_raids, summary.attempt_index, team.segment_index, effective))
    return tuple(sorted(uses, key=lambda item: (item.video_time_ms, item.frame_index, item.x_slot)))


def _infer_team(
    raids: list[SceneObservation],
    attempt_index: int,
    team_index: int,
    config: SkillCardUseInferenceConfig,
) -> list[SkillCardUse]:
    if not raids:
        return []
    raids.sort(key=lambda item: (item.video_time_ms, item.frame_index))
    state_changes = _reconcile_identities(raids, config)
    cost_points = _reconcile_costs(raids, config)
    episodes = _cost_episodes(cost_points, raids[-1])
    raised_groups = _raised_groups(raids, config)
    matched, used_changes = _match_raised(
        raised_groups, state_changes, raids, config,
    )
    matched.extend(_match_cost_fallbacks(
        episodes, state_changes, used_changes, raids, config,
    ))
    _attach_unique_cost_evidence(matched, episodes, cost_points, config)
    matched = [item for item in matched if item.raised or item.cost_episode is not None]
    return [
        _public_use(item, attempt_index, team_index, cost_points, config)
        for item in matched
    ]


def _reconcile_identities(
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
) -> list[_CostPoint]:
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
        if previous is None:
            previous = point
            continue
        if point.value < previous.value:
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


def _raised_groups(
    raids: list[SceneObservation], config: SkillCardUseInferenceConfig,
) -> list[_RaisedGroup]:
    by_slot: dict[int, list[SceneObservation]] = defaultdict(list)
    for observation in raids:
        skills = [
            skill for skill in (observation.raid.skills if observation.raid else ())
            if skill.x_slot in (0, 1, 2)
        ]
        if len(skills) < 2:
            continue
        ordered = sorted(skills, key=lambda item: item.box_xyxy[1])
        heights = [item.box_xyxy[3] - item.box_xyxy[1] for item in skills]
        positive = [height for height in heights if height > 0]
        if not positive:
            continue
        ratio = (ordered[1].box_xyxy[1] - ordered[0].box_xyxy[1]) / statistics.median(positive)
        if ratio >= RAID_SKILL_CONFIG.raised_card_top_offset_ratio:
            by_slot[ordered[0].x_slot].append(observation)
    groups: list[_RaisedGroup] = []
    for slot, observations in by_slot.items():
        current: list[SceneObservation] = []
        for observation in observations:
            if current and observation.video_time_ms - current[-1].video_time_ms > config.raised_group_gap_ms:
                groups.append(_RaisedGroup(slot, current))
                current = []
            current.append(observation)
        if current:
            groups.append(_RaisedGroup(slot, current))
    for group in groups:
        start = group.observations[0].video_time_ms - config.raised_group_gap_ms
        end = group.observations[-1].video_time_ms + config.raised_group_gap_ms
        group.brightness = any(
            item.raid is not None
            and item.raid.brightness_darkened_triggered
            and start <= item.video_time_ms <= end
            for item in raids
        )
    return [
        group for group in groups
        if len(group.observations) >= config.raised_min_observations or group.brightness
    ]


def _state_at(changes: list[_StateChange], time_ms: int) -> dict[int, _Identity]:
    state: dict[int, _Identity] = {}
    for change in changes:
        if change.video_time_ms > time_ms:
            break
        state[change.slot] = change.new
    return state


def _other_slots_retained(
    before: dict[int, _Identity], after: dict[int, _Identity], changed_slot: int,
) -> bool:
    return all(after.get(slot) == identity for slot, identity in before.items() if slot != changed_slot)


def _match_raised(
    groups: list[_RaisedGroup],
    changes: list[_StateChange],
    raids: list[SceneObservation],
    config: SkillCardUseInferenceConfig,
) -> tuple[list[_MatchedUse], set[int]]:
    candidates: list[tuple[_RaisedGroup, _Identity, dict[int, _Identity]]] = []
    for group in groups:
        anchor = group.observations[0]
        state = _state_at(changes, anchor.video_time_ms - 1)
        if group.slot in state:
            candidates.append((group, state[group.slot], state))
    matched: list[_MatchedUse] = []
    used_groups: set[int] = set()
    used_changes: set[int] = set()
    for change_index, change in enumerate(changes):
        if change.old is None or change.old == change.new:
            continue
        compatible = [
            (index, value) for index, value in enumerate(candidates)
            if index not in used_groups
            and value[0].slot == change.slot
            and value[1] == change.old
            and 0 < change.video_time_ms - value[0].observations[0].video_time_ms <= config.replacement_horizon_ms
        ]
        if not compatible:
            continue
        candidate_index, (group, identity, _) = max(
            compatible, key=lambda item: item[1][0].observations[0].video_time_ms,
        )
        used_groups.add(candidate_index)
        used_changes.add(change_index)
        anchor = group.observations[0]
        matched.append(_MatchedUse(
            identity=identity, slot=group.slot, anchor=anchor, replacement=change,
            evidence_start_frame_index=anchor.frame_index,
            evidence_start_video_time_ms=anchor.video_time_ms,
            raised=True, brightness=group.brightness,
        ))
    # A concurrent activation may legitimately replace another slot.  Accept
    # that changed state only when a separately reconciled raised use explains
    # it; otherwise the candidate remains ambiguous and is discarded.
    valid: list[_MatchedUse] = []
    for use in matched:
        before = _state_at(changes, use.anchor.video_time_ms)
        after = _state_at(changes, use.replacement.video_time_ms)
        unexplained = []
        for slot, identity in before.items():
            if slot == use.slot or after.get(slot) == identity:
                continue
            explained = any(
                other is not use
                and other.slot == slot
                and use.anchor.video_time_ms <= other.anchor.video_time_ms
                and other.replacement.video_time_ms <= use.replacement.video_time_ms
                for other in matched
            )
            if not explained:
                unexplained.append(slot)
        if not unexplained:
            valid.append(use)
    valid_change_ids = {
        index for index, change in enumerate(changes)
        if any(use.replacement is change for use in valid)
    }
    return valid, valid_change_ids


def _match_cost_fallbacks(
    episodes: list[_CostEpisode],
    changes: list[_StateChange],
    used_changes: set[int],
    raids: list[SceneObservation],
    config: SkillCardUseInferenceConfig,
) -> list[_MatchedUse]:
    by_episode: dict[int, list[int]] = defaultdict(list)
    by_change: dict[int, list[int]] = defaultdict(list)
    for episode_index, episode in enumerate(episodes):
        before_state = _state_at(changes, episode.start_video_time_ms)
        for change_index, change in enumerate(changes):
            if change_index in used_changes or change.old is None or change.old == change.new:
                continue
            if not (episode.start_video_time_ms < change.video_time_ms <= episode.start_video_time_ms + config.replacement_horizon_ms):
                continue
            if before_state.get(change.slot) != change.old:
                continue
            if not _other_slots_retained(before_state, _state_at(changes, change.video_time_ms), change.slot):
                continue
            by_episode[episode_index].append(change_index)
            by_change[change_index].append(episode_index)
    results: list[_MatchedUse] = []
    for episode_index, candidates in by_episode.items():
        if len(candidates) != 1:
            continue
        change_index = candidates[0]
        if len(by_change[change_index]) != 1:
            continue
        episode = episodes[episode_index]
        change = changes[change_index]
        anchor = next(
            item for item in raids
            if item.frame_index == episode.start_frame_index
            and item.video_time_ms == episode.start_video_time_ms
        )
        results.append(_MatchedUse(
            identity=change.old, slot=change.slot, anchor=anchor, replacement=change,
            evidence_start_frame_index=episode.start_frame_index,
            evidence_start_video_time_ms=episode.start_video_time_ms,
            raised=False, brightness=False, cost_episode=episode,
        ))
    return results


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
        before = _latest_cost_before(points, use.anchor.video_time_ms, config.cost_lookback_ms)
        minimum = min(
            (point for point in points if use.anchor.video_time_ms <= point.video_time_ms <= use.replacement.video_time_ms),
            key=lambda item: item.value,
            default=None,
        )
        if use.raised and (before is None or minimum is None or before.value <= minimum.value):
            continue
        use.cost_episode = episodes[episode_index]


def _latest_cost_before(points: list[_CostPoint], time_ms: int, lookback_ms: int) -> _CostPoint | None:
    return next((
        point for point in reversed(points)
        if time_ms - lookback_ms <= point.video_time_ms <= time_ms
    ), None)


def _public_use(
    use: _MatchedUse,
    attempt_index: int,
    team_index: int,
    points: list[_CostPoint],
    config: SkillCardUseInferenceConfig,
) -> SkillCardUse:
    before: int | None = None
    after: int | None = None
    inferred: int | None = None
    if use.cost_episode is not None:
        if use.raised:
            before_point = _latest_cost_before(points, use.anchor.video_time_ms, config.cost_lookback_ms)
            minimum = min(
                (point for point in points if use.anchor.video_time_ms <= point.video_time_ms <= use.replacement.video_time_ms),
                key=lambda item: item.value,
                default=None,
            )
        else:
            before_point = use.cost_episode.before
            minimum = use.cost_episode.minimum
        if before_point is not None and minimum is not None and before_point.value > minimum.value:
            before, after = before_point.value, minimum.value
            inferred = before - after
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
        evidence_status="confirmed" if inferred is not None else "cost_unresolved",
    )


__all__ = [
    "SkillCardUse", "SkillCardUseInferenceConfig", "infer_video_skill_card_uses",
]
