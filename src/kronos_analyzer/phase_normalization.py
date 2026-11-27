"""Deterministic, phase-aware normalization of decoded raid observations."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Iterable

from .result import ResultSceneResult
from .session_aggregator import (
    RaidFieldEvidence,
    RaidPhaseSummary,
    RaidTimelineSample,
    SceneObservation,
    SessionSummary,
    TeamSegmentSummary,
    _aggregate_students,
    _character_select_warnings,
    _deployed_run,
    _roster_frame_counts,
    parse_raid_timer_ms,
)


@dataclass(frozen=True)
class RaidNormalizationConfig:
    """Policy knobs for the pure-Python raid evidence normalizer."""

    team_timer_reset_ms: int = 3_000
    total_consensus_window_ticks: int = 5
    total_consensus_count: int = 3
    hp_confirmation_ticks: int = 3
    large_hp_drop_ratio: float = 0.25
    small_hp_increase_ratio: float = 0.001
    phase_entry_ratio: float = 0.05
    phase_prior_remaining_ratio: float = 0.02
    timer_max_ms: int = 270_000
    timer_reset_confirmation_ticks: int = 3
    timer_reset_start_tolerance_ms: int = 15_000
    timer_countdown_jitter_ms: int = 250
    timer_max_countdown_rate: float = 2.0
    timer_repair_max_edits: int = 2


@dataclass
class _TeamBuild:
    raids: list[SceneObservation]
    roster: list[SceneObservation]
    result: SceneObservation | None = None
    warnings: list[str] | None = None
    transition_kind: str = "initial"


@dataclass(frozen=True)
class _HPCandidate:
    position: int
    value: int
    total: int | None
    source: str
    weight: int


@dataclass(frozen=True)
class _HPPathState:
    weight: int
    anchor_count: int
    hp_sum: int
    previous_index: int | None


def aggregate_observations(
    observations: Iterable[SceneObservation],
    *,
    normalization_config: RaidNormalizationConfig | None = None,
) -> list[SessionSummary]:
    config = normalization_config or RaidNormalizationConfig()
    ordered_observations = sorted(observations, key=lambda item: item.frame_index)
    raids = [item for item in ordered_observations if item.scene == "raid" and item.raid is not None]
    if raids and all(item.attempt_index is not None and item.team_index is not None for item in raids):
        return _aggregate_authoritative(ordered_observations, config)
    attempts: list[list[_TeamBuild]] = []
    active: list[_TeamBuild] | None = None
    current: _TeamBuild | None = None
    pending_roster: list[SceneObservation] = []
    pending_result: list[SceneObservation] = []
    next_transition = "initial"

    def close_episode() -> None:
        nonlocal active, current, pending_result, next_transition
        if not pending_result:
            return
        result, warnings = consolidate_result_episode(pending_result)
        pending_result = []
        if current is None:
            return
        current.result = result
        current.warnings = (current.warnings or []) + warnings
        if result.result is not None and result.result.outcome == "victory":
            if active:
                attempts.append(active)
            active = None
            current = None
            next_transition = "initial"
        else:  # defeat/unknown ends its team, never the enclosing attempt.
            current = None
            next_transition = "scene_boundary"

    for observation in ordered_observations:
        if observation.scene == "result":
            if active is not None:
                pending_result.append(observation)
            continue
        close_episode()
        if observation.scene == "character_select":
            if current is not None and current.raids:
                current = None
                next_transition = "scene_boundary"
            pending_roster.append(observation)
            continue
        if observation.scene != "raid" or observation.raid is None:
            continue

        if active is None:
            active = []
            current = None
        if current is not None and _is_timer_reset(current.raids, observation, config):
            current = None
            next_transition = "confirmed_timer_reset"
        if current is None:
            transition = "initial" if not active else next_transition
            current = _TeamBuild(
                raids=[], roster=pending_roster, warnings=[], transition_kind=transition
            )
            pending_roster = []
            active.append(current)
            next_transition = "scene_boundary"
        current.raids.append(observation)

    close_episode()
    if active:
        attempts.append(active)
    return [_summarize_attempt(index, teams, config) for index, teams in enumerate(attempts, 1) if teams]


def _aggregate_authoritative(
    observations: list[SceneObservation], config: RaidNormalizationConfig
) -> list[SessionSummary]:
    builds: dict[tuple[int, int], _TeamBuild] = {}
    attempt_order: list[int] = []
    team_order: dict[int, list[int]] = {}
    pending_roster: list[SceneObservation] = []
    pending_results: list[SceneObservation] = []
    current_key: tuple[int, int] | None = None

    def close_result_episode() -> None:
        nonlocal pending_results
        if not pending_results or current_key is None:
            pending_results = []
            return
        result, warnings = consolidate_result_episode(pending_results)
        pending_results = []
        build = builds[current_key]
        build.result = result
        build.warnings = (build.warnings or []) + warnings

    for observation in observations:
        if observation.scene == "result":
            pending_results.append(observation)
            continue
        close_result_episode()
        if observation.scene == "character_select":
            pending_roster.append(observation)
            continue
        if observation.scene != "raid" or observation.raid is None:
            continue
        assert observation.attempt_index is not None and observation.team_index is not None
        key = (observation.attempt_index, observation.team_index)
        if key not in builds:
            transition = observation.team_transition_kind or (
                "initial" if observation.team_index == 1 else "scene_boundary"
            )
            builds[key] = _TeamBuild(
                raids=[], roster=pending_roster, warnings=[], transition_kind=transition
            )
            pending_roster = []
            if key[0] not in attempt_order:
                attempt_order.append(key[0])
                team_order[key[0]] = []
            team_order[key[0]].append(key[1])
        current_key = key
        builds[key].raids.append(observation)
    close_result_episode()
    summaries: list[SessionSummary] = []
    for attempt_index in attempt_order:
        attempt_builds = [builds[(attempt_index, team)] for team in team_order[attempt_index]]
        if attempt_builds:
            summaries.append(_summarize_attempt(attempt_index, attempt_builds, config))
    return summaries


def consolidate_result_episode(
    observations: list[SceneObservation],
) -> tuple[SceneObservation, list[str]]:
    """Collapse one adjacent run of result frames deterministically."""
    warnings: list[str] = []
    results = [item.result for item in observations if item.result is not None]
    explicit = {item.outcome for item in results if item.outcome != "unknown"}
    outcome = next(iter(explicit)) if len(explicit) == 1 else "unknown"
    if len(explicit) > 1:
        warnings.append("conflicting_result_outcome")
    ranking = _vote_result_number(results, "ranking_point", "conflicting_ranking_point", warnings)
    battle_time = _vote_result_number(results, "battle_time_ms", "conflicting_result_battle_time", warnings)
    last = observations[-1]
    return SceneObservation(
        frame_index=last.frame_index, video_time_ms=last.video_time_ms, scene="result",
        result=ResultSceneResult(outcome=outcome, ranking_point=ranking, battle_time_ms=battle_time),
    ), warnings


def _vote_result_number(results: list[ResultSceneResult], field: str, warning: str, warnings: list[str]) -> int | None:
    values = [getattr(item, field) for item in results if getattr(item, field) is not None]
    if not values:
        return None
    counts = Counter(values)
    if len(counts) > 1:
        warnings.append(warning)
    highest = max(counts.values())
    tied = {value for value, count in counts.items() if count == highest}
    return next(value for value in reversed(values) if value in tied)


def _is_timer_reset(raids: list[SceneObservation], observation: SceneObservation, config: RaidNormalizationConfig) -> bool:
    if observation.timer_reset_status is not None:
        return observation.timer_reset_status == "confirmed_start"
    if not raids:
        return False
    previous = parse_raid_timer_ms(raids[-1].raid.timer) if raids[-1].raid else None
    current = parse_raid_timer_ms(observation.raid.timer) if observation.raid else None
    return previous is not None and current is not None and current - previous >= config.team_timer_reset_ms


def _summarize_attempt(index: int, builds: list[_TeamBuild], config: RaidNormalizationConfig) -> SessionSummary:
    teams = [_normalize_team(number, build, config) for number, build in enumerate(builds, 1)]
    all_ticks = [tick for team in teams for tick in team.raid_timeline]
    phases = _build_phases(teams, config)
    for phase in phases:
        for tick in all_ticks:
            if phase.started_at_frame_index <= tick.frame_index <= phase.ended_at_frame_index:
                tick.phase_index = phase.phase_index

    last_result = next((team for team in reversed(teams) if team.result_outcome is not None), None)
    outcome = last_result.result_outcome if last_result else None
    status = "complete" if outcome == "victory" else "incomplete"
    warnings: list[str] = []
    for team in teams:
        for warning in team.warnings or []:
            _add_warning(warnings, warning)
    if not any(team.students for team in teams):
        _add_warning(warnings, "missing_character_select")
    if outcome is None:
        _add_warning(warnings, "missing_result_scene")
        _add_warning(warnings, "raid_not_finished")

    completion_inferred = False
    if outcome == "victory" and teams:
        final = teams[-1]
        if final.exit_hp not in (None, 0):
            final.exit_hp = 0
            final.damage = (final.damage or 0) + (final.raid_timeline[-1].boss_remaining_hp or 0)
            completion_inferred = True
            if final.raid_timeline:
                final.raid_timeline[-1].team_damage = final.damage
        if phases and phases[-1].exit_hp not in (None, 0):
            phases[-1].exit_hp = 0
            phases[-1].damage = (phases[-1].damage or 0) + (all_ticks[-1].boss_remaining_hp or 0)
            phases[-1].completion_inferred = True

    attempt_damage = sum(team.damage or 0 for team in teams) if any(team.damage is not None for team in teams) else None
    running_damage = 0
    for team in teams:
        if team.damage is not None:
            running_damage += team.damage
        for tick in team.raid_timeline:
            tick.attempt_damage = running_damage - (team.damage or 0) + (tick.team_damage or 0)
    first = teams[0]
    last = teams[-1]
    battle_times = [team.result_battle_time_ms for team in teams if team.result_battle_time_ms is not None]
    result_frame_index = last_result.result_frame_index if last_result else None
    result_video_time_ms = last_result.result_video_time_ms if last_result else None
    return SessionSummary(
        started_at_frame_index=(first.roster[0].frame_index if getattr(first, "roster", None) else first.started_at_frame_index),
        started_at_video_time_ms=(first.roster[0].video_time_ms if getattr(first, "roster", None) else first.started_at_video_time_ms),
        ended_at_frame_index=(result_frame_index if result_frame_index is not None else last.ended_at_frame_index),
        ended_at_video_time_ms=(result_video_time_ms if result_video_time_ms is not None else last.ended_at_video_time_ms),
        resolved_phases=["raid"] + (["result"] if outcome is not None else []),
        team_segments=teams,
        session_best_damage=attempt_damage,
        session_final_damage=attempt_damage,
        ranking_point=(last_result.result_outcome and getattr(last_result, "ranking_point", None)) if last_result else None,
        result_battle_time_ms=last_result.result_battle_time_ms if last_result else None,
        result_video_time_ms=result_video_time_ms,
        warnings=warnings,
        result_frame_index=result_frame_index,
        attempt_index=index,
        result_outcome=outcome,
        attempt_status=status,
        total_known_team_battle_time_ms=sum(battle_times) if battle_times else None,
        completion_inferred=completion_inferred,
        raid_phases=phases,
        normalized_timeline=all_ticks,
    )


def _normalize_team(index: int, build: _TeamBuild, config: RaidNormalizationConfig) -> TeamSegmentSummary:
    selected = list(build.raids)
    canonical_total = _canonical_total(selected, config)
    candidate_lists = [
        _hp_candidates(observation, position, canonical_total)
        for position, observation in enumerate(selected)
    ]
    candidate_lists, unconfirmed_large_drops = _suppress_unconfirmed_large_drops(
        candidate_lists,
        config=config,
    )
    candidate_lists, unconfirmed_entries = _suppress_unconfirmed_entry_spikes(
        candidate_lists,
        count=config.hp_confirmation_ticks,
    )
    selected_path = _best_non_increasing_path(candidate_lists)
    ticks: list[RaidTimelineSample] = []
    accepted: int | None = None
    for position, observation in enumerate(selected):
        raid = observation.raid
        assert raid is not None
        raw = raid.boss_remaining_hp
        anchor = selected_path.get(position)
        if anchor is not None:
            normalized = anchor.value
            accepted = anchor.value
            status = f"accepted_{anchor.source}"
        else:
            normalized = accepted
            field_evidence = _boss_hp_evidence(observation)
            if position in unconfirmed_entries:
                status = "rejected_unconfirmed_entry"
            elif accepted is None:
                status = "missing"
            elif position in unconfirmed_large_drops:
                status = "rejected_unconfirmed_large_drop"
            elif _has_rejected_hp_evidence(
                observation,
                canonical_total=canonical_total,
            ):
                status = "rejected_invalid_evidence"
            elif (
                field_evidence is not None
                and field_evidence.selected_source == "held_last_valid"
            ):
                status = "held_last_valid"
            elif candidate_lists[position]:
                status = "rejected_non_monotonic"
            else:
                status = "missing"
        tick = RaidTimelineSample(
            frame_index=observation.frame_index, video_time_ms=observation.video_time_ms,
            raid_timer_text=raid.timer, raid_timer_ms=parse_raid_timer_ms(raid.timer),
            raid_elapsed_ms=None, boss_remaining_hp=normalized,
            boss_total_hp_observed=raid.boss_total_hp, boss_total_hp_canonical=canonical_total,
            cost=raid.cost, session_damage=None, segment_damage=None,
            raw_boss_remaining_hp=raw, raw_boss_total_hp=raid.boss_total_hp,
            hp_evidence_status=status,
            timer_evidence_status=observation.timer_resolution_method,
            # Passed through untouched, including when it disagrees with
            # ``cost``: this is a second, independent reading and reconciling
            # the two here would destroy the comparison it exists for.
            cost_gauge_raw=raid.cost_gauge_raw,
        )
        ticks.append(tick)
    entry = next((tick.boss_remaining_hp for tick in ticks if tick.boss_remaining_hp is not None), None)
    exit_hp = next((tick.boss_remaining_hp for tick in reversed(ticks) if tick.boss_remaining_hp is not None), None)
    damage = entry - exit_hp if entry is not None and exit_hp is not None else None
    for tick in ticks:
        tick.team_damage = entry - tick.boss_remaining_hp if entry is not None and tick.boss_remaining_hp is not None else None
    result = build.result.result if build.result else None
    warnings = list(build.warnings or [])
    if not build.roster:
        _add_warning(warnings, "missing_character_select")
    else:
        for warning in _character_select_warnings(build.roster):
            _add_warning(warnings, warning)
    team = TeamSegmentSummary(
        segment_index=index, segment_label=f"team_{index}", identity=None, identity_source=None,
        started_at_frame_index=build.raids[0].frame_index, started_at_video_time_ms=build.raids[0].video_time_ms,
        ended_at_frame_index=build.raids[-1].frame_index, ended_at_video_time_ms=build.raids[-1].video_time_ms,
        raid_start_timer_text=ticks[0].raid_timer_text if ticks else None,
        raid_end_timer_text=ticks[-1].raid_timer_text if ticks else None,
        raid_timeline=ticks, best_segment_damage=damage, final_segment_damage=damage,
        transition_from_previous=build.transition_kind,  # type: ignore[arg-type]
        students=_aggregate_students(build.roster) or None,
        result_outcome=result.outcome if result else None,
        result_battle_time_ms=result.battle_time_ms if result else None,
        result_frame_index=build.result.frame_index if build.result else None,
        result_video_time_ms=build.result.video_time_ms if build.result else None,
        entry_hp=entry, exit_hp=exit_hp, total_hp=canonical_total, damage=damage, warnings=warnings,
        roster_frames=_roster_frame_counts(_deployed_run(build.roster)) if build.roster else None,
    )
    # Stored as dynamic compatibility data; it is intentionally not a public
    # summary field because roster evidence belongs on the team itself.
    team.roster = build.roster  # type: ignore[attr-defined]
    team.ranking_point = result.ranking_point if result else None  # type: ignore[attr-defined]
    return team


def _hp_candidates(
    observation: SceneObservation,
    position: int,
    canonical_total: int | None,
) -> list[_HPCandidate]:
    raid = observation.raid
    assert raid is not None
    evidence = _boss_hp_evidence(observation)
    raw_candidates: list[tuple[str, object, float | None, str | None]] = []
    if evidence is None:
        raw_candidates.append(
            (
                "primary",
                [raid.boss_remaining_hp, raid.boss_total_hp],
                None,
                None,
            )
        )
    else:
        raw_candidates.append(
            (
                "primary",
                evidence.primary.value,
                evidence.primary.confidence,
                evidence.primary.issue,
            )
        )
        if evidence.fallback is not None and evidence.fallback.issue is None:
            raw_candidates.append(
                (
                    "fallback",
                    evidence.fallback.value,
                    evidence.fallback.confidence,
                    evidence.fallback.issue,
                )
            )

    candidates: list[_HPCandidate] = []
    seen: set[tuple[str, int, int | None]] = set()
    for source, value, confidence, issue in raw_candidates:
        parsed = _hp_evidence_value(value)
        if parsed is None:
            continue
        remaining, total = parsed
        if remaining < 0 or (canonical_total is not None and remaining > canonical_total):
            continue
        # ``remaining_hp_increased`` is produced by the stateful reader after
        # it has accepted a truncated value.  Keeping that raw primary is what
        # lets the global path recover the real, higher series.  Other issues
        # say the crop itself is invalid and must not gain weight merely by
        # appearing on many adjacent frames -- except a tracker-relative
        # ``total_hp_changed`` whose total matches this team's canonical
        # total: then the tracker's held total was the stale value.
        if _issue_rejects_reading(issue, total, canonical_total):
            continue
        # Popups can cover the leading HP digits while leaving unrelated HUD
        # numbers in the crop.  Such parses often look monotonic and confident,
        # but their denominator disagrees with the team's established total.
        if canonical_total is not None and total not in (None, canonical_total):
            continue
        confidence_points = int(round(max(0.0, min(1.0, confidence or 0.0)) * 1000.0))
        total_bonus = 1000 if canonical_total is not None and total == canonical_total else 0
        selected_bonus = (
            250
            if evidence is not None and evidence.selected_source == source
            else 0
        )
        key = (source, remaining, total)
        if key in seen:
            continue
        seen.add(key)
        candidates.append(
            _HPCandidate(
                position=position,
                value=remaining,
                total=total,
                source=source,
                weight=confidence_points + total_bonus + selected_bonus,
            )
        )
    return candidates


def _has_rejected_hp_evidence(
    observation: SceneObservation,
    *,
    canonical_total: int | None,
) -> bool:
    """Whether a present numeric reading was rejected as internally invalid."""
    evidence = _boss_hp_evidence(observation)
    if evidence is None:
        return False
    candidates = [evidence.primary]
    if evidence.fallback is not None:
        candidates.append(evidence.fallback)
    for candidate in candidates:
        parsed = _hp_evidence_value(candidate.value)
        if parsed is None:
            continue
        _, total = parsed
        if _issue_rejects_reading(candidate.issue, total, canonical_total):
            return True
        if canonical_total is not None and total not in (None, canonical_total):
            return True
    return False


def _suppress_unconfirmed_large_drops(
    candidate_lists: list[list[_HPCandidate]],
    *,
    config: RaidNormalizationConfig,
) -> tuple[list[list[_HPCandidate]], set[int]]:
    """Remove dramatic drops that have no sustained evidence before EOF.

    A skill popup can hide every leading group of the HP number until the
    video cuts away.  With no later recovery, a monotonic path would otherwise
    prefer that one terminal numeric fragment.  Ordinary and sustained burst
    damage remains eligible; only a drop below a quarter of the latest visible
    value needs the same multi-tick confirmation used elsewhere.
    """
    filtered = [list(candidates) for candidates in candidate_lists]
    rejected: set[int] = set()
    latest_visible: int | None = None
    for position, candidates in enumerate(candidate_lists):
        if not candidates:
            continue
        kept: list[_HPCandidate] = []
        for candidate in candidates:
            dramatic = (
                latest_visible is not None
                and candidate.value < latest_visible * config.large_hp_drop_ratio
            )
            if not dramatic or _large_drop_is_confirmed(
                candidate_lists,
                position=position,
                previous=latest_visible,
                count=config.hp_confirmation_ticks,
            ):
                kept.append(candidate)
            else:
                rejected.add(position)
        filtered[position] = kept
        if kept:
            # The largest candidate is the conservative reference when both
            # primary and fallback evidence are present.
            latest_visible = max(candidate.value for candidate in kept)
    return filtered, rejected


def _suppress_unconfirmed_entry_spikes(
    candidate_lists: list[list[_HPCandidate]],
    *,
    count: int,
) -> tuple[list[list[_HPCandidate]], set[int]]:
    """Drop leading HP readings that the following readings never repeat.

    The first HP frame of a later team can briefly show the boss at full HP
    before the bar settles on the carried-over value. A monotonic path happily
    keeps such a frame as entry HP, which turns the whole carried-over
    remainder into damage. A leading reading is discarded only when the next
    ``count`` visible readings never repeat it and all agree on one lower
    value; footage that starts mid-fight (HP still moving) is left alone.
    """
    filtered = [list(candidates) for candidates in candidate_lists]
    rejected: set[int] = set()
    while True:
        visible = [position for position, candidates in enumerate(filtered) if candidates]
        if len(visible) <= count:
            break
        first, following = visible[0], visible[1:count + 1]
        entry = max(candidate.value for candidate in filtered[first])
        if any(candidate.value == entry for position in following for candidate in filtered[position]):
            break
        shared = set.intersection(
            *({candidate.value for candidate in filtered[position]} for position in following)
        )
        if not any(value < entry for value in shared):
            break
        filtered[first] = []
        rejected.add(first)
    return filtered, rejected


def _large_drop_is_confirmed(
    candidate_lists: list[list[_HPCandidate]],
    *,
    position: int,
    previous: int,
    count: int,
) -> bool:
    confirmed = 0
    for candidates in candidate_lists[position:]:
        if not candidates:
            continue
        if any(candidate.value <= previous for candidate in candidates):
            confirmed += 1
            if confirmed >= count:
                return True
        else:
            return False
    return False


def _issue_rejects_reading(
    issue: str | None,
    total: int | None,
    canonical_total: int | None,
) -> bool:
    """Whether a reader issue disqualifies an HP reading on its own.

    ``total_hp_changed`` only compares against the stateful tracker's held
    total, which can be stale (a previous team, or a misread transition
    frame).  It is not disqualifying when the reading's own total equals the
    team's canonical total; totals that disagree with the canonical total are
    still rejected by the popup protection in ``_hp_candidates``.
    """
    if issue in (None, "remaining_hp_increased"):
        return False
    if (
        issue == "total_hp_changed"
        and canonical_total is not None
        and total == canonical_total
    ):
        return False
    return True


def _boss_hp_evidence(observation: SceneObservation) -> RaidFieldEvidence | None:
    if observation.raid_field_evidence is None:
        return None
    return observation.raid_field_evidence.get("boss_hp")


def _hp_evidence_value(value: object) -> tuple[int, int | None] | None:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        return None
    remaining, total = value
    if isinstance(remaining, bool) or not isinstance(remaining, int):
        return None
    if total is not None and (isinstance(total, bool) or not isinstance(total, int)):
        return None
    return remaining, total


def _best_non_increasing_path(
    candidate_lists: list[list[_HPCandidate]],
) -> dict[int, _HPCandidate]:
    nodes = [candidate for candidates in candidate_lists for candidate in candidates]
    if not nodes:
        return {}
    states: list[_HPPathState] = []
    for index, candidate in enumerate(nodes):
        best = _HPPathState(
            weight=candidate.weight,
            anchor_count=1,
            hp_sum=candidate.value,
            previous_index=None,
        )
        for previous_index, previous in enumerate(nodes[:index]):
            if previous.position >= candidate.position or previous.value < candidate.value:
                continue
            previous_state = states[previous_index]
            proposed = _HPPathState(
                weight=previous_state.weight + candidate.weight,
                anchor_count=previous_state.anchor_count + 1,
                hp_sum=previous_state.hp_sum + candidate.value,
                previous_index=previous_index,
            )
            if _path_key(proposed) > _path_key(best):
                best = proposed
        states.append(best)

    end_index = max(
        range(len(nodes)),
        key=lambda item: (_path_key(states[item]), nodes[item].value, -item),
    )
    selected: dict[int, _HPCandidate] = {}
    while end_index is not None:
        candidate = nodes[end_index]
        selected[candidate.position] = candidate
        end_index = states[end_index].previous_index
    return selected


def _path_key(state: _HPPathState) -> tuple[int, int, int]:
    return state.weight, state.anchor_count, state.hp_sum


def _select_distinct_timers(observations: list[SceneObservation]) -> list[SceneObservation]:
    grouped: dict[int, list[SceneObservation]] = {}
    order: list[int] = []
    for observation in observations:
        timer = observation.raid.timer if observation.raid else ""
        # A normalized tick is defined by a *parsed displayed timer*.  Empty
        # or malformed OCR must stay as raw evidence, not become a synthetic
        # leading tick that changes entry HP.
        timer_ms = parse_raid_timer_ms(timer)
        if timer_ms is None:
            continue
        if timer_ms not in grouped:
            grouped[timer_ms] = []
            order.append(timer_ms)
        grouped[timer_ms].append(observation)
    selected: list[SceneObservation] = []
    for timer_ms in order:
        candidates = grouped[timer_ms]
        baseline_total = next((item.raid.boss_total_hp for item in candidates if item.raid and _valid_total(item.raid.boss_total_hp, item.raid.boss_remaining_hp)), None)
        selected.append(max(candidates, key=lambda item: _evidence_key(item, baseline_total)))
    return selected


def _evidence_key(observation: SceneObservation, canonical_total: int | None) -> tuple[int, int, int, int, int]:
    raid = observation.raid
    assert raid is not None
    valid_timer = int(parse_raid_timer_ms(raid.timer) is not None)
    valid_hp = int(raid.boss_remaining_hp is not None and raid.boss_remaining_hp >= 0)
    agrees = int(canonical_total is not None and raid.boss_total_hp == canonical_total)
    cost = int(raid.cost is not None)
    return valid_timer, valid_hp, agrees, cost, observation.frame_index


def _valid_total(total: int | None, remaining: int | None) -> bool:
    return total is not None and total > 0 and (remaining is None or total >= remaining)


def _raw_primary_total(observation: SceneObservation) -> int | None:
    """The total HP this frame's primary OCR actually read, if any."""
    evidence = _boss_hp_evidence(observation)
    if evidence is None or evidence.primary is None:
        return None
    parsed = _hp_evidence_value(evidence.primary.value)
    if parsed is None:
        return None
    remaining, total = parsed
    return total if remaining >= 0 and _valid_total(total, remaining) else None


def _consensus_total(values: list[int], config: RaidNormalizationConfig) -> int | None:
    if not values:
        return None
    current = values[0]
    for start in range(len(values)):
        window = values[start:start + config.total_consensus_window_ticks]
        candidate, count = Counter(window).most_common(1)[0]
        if count >= config.total_consensus_count:
            current = candidate
            break
    return current


def _canonical_total(observations: list[SceneObservation], config: RaidNormalizationConfig) -> int | None:
    """The team's total HP.

    The payload's ``boss_total_hp`` is the stateful tracker's *held* total.
    Its consensus is kept when at least one fresh primary reading in this team
    shows the same total, because the tracker's hold filters one-off digit
    garbage well.  When no fresh reading confirms it, the held total is stale
    (carried from a previous team or from a misread transition frame), and
    the consensus of the raw primary totals is used instead.  Artifacts
    without field evidence keep the held consensus.
    """
    held = _consensus_total(
        [
            obs.raid.boss_total_hp
            for obs in observations
            if obs.raid and _valid_total(obs.raid.boss_total_hp, obs.raid.boss_remaining_hp)
        ],
        config,
    )
    raw = [total for obs in observations if (total := _raw_primary_total(obs)) is not None]
    if not raw or (held is not None and held in raw):
        return held
    return _consensus_total(raw, config)


def _sustained_increase(values: list[int | None], position: int, previous: int, count: int) -> bool:
    run = values[position:position + count]
    return len(run) == count and all(value is not None and value > previous for value in run)


def _sustained_non_increasing(values: list[int | None], position: int, previous: int, count: int) -> bool:
    run = values[position:position + count]
    return len(run) == count and all(value is not None and value <= previous for value in run)


def _terminal_non_increasing(values: list[int | None], position: int, previous: int) -> bool:
    remaining = values[position:]
    return bool(remaining) and all(value is not None and value <= previous for value in remaining)


def _immediately_recovers(values: list[int | None], position: int, previous: int, window: int) -> bool:
    """Treat a digit-loss as isolated when it rebounds within confirmation span.

    OCR often emits one or two blank frames between the truncated number and
    its recovery, so looking only at the immediately following tick is not
    enough for sampled video artifacts.
    """
    return any(
        value is not None and value >= previous
        for value in values[position + 1:position + 1 + window]
    )


def _build_phases(teams: list[TeamSegmentSummary], config: RaidNormalizationConfig) -> list[RaidPhaseSummary]:
    ticks = [tick for team in teams for tick in team.raid_timeline]
    if not ticks:
        return []
    starts = [0]
    for index in range(1, len(ticks)):
        previous = ticks[index - 1].boss_remaining_hp
        candidate = ticks[index].boss_remaining_hp
        total = ticks[index].boss_total_hp_canonical
        sustained = [tick.boss_remaining_hp for tick in ticks[index:index + config.hp_confirmation_ticks]]
        if previous is None or candidate is None or total is None or len(sustained) < config.hp_confirmation_ticks:
            continue
        if not all(value is not None and value > previous for value in sustained):
            continue
        expected_entry = total
        # A real phase begins at (or very near) its new phase total.  This
        # blocks a short OCR digit-loss followed by recovery from turning into
        # a phase merely because the apparent increase is large.
        if candidate < expected_entry * 0.95:
            continue
        if previous <= total * config.phase_prior_remaining_ratio or candidate - previous >= total * config.phase_entry_ratio:
            starts.append(index)
    phases: list[RaidPhaseSummary] = []
    for phase_index, start in enumerate(starts, 1):
        end = starts[phase_index] - 1 if phase_index < len(starts) else len(ticks) - 1
        group = ticks[start:end + 1]
        total = group[0].boss_total_hp_canonical
        entry = next((tick.boss_remaining_hp for tick in group if tick.boss_remaining_hp is not None), None)
        exit_hp = next((tick.boss_remaining_hp for tick in reversed(group) if tick.boss_remaining_hp is not None), None)
        phases.append(RaidPhaseSummary(
            phase_index=phase_index, started_at_frame_index=group[0].frame_index,
            started_at_video_time_ms=group[0].video_time_ms, ended_at_frame_index=group[-1].frame_index,
            ended_at_video_time_ms=group[-1].video_time_ms, canonical_total_hp=total,
            entry_hp=entry, exit_hp=exit_hp,
            damage=entry - exit_hp if entry is not None and exit_hp is not None else None,
            evidence_status="observed",
        ))
    return phases


def _add_warning(warnings: list[str], warning: str) -> None:
    if warning not in warnings:
        warnings.append(warning)


__all__ = ["RaidNormalizationConfig", "aggregate_observations", "consolidate_result_episode"]
