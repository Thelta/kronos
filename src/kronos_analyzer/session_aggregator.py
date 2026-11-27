from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import logging
import re
from typing import Any, Literal

from .character_select import StudentResult, is_mode_badge_student, mode_student_id
from .config import CHARACTER_SELECT_CONFIG
from .formation_frames import DeployedRunSelection, select_deployed_run
from .student_names import load_student_names, resolve_name
from .raid import RaidResult, RaidSkillResult
from .result import ResultOutcome, ResultSceneResult

SceneName = Literal[
    "character_select",
    "raid",
    "raid_pause",
    "raid_notification",
    "result",
]
TransitionKind = Literal[
    "initial",
    "scene_boundary",
    "confirmed_timer_reset",
    "timer_reset",
    "timer_reset_with_non_raid_gap",
]
RaidFieldSource = Literal["primary", "fallback", "held_last_valid", "missing", "classifier"]

TEAM_RESET_THRESHOLD_MS = 3000
TEAM_SKILL_IDENTITY_LIMIT = 6
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RaidFieldCandidateEvidence:
    value: Any
    confidence: float | None
    issue: str | None
    lines: tuple[dict[str, Any], ...] = ()


@dataclass(frozen=True)
class RaidFieldEvidence:
    primary: RaidFieldCandidateEvidence
    fallback: RaidFieldCandidateEvidence | None
    selected_source: RaidFieldSource
    final_value: Any


@dataclass(frozen=True)
class SceneObservation:
    frame_index: int
    video_time_ms: int
    scene: SceneName
    students: list[StudentResult] | None = None
    raid: RaidResult | None = None
    result: ResultSceneResult | None = None
    raid_field_evidence: dict[str, RaidFieldEvidence] | None = None
    ocr_lines: tuple[Any, ...] = ()
    ocr_evidence_available: bool = False
    attempt_index: int | None = None
    team_index: int | None = None
    team_transition_kind: str | None = None
    timer_validation_status: str | None = None
    timer_resolution_method: str | None = None
    timer_reset_status: str | None = None
    scene_diagnostics: dict[str, Any] | None = None
    # character_select only: selected 部隊 tab (1-4), None when unknown or
    # when the payload predates tab detection.
    selected_squad: int | None = None


@dataclass
class RaidTimelineSample:
    frame_index: int
    video_time_ms: int
    raid_timer_text: str
    raid_timer_ms: int | None
    raid_elapsed_ms: int | None
    boss_remaining_hp: int | None
    boss_total_hp_observed: int | None
    boss_total_hp_canonical: int | None
    cost: int | None
    session_damage: int | None
    segment_damage: int | None
    # The fields below are populated by the artifact normalizer.  They remain
    # optional so the lightweight live-session aggregator keeps its old API.
    raw_boss_remaining_hp: int | None = None
    raw_boss_total_hp: int | None = None
    hp_evidence_status: str | None = None
    phase_index: int | None = None
    team_damage: int | None = None
    attempt_damage: int | None = None
    timer_evidence_status: str | None = None
    # The cost gauge's raw fill level, a float, as read by the newer gauge
    # reader.  It is carried alongside -- never merged into -- the integer
    # ``cost`` above: the two are independent readings of the same bar and the
    # point of keeping both is to be able to compare them.  Optional with a
    # default because only artifacts written by the new reader have it; every
    # older artifact and the live-session aggregator leave it None.
    cost_gauge_raw: float | None = None
    # Downstream corrections never overwrite either measurement above.
    cost_resolved: float | None = None
    cost_source: str | None = None
    cost_correction_reason: str | None = None
    cost_safe_for_inference: bool = False
    groggy: float | None = None
    extras: dict[str, Any] | None = None


@dataclass(frozen=True)
class SkillIdentitySummary:
    rank: int
    skill_card_id: str
    character_id: str | None
    frame_count: int
    best_similarity: float
    mean_similarity: float
    evidence_period_count: int
    raised_period_count: int
    longest_run_frames: int
    raised_frame_count: int


@dataclass(frozen=True)
class SkillIdentityRunSummary:
    x_slot: int
    skill_card_id: str
    character_id: str | None
    started_at_frame_index: int
    ended_at_frame_index: int
    frame_count: int
    best_similarity: float
    mean_similarity: float


@dataclass(frozen=True)
class BrightnessPeriodSummary:
    period_index: int
    started_at_frame_index: int
    started_at_video_time_ms: int
    ended_at_frame_index: int
    ended_at_video_time_ms: int
    dark_started_at_frame_index: int | None
    dark_started_at_video_time_ms: int | None
    recovered_at_frame_index: int | None
    recovered_at_video_time_ms: int | None
    completed: bool
    raised_x_slot: int | None
    raised_skill_card_id: str | None
    identity_runs: list[SkillIdentityRunSummary]


@dataclass
class TeamSegmentSummary:
    segment_index: int
    segment_label: str
    identity: None
    identity_source: None
    started_at_frame_index: int
    started_at_video_time_ms: int
    ended_at_frame_index: int
    ended_at_video_time_ms: int
    raid_start_timer_text: str | None
    raid_end_timer_text: str | None
    raid_timeline: list[RaidTimelineSample]
    best_segment_damage: int | None
    final_segment_damage: int | None
    transition_from_previous: TransitionKind
    students: list[StudentResult] | None = None
    skill_identities: list[SkillIdentitySummary] | None = None
    brightness_periods: list[BrightnessPeriodSummary] | None = None
    result_outcome: ResultOutcome | None = None
    result_battle_time_ms: int | None = None
    result_frame_index: int | None = None
    result_video_time_ms: int | None = None
    entry_hp: int | None = None
    exit_hp: int | None = None
    total_hp: int | None = None
    damage: int | None = None
    warnings: list[str] | None = None
    # Immutable thumbnail evidence assigned after normalization.  It is kept
    # separate from ``students`` because thumbnail and character-select data
    # have different provenance and slot geometry.
    thumbnail_team: Any | None = None
    # How the roster's select frames were chosen (deployed squad, frames used,
    # outside the deployed run, dropped by 参加不可 badges); None without a
    # select group.
    roster_frames: dict[str, Any] | None = None


@dataclass
class RaidPhaseSummary:
    phase_index: int
    started_at_frame_index: int
    started_at_video_time_ms: int
    ended_at_frame_index: int
    ended_at_video_time_ms: int
    canonical_total_hp: int | None
    entry_hp: int | None
    exit_hp: int | None
    damage: int | None
    completion_inferred: bool = False
    evidence_status: str | None = None


@dataclass
class SessionSummary:
    started_at_frame_index: int
    started_at_video_time_ms: int
    ended_at_frame_index: int
    ended_at_video_time_ms: int
    resolved_phases: list[SceneName]
    team_segments: list[TeamSegmentSummary]
    session_best_damage: int | None
    session_final_damage: int | None
    ranking_point: int | None
    result_battle_time_ms: int | None
    result_video_time_ms: int | None
    warnings: list[str]
    # A result is a point event.  Keep its frame anchor alongside its video
    # time so downstream artifacts can seek while retaining local evidence.
    result_frame_index: int | None = None
    attempt_index: int = 1
    result_outcome: ResultOutcome | None = None
    attempt_status: str = "incomplete"
    total_known_team_battle_time_ms: int | None = None
    completion_inferred: bool = False
    raid_phases: list[RaidPhaseSummary] | None = None
    normalized_timeline: list[RaidTimelineSample] | None = None

    @property
    def teams(self) -> list[TeamSegmentSummary]:
        """Explicit alias used by normalized attempt consumers."""
        return self.team_segments


def _load_student_names() -> list[str]:
    return load_student_names()


def _resolve_name(raw_name: str, known_names: list[str]) -> str:
    return resolve_name(raw_name, known_names)


def _select_observations_with_students(observations: list[SceneObservation]) -> list[SceneObservation]:
    return [obs for obs in observations if obs.scene == "character_select" and obs.students]


def _deployed_run(observations: list[SceneObservation] | None) -> DeployedRunSelection[SceneObservation]:
    """Frames of the squad actually deployed (see ``select_deployed_run``).

    Every select frame of the group takes part -- including frames without
    student rows, whose tab reading still marks squad switches and editing.
    """
    ordered = sorted(
        (obs for obs in observations or [] if obs.scene == "character_select"),
        key=lambda obs: obs.frame_index,
    )
    return select_deployed_run(ordered)


def _roster_frame_counts(selection: DeployedRunSelection[SceneObservation]) -> dict[str, Any]:
    return {
        "deployed_squad": selection.deployed_squad,
        "tab_known": selection.tab_known,
        "frames_used": selection.used_count,
        "frames_outside_deployed_run": selection.outside_run_count,
        "frames_dropped_by_badges": selection.badge_dropped_count,
    }


def _character_select_warnings(observations: list[SceneObservation] | None) -> list[str]:
    """Roster-selection warnings for one select group.

    ``character_select_all_ineligible``: student frames were considered but
    every one showed a "参加不可" badge.  Distinguishes "the select screen only
    ever showed a used squad" from "no select screen was seen", which both
    leave the team without a roster.

    ``character_select_badge_in_deployed_run``: the tab-selected deployed run
    still had badge-flagged frames -- the game forbids deploying such a squad,
    so a tab or badge was misread.
    """
    selection = _deployed_run(observations)
    warnings: list[str] = []
    if selection.all_ineligible:
        warnings.append("character_select_all_ineligible")
    if selection.badge_in_deployed_run:
        warnings.append("character_select_badge_in_deployed_run")
    return warnings


def _aggregate_students(observations: list[SceneObservation]) -> list[StudentResult]:
    # Only the last continuous run of the deployed 部隊 tab is pooled, and
    # frames there showing any "参加不可" slot are dropped whole before the
    # per-slot vote (see formation_frames).
    cs_observations = [obs for obs in _deployed_run(observations).frames if obs.students]
    if not cs_observations:
        return []

    known_names = _load_student_names()

    # Collect per-slot data across all frames
    slot_data: dict[int, list[StudentResult]] = {}
    for obs in cs_observations:
        for student in obs.students:
            resolved = StudentResult(
                slot_index=student.slot_index,
                name=_resolve_name(student.name, known_names),
                level=student.level,
                star_yellow=student.star_yellow,
                star_blue=student.star_blue,
                raw_name=student.raw_name or student.name,
                mode=student.mode,
            )
            slot_data.setdefault(student.slot_index, []).append(resolved)

    # Majority vote per slot
    aggregated: list[StudentResult] = []
    for slot_index in sorted(slot_data):
        entries = slot_data[slot_index]

        name_counts: Counter[str] = Counter()
        level_counts: Counter[str] = Counter()
        yellow_counts: Counter[str] = Counter()
        blue_counts: Counter[str] = Counter()
        raw_name_counts: Counter[str] = Counter()

        for entry in entries:
            if entry.name:
                name_counts[entry.name] += 1
            if entry.level:
                level_counts[entry.level] += 1
            if entry.star_yellow:
                yellow_counts[entry.star_yellow] += 1
            if entry.star_blue:
                blue_counts[entry.star_blue] += 1
            if entry.raw_name:
                raw_name_counts[entry.raw_name] += 1

        best_name = name_counts.most_common(1)[0][0] if name_counts else ""
        best_level = level_counts.most_common(1)[0][0] if level_counts else ""
        best_yellow = yellow_counts.most_common(1)[0][0] if yellow_counts else None
        best_blue = blue_counts.most_common(1)[0][0] if blue_counts else None
        best_raw_name = raw_name_counts.most_common(1)[0][0] if raw_name_counts else best_name

        aggregated.append(StudentResult(
            slot_index=slot_index,
            name=best_name,
            level=best_level,
            star_yellow=best_yellow,
            star_blue=best_blue,
            raw_name=best_raw_name,
            mode=(mode := _latest_read_mode(entries, best_name)),
            student_id=mode_student_id(best_name, mode, CHARACTER_SELECT_CONFIG),
        ))

    return aggregated


def _latest_read_mode(entries: list[StudentResult], name: str) -> int | None:
    """Mode of a two-mode student as it stood at deployment.

    The player can switch the mode on the select screen, so frames are not
    voted: the mode comes from the latest frame (``entries`` are in frame
    order) that passes the gate -- its 「N番」 tag was read and the slot
    shows the voted student.  Frames with an unread tag are skipped, never
    taken as evidence.  None when no frame passes.
    """
    for entry in reversed(entries):
        if entry.mode is not None and entry.name == name:
            return entry.mode
    return None


def aggregate_session(
    observations: list[SceneObservation],
    *,
    attempt_index: int = 1,
) -> SessionSummary | None:
    ordered = sorted(observations, key=lambda item: item.frame_index)

    raid_started = False
    result_observation: SceneObservation | None = None
    pending_new_cycle = False
    pending_non_raid_gap = False
    warnings: list[str] = []
    canonical_total_hp: int | None = None
    first_raid_video_time_ms: int | None = None

    team_segments: list[TeamSegmentSummary] = []
    current_segment: TeamSegmentSummary | None = None
    first_character_select_before_raid: SceneObservation | None = None
    first_raid_observation: SceneObservation | None = None

    # Per-segment character_select grouping
    pending_cs_group: list[SceneObservation] = []
    closed_cs_group: list[SceneObservation] | None = None

    for observation in ordered:
        if observation.scene in {"raid_pause", "raid_notification"}:
            continue

        if observation.scene == "character_select":
            pending_cs_group.append(observation)
            if not raid_started:
                if first_character_select_before_raid is None:
                    first_character_select_before_raid = observation
            elif raid_started:
                pending_non_raid_gap = True
            continue

        # Non-character_select scene: close the pending cs group if any
        if pending_cs_group:
            closed_cs_group = pending_cs_group
            pending_cs_group = []

        if observation.scene == "result":
            if raid_started:
                result_observation = observation
                pending_new_cycle = True
            continue

        if observation.scene != "raid":
            if raid_started:
                pending_non_raid_gap = True
            continue

        if observation.raid is None:
            continue

        if not raid_started:
            raid_started = True
            first_raid_observation = observation
            first_raid_video_time_ms = observation.video_time_ms
            current_segment = _start_segment(
                segment_index=1,
                observation=observation,
                transition="initial",
            )
            for warning in _attach_students(current_segment, closed_cs_group):
                _add_warning(warnings, warning)
            closed_cs_group = None
            team_segments.append(current_segment)

        new_sample = _build_raid_sample(
            observation=observation,
            first_raid_video_time_ms=first_raid_video_time_ms,
        )

        if canonical_total_hp is None and new_sample.boss_total_hp_observed is not None:
            canonical_total_hp = new_sample.boss_total_hp_observed

        if (
            canonical_total_hp is not None
            and new_sample.boss_total_hp_observed is not None
            and new_sample.boss_total_hp_observed != canonical_total_hp
        ):
            _add_warning(warnings, "inconsistent_boss_total_hp")

        if pending_new_cycle or _should_start_new_segment(current_segment, new_sample):
            previous_segment = current_segment
            if pending_new_cycle:
                transition: TransitionKind = "timer_reset_with_non_raid_gap"
            elif pending_non_raid_gap:
                transition = "timer_reset_with_non_raid_gap"
            else:
                transition = "timer_reset"
            current_segment = _start_segment(
                segment_index=len(team_segments) + 1,
                observation=observation,
                transition=transition,
            )
            for warning in _attach_students(current_segment, closed_cs_group):
                _add_warning(warnings, warning)
            closed_cs_group = None
            team_segments.append(current_segment)
            logger.info(
                "Detected team reset: new_segment=%s at frame=%d time_ms=%d previous_timer=%s new_timer=%s transition=%s",
                current_segment.segment_label,
                observation.frame_index,
                observation.video_time_ms,
                previous_segment.raid_timeline[-1].raid_timer_text if previous_segment is not None and previous_segment.raid_timeline else "",
                new_sample.raid_timer_text,
                current_segment.transition_from_previous,
            )
            pending_new_cycle = False

        pending_non_raid_gap = False
        _append_or_replace_sample(current_segment, new_sample)

    if not team_segments:
        return None

    has_any_students = any(seg.students is not None for seg in team_segments)
    if not has_any_students:
        _add_warning(warnings, "missing_character_select")

    if result_observation is None:
        _add_warning(warnings, "missing_result_scene")
        _add_warning(warnings, "raid_not_finished")
        last_sample = team_segments[-1].raid_timeline[-1]
        logger.info(
            "Finalizing session from raid tail at frame=%d time_ms=%d due to missing result scene",
            last_sample.frame_index,
            last_sample.video_time_ms,
        )
    else:
        logger.info(
            "Finalizing session from result scene at frame=%d time_ms=%d",
            result_observation.frame_index,
            result_observation.video_time_ms,
        )

    _finalize_segments(team_segments, canonical_total_hp)
    _attach_skill_identity_summaries(team_segments, ordered)

    started_at = first_character_select_before_raid or first_raid_observation
    if started_at is None:
        return None

    if result_observation is not None:
        ended_at_frame_index = result_observation.frame_index
        ended_at_video_time_ms = result_observation.video_time_ms
    else:
        last_sample = team_segments[-1].raid_timeline[-1]
        ended_at_frame_index = last_sample.frame_index
        ended_at_video_time_ms = last_sample.video_time_ms

    resolved_phases: list[SceneName] = []
    if first_character_select_before_raid is not None:
        resolved_phases.append("character_select")
    resolved_phases.append("raid")
    if result_observation is not None:
        resolved_phases.append("result")

    return SessionSummary(
        started_at_frame_index=started_at.frame_index,
        started_at_video_time_ms=started_at.video_time_ms,
        ended_at_frame_index=ended_at_frame_index,
        ended_at_video_time_ms=ended_at_video_time_ms,
        resolved_phases=resolved_phases,
        team_segments=team_segments,
        session_best_damage=_max_or_none(
            sample.session_damage
            for segment in team_segments
            for sample in segment.raid_timeline
        ),
        session_final_damage=_last_non_none(
            sample.session_damage
            for segment in team_segments
            for sample in segment.raid_timeline
        ),
        ranking_point=result_observation.result.ranking_point if result_observation is not None and result_observation.result is not None else None,
        result_battle_time_ms=(
            result_observation.result.battle_time_ms
            if result_observation is not None and result_observation.result is not None
            else None
        ),
        result_video_time_ms=result_observation.video_time_ms if result_observation is not None else None,
        warnings=warnings,
        result_frame_index=result_observation.frame_index if result_observation is not None else None,
        attempt_index=attempt_index,
        result_outcome=(
            result_observation.result.outcome
            if result_observation is not None and result_observation.result is not None
            else None
        ),
    )


def parse_raid_timer_ms(text: str) -> int | None:
    if not isinstance(text, str) or re.fullmatch(r"\d{2}:\d{2}\.\d{3}", text) is None:
        return None
    minutes = int(text[:2])
    seconds = int(text[3:5])
    millis = int(text[6:])
    if seconds >= 60:
        return None
    return (minutes * 60_000) + (seconds * 1000) + millis


def _attach_students(
    segment: TeamSegmentSummary,
    cs_group: list[SceneObservation] | None,
) -> list[str]:
    """Attach the voted roster; return the group's roster-selection warnings."""
    if not cs_group:
        return []
    students = _aggregate_students(cs_group)
    segment.students = students if students else None
    segment.roster_frames = _roster_frame_counts(_deployed_run(cs_group))
    warnings = _character_select_warnings(cs_group)
    if any(
        student.mode is None and is_mode_badge_student(student.name, CHARACTER_SELECT_CONFIG)
        for student in students
    ):
        # A two-mode student was deployed but no frame read its 「N番」 tag.
        warnings.append("character_select_mode_unread")
    return warnings


def _start_segment(
    *,
    segment_index: int,
    observation: SceneObservation,
    transition: TransitionKind,
) -> TeamSegmentSummary:
    return TeamSegmentSummary(
        segment_index=segment_index,
        segment_label=f"team_{segment_index}",
        identity=None,
        identity_source=None,
        started_at_frame_index=observation.frame_index,
        started_at_video_time_ms=observation.video_time_ms,
        ended_at_frame_index=observation.frame_index,
        ended_at_video_time_ms=observation.video_time_ms,
        raid_start_timer_text=None,
        raid_end_timer_text=None,
        raid_timeline=[],
        best_segment_damage=None,
        final_segment_damage=None,
        transition_from_previous=transition,
    )


def _build_raid_sample(
    *,
    observation: SceneObservation,
    first_raid_video_time_ms: int | None,
) -> RaidTimelineSample:
    raid = observation.raid
    timer_text = raid.timer if raid is not None else ""
    timer_ms = parse_raid_timer_ms(timer_text)
    raid_elapsed_ms = None
    if first_raid_video_time_ms is not None:
        raid_elapsed_ms = observation.video_time_ms - first_raid_video_time_ms
    return RaidTimelineSample(
        frame_index=observation.frame_index,
        video_time_ms=observation.video_time_ms,
        raid_timer_text=timer_text,
        raid_timer_ms=timer_ms,
        raid_elapsed_ms=raid_elapsed_ms,
        boss_remaining_hp=raid.boss_remaining_hp if raid is not None else None,
        boss_total_hp_observed=raid.boss_total_hp if raid is not None else None,
        boss_total_hp_canonical=None,
        cost=raid.cost if raid is not None else None,
        session_damage=None,
        segment_damage=None,
    )


def _should_start_new_segment(
    segment: TeamSegmentSummary | None,
    new_sample: RaidTimelineSample,
) -> bool:
    if segment is None or not segment.raid_timeline:
        return False
    previous_sample = segment.raid_timeline[-1]
    if previous_sample.raid_timer_ms is None or new_sample.raid_timer_ms is None:
        return False
    return (new_sample.raid_timer_ms - previous_sample.raid_timer_ms) >= TEAM_RESET_THRESHOLD_MS


def _append_or_replace_sample(
    segment: TeamSegmentSummary,
    new_sample: RaidTimelineSample,
) -> None:
    if segment.raid_timeline and segment.raid_timeline[-1].raid_timer_text == new_sample.raid_timer_text:
        previous_sample = segment.raid_timeline[-1]
        if _should_replace_duplicate(previous_sample, new_sample):
            segment.raid_timeline[-1] = new_sample
            segment.ended_at_frame_index = new_sample.frame_index
            segment.ended_at_video_time_ms = new_sample.video_time_ms
        return

    segment.raid_timeline.append(new_sample)
    if segment.raid_start_timer_text is None:
        segment.raid_start_timer_text = new_sample.raid_timer_text or None
    segment.raid_end_timer_text = new_sample.raid_timer_text or segment.raid_end_timer_text
    segment.ended_at_frame_index = new_sample.frame_index
    segment.ended_at_video_time_ms = new_sample.video_time_ms


def _should_replace_duplicate(previous_sample: RaidTimelineSample, new_sample: RaidTimelineSample) -> bool:
    previous_score = _sample_quality_score(previous_sample)
    new_score = _sample_quality_score(new_sample)
    return new_score >= previous_score


def _sample_quality_score(sample: RaidTimelineSample) -> tuple[int, int, int, int]:
    has_timer = int(sample.raid_timer_ms is not None)
    has_any_hp = int(sample.boss_remaining_hp is not None or sample.boss_total_hp_observed is not None)
    has_both_hp = int(sample.boss_remaining_hp is not None and sample.boss_total_hp_observed is not None)
    has_cost = int(sample.cost is not None)
    return has_timer, has_any_hp, has_both_hp, has_cost


def _finalize_segments(
    team_segments: list[TeamSegmentSummary],
    canonical_total_hp: int | None,
) -> None:
    for segment in team_segments:
        for sample in segment.raid_timeline:
            sample.boss_total_hp_canonical = canonical_total_hp
            if canonical_total_hp is not None and sample.boss_remaining_hp is not None:
                sample.session_damage = canonical_total_hp - sample.boss_remaining_hp

        segment_baseline_damage: int | None = None
        for sample in segment.raid_timeline:
            if sample.session_damage is None:
                continue
            if segment_baseline_damage is None:
                segment_baseline_damage = sample.session_damage
            sample.segment_damage = sample.session_damage - segment_baseline_damage

        segment.best_segment_damage = _max_or_none(sample.segment_damage for sample in segment.raid_timeline)
        segment.final_segment_damage = _last_non_none(sample.segment_damage for sample in segment.raid_timeline)
        if segment.raid_start_timer_text is None and segment.raid_timeline:
            segment.raid_start_timer_text = segment.raid_timeline[0].raid_timer_text or None
        if segment.raid_timeline:
            segment.raid_end_timer_text = segment.raid_timeline[-1].raid_timer_text or segment.raid_end_timer_text


def _attach_skill_identity_summaries(
    team_segments: list[TeamSegmentSummary],
    observations: list[SceneObservation],
) -> None:
    for segment in team_segments:
        raid_observations = [
            observation
            for observation in observations
            if observation.scene == "raid"
            and observation.raid is not None
            and segment.started_at_frame_index
            <= observation.frame_index
            <= segment.ended_at_frame_index
        ]
        period_groups = _split_brightness_periods(raid_observations)
        periods = [
            _build_brightness_period(index, group, completed)
            for index, (group, completed) in enumerate(period_groups, start=1)
        ]
        segment.brightness_periods = periods or None

        per_identity: dict[str, dict[str, Any]] = {}
        for period, (period_observations, _) in zip(
            periods, period_groups, strict=True
        ):
            for run in period.identity_runs:
                stats = per_identity.setdefault(
                    run.skill_card_id,
                    {
                        "character_id": run.character_id,
                        "frame_count": 0,
                        "similarity_sum": 0.0,
                        "best_similarity": run.best_similarity,
                        "longest_run_frames": 0,
                        "periods": set(),
                        "raised_periods": set(),
                        "raised_frame_count": 0,
                    },
                )
                stats["frame_count"] += run.frame_count
                stats["similarity_sum"] += run.mean_similarity * run.frame_count
                stats["longest_run_frames"] = max(
                    stats["longest_run_frames"], run.frame_count
                )
                stats["periods"].add(period.period_index)
                if run.best_similarity > stats["best_similarity"]:
                    stats["best_similarity"] = run.best_similarity
                    stats["character_id"] = run.character_id

            raised_counts: Counter[str] = Counter()
            for observation in period_observations:
                for skill in observation.raid.skills:
                    if skill.raised_flag and skill.skill_card_id is not None:
                        raised_counts[skill.skill_card_id] += 1
            for identity, frame_count in raised_counts.items():
                stats = per_identity.get(identity)
                if stats is None:
                    continue
                stats["raised_periods"].add(period.period_index)
                stats["raised_frame_count"] += frame_count

        ranked = sorted(
            per_identity.items(),
            key=lambda item: (
                -len(item[1]["raised_periods"]),
                -int(item[1]["longest_run_frames"]),
                -int(item[1]["frame_count"]),
                -(float(item[1]["similarity_sum"]) / int(item[1]["frame_count"])),
                item[0],
            ),
        )[:TEAM_SKILL_IDENTITY_LIMIT]
        segment.skill_identities = [
            SkillIdentitySummary(
                rank=rank,
                skill_card_id=identity,
                character_id=(
                    str(stats["character_id"])
                    if stats["character_id"] is not None
                    else None
                ),
                frame_count=int(stats["frame_count"]),
                best_similarity=float(stats["best_similarity"]),
                mean_similarity=(
                    float(stats["similarity_sum"]) / int(stats["frame_count"])
                ),
                evidence_period_count=len(stats["periods"]),
                raised_period_count=len(stats["raised_periods"]),
                longest_run_frames=int(stats["longest_run_frames"]),
                raised_frame_count=int(stats["raised_frame_count"]),
            )
            for rank, (identity, stats) in enumerate(ranked, start=1)
        ] or None


def _split_brightness_periods(
    observations: list[SceneObservation],
) -> list[tuple[list[SceneObservation], bool]]:
    periods: list[tuple[list[SceneObservation], bool]] = []
    current: list[SceneObservation] = []
    for observation in observations:
        current.append(observation)
        if observation.raid is not None and observation.raid.brightness_recovery_triggered:
            periods.append((current, True))
            current = []
    if current:
        periods.append((current, False))
    return periods


def _build_brightness_period(
    period_index: int,
    observations: list[SceneObservation],
    completed: bool,
) -> BrightnessPeriodSummary:
    first = observations[0]
    last = observations[-1]
    dark_start = next(
        (
            observation
            for observation in observations
            if observation.raid is not None
            and (
                observation.raid.brightness_darkened_triggered
                or observation.raid.brightness_state == "dark"
            )
        ),
        None,
    )
    recovery = next(
        (
            observation
            for observation in reversed(observations)
            if observation.raid is not None
            and observation.raid.brightness_recovery_triggered
        ),
        None,
    )
    runs = _build_identity_runs(observations)
    raised_skills = [
        skill
        for observation in observations
        if observation.raid is not None
        for skill in observation.raid.skills
        if skill.raised_flag and skill.x_slot is not None
    ]
    raised_x_slot: int | None = None
    raised_identity: str | None = None
    if raised_skills:
        slot_counts = Counter(skill.x_slot for skill in raised_skills)
        raised_x_slot = min(
            slot_counts,
            key=lambda slot: (
                -slot_counts[slot],
                -sum(
                    skill.raised_offset_ratio or 0.0
                    for skill in raised_skills
                    if skill.x_slot == slot
                ),
                slot,
            ),
        )
        identity_candidates = [
            skill
            for skill in raised_skills
            if skill.x_slot == raised_x_slot and skill.skill_card_id is not None
        ]
        if identity_candidates:
            identity_counts = Counter(
                skill.skill_card_id for skill in identity_candidates
            )
            raised_identity = min(
                identity_counts,
                key=lambda identity: (
                    -identity_counts[identity],
                    -sum(
                        skill.similarity or 0.0
                        for skill in identity_candidates
                        if skill.skill_card_id == identity
                    ),
                    identity,
                ),
            )

    return BrightnessPeriodSummary(
        period_index=period_index,
        started_at_frame_index=first.frame_index,
        started_at_video_time_ms=first.video_time_ms,
        ended_at_frame_index=last.frame_index,
        ended_at_video_time_ms=last.video_time_ms,
        dark_started_at_frame_index=dark_start.frame_index if dark_start else None,
        dark_started_at_video_time_ms=dark_start.video_time_ms if dark_start else None,
        recovered_at_frame_index=recovery.frame_index if recovery else None,
        recovered_at_video_time_ms=recovery.video_time_ms if recovery else None,
        completed=completed,
        raised_x_slot=raised_x_slot,
        raised_skill_card_id=raised_identity,
        identity_runs=runs,
    )


def _build_identity_runs(
    observations: list[SceneObservation],
) -> list[SkillIdentityRunSummary]:
    finished: list[SkillIdentityRunSummary] = []
    active: dict[int, dict[str, Any]] = {}

    def finish(slot: int) -> None:
        run = active.pop(slot)
        finished.append(
            SkillIdentityRunSummary(
                x_slot=slot,
                skill_card_id=run["skill_card_id"],
                character_id=run["character_id"],
                started_at_frame_index=run["started_at_frame_index"],
                ended_at_frame_index=run["ended_at_frame_index"],
                frame_count=run["frame_count"],
                best_similarity=run["best_similarity"],
                mean_similarity=run["similarity_sum"] / run["frame_count"],
            )
        )

    for observation in observations:
        current = {
            skill.x_slot: skill
            for skill in observation.raid.skills
            if skill.selected
            and not skill.empty_flag
            and skill.x_slot is not None
            and skill.skill_card_id is not None
            and skill.similarity is not None
        }
        for slot in list(active):
            skill = current.get(slot)
            if skill is None or skill.skill_card_id != active[slot]["skill_card_id"]:
                finish(slot)
        for slot, skill in current.items():
            if slot not in active:
                active[slot] = {
                    "skill_card_id": skill.skill_card_id,
                    "character_id": skill.character_id,
                    "started_at_frame_index": observation.frame_index,
                    "ended_at_frame_index": observation.frame_index,
                    "frame_count": 0,
                    "similarity_sum": 0.0,
                    "best_similarity": skill.similarity,
                }
            run = active[slot]
            run["ended_at_frame_index"] = observation.frame_index
            run["frame_count"] += 1
            run["similarity_sum"] += skill.similarity
            if skill.similarity > run["best_similarity"]:
                run["best_similarity"] = skill.similarity
                run["character_id"] = skill.character_id

    for slot in list(active):
        finish(slot)
    return sorted(
        finished,
        key=lambda run: (run.started_at_frame_index, run.x_slot, run.skill_card_id),
    )


def _add_warning(warnings: list[str], warning: str) -> None:
    if warning not in warnings:
        warnings.append(warning)


def _last_non_none(values) -> int | None:
    last_value: int | None = None
    for value in values:
        if value is not None:
            last_value = value
    return last_value


def _max_or_none(values) -> int | None:
    filtered = [value for value in values if value is not None]
    return max(filtered) if filtered else None
