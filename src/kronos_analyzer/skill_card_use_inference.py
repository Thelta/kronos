"""Change-first, pure-Python inference of raid skill-card uses.

Occupancies and deductions are evidence, not uses. Every transition survives in
our diagnostics; only a supported, unambiguous decision becomes a public use.
"""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict, deque
from dataclasses import asdict, dataclass, field, replace
from functools import lru_cache
from pathlib import Path
import math
import statistics
from typing import Collection, Iterable, Literal, Mapping, Sequence

from .analysis_reader import load_auto_goldness, load_dim_spans, load_video_analysis
from .burst_sampling import DimSpan, load_auto_button_config
from .config import RAID_SKILL_CONFIG
from .cost_correction import (
    ResolvedCostPoint, resolve_scene_observation_costs,
)
from .phase_normalization import aggregate_observations
from .session_aggregator import SceneObservation, SessionSummary, parse_raid_timer_ms
from .stateful_cards import FamilyState, StatefulCardCatalog

SKILL_USE_ALGORITHM_VERSION = "change-first-v14-free-cards-cannot-pay"


@dataclass(frozen=True, slots=True)
class SkillCardUseInferenceConfig:
    identity_confirmation_window_ms: int = 1_000
    identity_min_observations: int = 3
    # Scenes during which game time is frozen. Time they cover does not count
    # toward the identity confirmation window (players pause-step to time skills).
    pause_scenes: tuple[str, ...] = ("raid_pause", "raid_notification")
    cost_confirmation_window_ms: int = 800
    cost_min_value: int = -5
    cost_max_value: int = 11
    cost_min_observations: int = 2
    # Trusted cost readings further apart than this start a new continuity run, so
    # a drop is never measured across a long stretch of unreadable frames.
    # Readings come every ~83 ms (12 fps); 1000 ms tolerates a dozen lost frames.
    cost_max_gap_ms: int = 1_000
    raised_group_gap_ms: int = 400
    position_only_proximity_ms: int = 1_000
    skill_recognition_fps: int = 5
    # Copy status is part of card identity. Between the two thresholds the
    # same card keeps its current copy status, so a transient frame cannot flip it.
    copy_on_probability: float = 0.8
    copy_off_probability: float = 0.2
    # A weak-state observation may continue the current card but never replace
    # it. Off by default: flash is also the normal arrival and form-change highlight.
    weak_native_states: tuple[str, ...] = ()
    # Below this similarity a crop is treated as a gap. Calibrated for the native
    # skill model on 6wAdicaJYZs: exit-animation crops scored <= 0.43 after
    # roster reconciliation, real cards >= 0.62; 0.55-0.65 scored identically.
    min_identity_similarity: float | None = 0.55
    # Card families whose versions are one card in the hand and whose variant
    # comes from a state machine (data/stateful_cards.json). "rio" credits
    # copy uses to the copied ally's family. Empty disables all of it.
    stateful_families: tuple[str, ...] = ("aris_armed", "hina_dress", "toki", "rio",
                                          "kisaki_swimsuit", "ibuki_swimsuit")
    # A card still in its slot this long (game time) after a spend stayed: a
    # stateful card's spend is then in place, and no card paid it by leaving.
    # On 6wAdicaJYZs every reviewed normal card was gone within 0.48 s.
    in_place_min_persistence_ms: int = 1_500
    # Families whose versions the skill model tells apart reliably. For them a
    # raise followed by the next version clearly arriving proves an in-place use
    # without a spend (Hina's 0-cost notes). Aris's versions differ by a few
    # pixels and are misread at high similarity, so she needs a spend.
    # Ibuki (Swimsuit)'s 0-cost first EX is only ever seen this way.
    in_place_label_families: tuple[str, ...] = ("hina_dress", "toki", "ibuki_swimsuit")
    in_place_arrival_similarity: float = 0.85
    # Families walked before ownership (their state never depends on who
    # paid). An EX is cast when a screen dim ends, so a dim on the card times
    # their 0-cost in-place uses: Hina's notes are redrawn ~2.3 s after the
    # cast, often after the player has raised the card again.
    cast_dim_families: tuple[str, ...] = ("hina_dress", "ibuki_swimsuit")
    # A card with a shuffle_out timer that leaves this close to its expiry
    # timed out: no use. Uncalibrated (design value). The timer counts game
    # time outside screen dims: holding a card to target slows the battle
    # (S90 Hina songs outlast 10.5 s only through 5-8 s holds).
    timer_expiry_tolerance_ms: int = 1_500
    # AUTO plays cards without raising them. When on, AUTO stretches from
    # frame_luma.auto_goldness let three weaker kinds of evidence stand in for
    # the missing raise (see _auto_* helpers). Uncalibrated: no reviewed AUTO footage yet.
    use_auto_state: bool = False
    # AUTO on/off flickers shorter than this are ignored.
    auto_min_span_ms: int = 500
    # Spend to replacement onset on 6wAdicaJYZs cost-owned uses: median 400 ms, p95 1000 ms.
    auto_replacement_window_ms: int = 1_000
    # A use owns the screen dim whose end is within this of its time. On
    # 6wAdicaJYZs, 181 of 187 uses land 16-150 ms after their dim ends (cost is
    # read a few frames later); the rest sit 550 ms or 3+ s from any dim.
    dim_match_tolerance_ms: int = 500
    # A use with no spend is free (cost_reduction 0) only if the cost was
    # watched, unbroken and flat, from its raise until this long after it ended.
    free_use_cost_window_ms: int = 500

    def __post_init__(self) -> None:
        for name in (
            "identity_confirmation_window_ms", "identity_min_observations",
            "cost_confirmation_window_ms", "cost_min_observations", "cost_max_gap_ms",
            "raised_group_gap_ms", "position_only_proximity_ms", "skill_recognition_fps",
            "in_place_min_persistence_ms", "auto_min_span_ms", "auto_replacement_window_ms",
            "dim_match_tolerance_ms", "free_use_cost_window_ms", "timer_expiry_tolerance_ms",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.cost_min_value > self.cost_max_value:
            raise ValueError("cost_min_value must not exceed cost_max_value")
        if not 0 <= self.copy_off_probability <= self.copy_on_probability <= 1:
            raise ValueError("copy probabilities must satisfy 0 <= off <= on <= 1")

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
    # A Rio copy of the card was played.
    copy: bool = False
    # The use happened inside an AUTO stretch (judged even when use_auto_state is off).
    auto: bool = False
    # The screen dim this use ended; None when no dim ends near its time (AUTO has no hold).
    dim_start_video_time_ms: int | None = None
    dim_end_video_time_ms: int | None = None
    # Cost spent: inferred_use_cost when it owns a spend, 0.0 when the cost was
    # watched flat, None when unknown.
    cost_reduction: float | None = None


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
    skill_card_id: str = field(compare=False)
    character_id: str | None = field(compare=False)
    copy: bool = False
    # What makes two crops the same card: the card id, or the stateful family
    # name, so CH0334 and CH0334_01 do not split one card into two.
    key: str = ""

    def __post_init__(self) -> None:
        if not self.key:
            object.__setattr__(self, "key", self.skill_card_id)


@dataclass(frozen=True, slots=True)
class _CostPoint:
    value: float
    frame_index: int
    video_time_ms: int
    evidence_start_frame_index: int
    evidence_start_video_time_ms: int
    continuity_run: int = 0


@dataclass(frozen=True, slots=True)
class _CopyWindow:
    """Slot ``slot`` after a Rio use at ``start``: the next card there is her copy."""
    slot: int
    start: tuple[int, int]
    rio_key: str


@dataclass(slots=True)
class _Occupancy:
    id: int
    slot: int
    identity: _Identity
    observations: list[SceneObservation] = field(default_factory=list)
    gaps: list[dict] = field(default_factory=list)
    raised: list[list[SceneObservation]] = field(default_factory=list)
    resting_after_raise: SceneObservation | None = None
    confirmed: SceneObservation | None = None
    # Set on the copy that replaced Rio's card in her slot.
    copy_window: _CopyWindow | None = None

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
    auto_spans: Sequence[tuple[int, int]] | None = None,
    dims: Sequence[DimSpan] | None = None,
    rosters: Mapping[tuple[int, int], Collection[str]] | None = None,
) -> tuple[SkillCardUse, ...]:
    """Compatibility API: return only supported uses, sorted by execution time."""
    return infer_video_skill_card_uses_detailed(
        path, config=config, resolved_costs_by_team=resolved_costs_by_team,
        cost_policy=cost_policy, observations=observations, summaries=summaries,
        auto_spans=auto_spans, dims=dims, rosters=rosters,
    ).uses


def infer_video_skill_card_uses_detailed(
    path: str | Path, *, config: SkillCardUseInferenceConfig | None = None,
    resolved_costs_by_team: Mapping[tuple[int, int], Sequence[ResolvedCostPoint]] | None = None,
    cost_policy: Literal["corrected", "legacy_badge"] = "corrected",
    observations: Sequence[SceneObservation] | None = None,
    summaries: Sequence[SessionSummary] | None = None,
    auto_spans: Sequence[tuple[int, int]] | None = None,
    dims: Sequence[DimSpan] | None = None,
    rosters: Mapping[tuple[int, int], Collection[str]] | None = None,
) -> SkillCardUseInferenceResult:
    """Return uses and every transition decision without rewriting input evidence.

    Preloaded observations and summaries must be supplied together. Diagnostics
    contain occupancies (including gaps and all raised bursts), deductions, and
    transition decisions, scoped to each attempt/team. With ``use_auto_state``,
    AUTO stretches (video-time ``(start, end)`` pairs) are read from the
    artifact's ``frame_luma`` table unless ``auto_spans`` is given. Uses are
    tagged ``auto`` from those stretches whether or not ``use_auto_state`` is
    on, and each takes the screen dim (``dims``, rebuilt from the artifact when
    absent) that ended at its time. ``rosters`` maps a team's (start_frame, end_frame)
    to its student ids; a team without one keeps every stateful family and copies.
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
    has_artifact = Path(path).is_file()
    if auto_spans is None:
        auto_spans = (auto_spans_from_goldness(
            load_auto_goldness(path), load_auto_button_config().threshold, effective.auto_min_span_ms)
            if has_artifact else ())
    if dims is None:
        dims = load_dim_spans(path, observations) if has_artifact else ()
    # Spans tag uses; only with the flag on do they also steer decisions.
    tag_spans, auto_spans = tuple(auto_spans), (tuple(auto_spans) if effective.use_auto_state else ())
    raids = [item for item in observations if item.scene == "raid" and item.raid is not None]
    active_ms = _active_times(observations, effective)
    uses, diagnostics = [], []
    for summary in summaries:
        for team in summary.team_segments:
            team_raids = [item for item in raids
                          if team.started_at_frame_index <= item.frame_index <= team.ended_at_frame_index]
            result = _infer_team_detailed(
                team_raids, summary.attempt_index, team.segment_index, effective,
                resolved_costs=(resolved_costs_by_team or {}).get((summary.attempt_index, team.segment_index)),
                use_legacy_badge=cost_policy == "legacy_badge", active_ms=active_ms,
                auto_spans=auto_spans, tag_spans=tag_spans,
                roster=(rosters or {}).get((team.started_at_frame_index, team.ended_at_frame_index)),
                dims=dims,
            )
            uses.extend(result.uses)
            for diagnostic in result.diagnostics:
                diagnostic.update(start_frame=team.started_at_frame_index, end_frame=team.ended_at_frame_index)
                diagnostics.append(diagnostic)
    uses = sorted(uses, key=lambda use: (*_key(use), use.x_slot))
    matched = match_dims(uses, dims, effective.dim_match_tolerance_ms)
    uses = [replace(use, dim_start_video_time_ms=matched[index].start_ms,
                    dim_end_video_time_ms=matched[index].end_ms) if index in matched else use
            for index, use in enumerate(uses)]
    by_identity = {_use_identity(use): use for use in uses}
    for diagnostic in diagnostics:
        for decision in diagnostic["transitions"]:
            if decision["use"] is not None:
                decision["use"] = asdict(by_identity[_use_identity(decision["use"])])
    return SkillCardUseInferenceResult(tuple(uses), tuple(diagnostics), effective)


def _use_identity(use) -> tuple:
    get = use.get if isinstance(use, dict) else lambda name: getattr(use, name)
    return tuple(get(name) for name in ("attempt_index", "team_index", "frame_index", "x_slot", "video_time_ms"))


def match_dims(uses: Sequence[SkillCardUse], dims: Sequence[DimSpan], tolerance_ms: int) -> dict[int, DimSpan]:
    """Map use index to the dim it ended: nearest dim end within ``tolerance_ms``.

    Greedy by distance, so a dim belongs to at most one use and a use to at
    most one dim. Ties go to the earlier use, then the earlier dim.
    """
    ordered = sorted(dims, key=lambda dim: dim.end_ms)
    ends = [dim.end_ms for dim in ordered]
    pairs = sorted(
        (abs(use.video_time_ms - ends[position]), index, position)
        for index, use in enumerate(uses)
        for position in range(bisect_left(ends, use.video_time_ms - tolerance_ms),
                              bisect_right(ends, use.video_time_ms + tolerance_ms)))
    matched, taken = {}, set()
    for _, index, position in pairs:
        if index not in matched and position not in taken:
            matched[index] = ordered[position]
            taken.add(position)
    return matched


def _active_times(
    observations: Sequence[SceneObservation], config: SkillCardUseInferenceConfig,
) -> dict[int, int]:
    """Map each gameplay frame to its video time minus accumulated paused time.

    A pause frame accounts for the interval since the previous sampled frame.
    Other gaps (missing frames, unrecognised scenes) keep counting as game time.
    """
    pause = set(config.pause_scenes)
    active, paused, previous = {}, 0, None
    for row in sorted(observations, key=_key):
        if row.scene in pause:
            if previous is not None:
                paused += max(0, row.video_time_ms - previous)
        elif row.scene == "raid":
            active[row.frame_index] = row.video_time_ms - paused
        previous = row.video_time_ms
    return active


def auto_spans_from_goldness(
    samples: Iterable[tuple[int, float | None]], threshold: float, min_span_ms: int,
) -> tuple[tuple[int, int], ...]:
    """Video-time ``(start, end)`` stretches with the AUTO button on (gold).

    Off gaps shorter than ``min_span_ms`` are bridged, then on stretches shorter
    than it are dropped. A missing reading counts as off.
    """
    spans: list[list[int]] = []
    for video_time_ms, goldness in sorted(samples, key=lambda sample: sample[0]):
        if goldness is None or goldness < threshold:
            continue
        # Consecutive gold readings closer than min_span_ms are one stretch,
        # whatever off readings lie between them.
        if spans and video_time_ms - spans[-1][1] < min_span_ms:
            spans[-1][1] = video_time_ms
        else:
            spans.append([video_time_ms, video_time_ms])
    return tuple((start, end) for start, end in spans if end - start >= min_span_ms)


def _in_auto(spans: Sequence[tuple[int, int]], video_time_ms: int) -> bool:
    return any(start <= video_time_ms <= end for start, end in spans)


def _paid(cost_supported: bool, start_ms: int, end_ms: int,
          points: Sequence[_CostPoint], deductions: Sequence["_Deduction"]) -> bool | None:
    """Did a use pay? True: it owns a spend. False: the cost was watched from
    its selection to its replacement and nothing dropped. None: unknown."""
    if cost_supported:
        return True
    if any(start_ms <= deduction.after.evidence_start_video_time_ms <= end_ms for deduction in deductions):
        return None
    return False if _cost_covers(points, start_ms, end_ms) else None


def _cost_reduction(inferred_use_cost: float | None, paid: bool | None) -> float | None:
    """Cost a use spent: its spend, or 0 when the cost was watched flat; else unknown."""
    return inferred_use_cost if inferred_use_cost is not None else 0.0 if paid is False else None


def _cost_covers(points: Sequence[_CostPoint], start_ms: int, end_ms: int) -> bool:
    """Was one continuity run of trusted cost readings watching the whole interval?"""
    bounds: dict[int, list[int]] = {}
    for point in points:
        low_high = bounds.setdefault(point.continuity_run, [point.video_time_ms, point.video_time_ms])
        low_high[0] = min(low_high[0], point.video_time_ms)
        low_high[1] = max(low_high[1], point.video_time_ms)
    return any(low <= start_ms and high >= end_ms for low, high in bounds.values())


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


@dataclass(slots=True)
class _OpenCopyWindow:
    window: _CopyWindow
    copy_key: str | None = None
    copy: _Occupancy | None = None


class _CopyWindows:
    """Rio copy windows applied while tracking one team's slots (see ``_rio_copy_windows``).

    Inside a window the first card other than Rio's own is her copy, whatever
    its copy probability says: greyed, held and flashing copies are often
    scored as originals. The window closes when another card takes the slot,
    or when the copy was raised and its slot then went blank: it was played,
    and the ally's original may be pulled into the same slot, so the copy
    probability decides again (hlRVktpP7mc 3:09.0).
    """

    def __init__(self, windows: Iterable[_CopyWindow]):
        self.pending: dict[int, deque[_CopyWindow]] = defaultdict(deque)
        for window in sorted(windows, key=lambda window: window.start):
            self.pending[window.slot].append(window)
        self.open: dict[int, _OpenCopyWindow] = {}

    def copy_of(self, slot: int, row: SceneObservation, key: str, readable: bool) -> _OpenCopyWindow | None:
        """The open window whose copy this crop shows, or None."""
        pending = self.pending[slot]
        while pending and pending[0].start <= _key(row):
            self.open[slot] = _OpenCopyWindow(pending.popleft())
        state = self.open.get(slot)
        if state is None or key == state.window.rio_key:
            return None
        if state.copy is not None and state.copy.raised:
            raised = _key(state.copy.raised[0][0])
            if any(gap["reason"] in {"missing", "empty"} and (gap["video_time_ms"], gap["frame_index"]) > raised
                   for gap in state.copy.gaps):
                del self.open[slot]
                return None
        if state.copy_key is None and readable:
            state.copy_key = key
        if key == state.copy_key:
            return state
        if state.copy_key is not None and readable:
            del self.open[slot]
        return None


def _track_occupancies(
    raids: Sequence[SceneObservation], config: SkillCardUseInferenceConfig,
    active_ms: Mapping[int, int] | None = None, catalog: StatefulCardCatalog | None = None,
    allow_copies: bool = True, copy_windows: Sequence[_CopyWindow] = (),
) -> tuple[list[_Occupancy], list[_Transition]]:
    """``active_ms`` maps frame_index to gameplay time; defaults to video time.

    With a ``catalog``, all versions of a stateful family are one identity.
    Without ``allow_copies`` (no Rio on the team) no card is a copy. Inside
    ``copy_windows`` the card that replaces Rio's is her copy.
    """
    occupancies, transitions = [], []
    current = {}
    windows = defaultdict(deque)
    copies = _CopyWindows(copy_windows) if allow_copies and copy_windows else None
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
            old = current.get(slot)
            found = catalog.lookup(skill.skill_card_id) if catalog else None
            key = found[0].name if found else skill.skill_card_id
            weak = _weak_reason(skill, config)
            window = copies.copy_of(slot, row, key, weak is None) if copies else None
            identity = _Identity(skill.skill_card_id, skill.character_id,
                                 window is not None or (allow_copies and _copy_status(skill, old, config, key)), key)
            if weak is not None and (weak == "low_similarity" or old is None or identity != old.identity):
                # A weak state cannot start a card. A crop that matches no card
                # well cannot extend one either: roster reconciliation forces exit
                # animations onto the nearest roster card, often the outgoing one.
                if old is not None:
                    old.gaps.append({**_stamp(row), "reason": f"weak_{weak}",
                                     "skill_card_id": skill.skill_card_id, "copy": identity.copy})
                    # The identity is unreadable, but the geometry is not: a held
                    # card glows and blurs, yet its raise still belongs to it.
                    _note_raise(old, row, raised_slot == slot, slot, config)
                continue
            if old is None or identity != old.identity:
                occupancy = _Occupancy(len(occupancies), slot, identity)
                if window is not None and window.copy is None:
                    occupancy.copy_window, window.copy = window.window, occupancy
                occupancies.append(occupancy)
                if old is not None:
                    transitions.append(_Transition(old, occupancy))
                current[slot] = occupancy
                windows[slot].clear()
            occupancy = current[slot]
            occupancy.observations.append(row)
            window = windows[slot]
            now = active_ms.get(row.frame_index, row.video_time_ms) if active_ms else row.video_time_ms
            window.append(now)
            while window and window[0] < now - config.identity_confirmation_window_ms:
                window.popleft()
            if (occupancy.confirmed is None and len(window) >= config.identity_min_observations
                    and _spans_base_samples(window[-1] - window[0], config.identity_min_observations, config)):
                occupancy.confirmed = row
            _note_raise(occupancy, row, raised_slot == slot, slot, config)
    return occupancies, transitions


def _note_raise(occupancy: _Occupancy, row: SceneObservation, raised: bool, slot: int,
                config: SkillCardUseInferenceConfig) -> None:
    if raised:
        # A later raise of the same card does not prove an earlier one was put
        # back: a used card can be selected again or animate upward on exit.
        # Only a raise that overlaps a cost drop can claim it.
        if (not occupancy.raised or occupancy.resting_after_raise is not None
                or row.video_time_ms - occupancy.raised[-1][-1].video_time_ms > config.raised_group_gap_ms):
            occupancy.raised.append([])
        occupancy.raised[-1].append(row)
        occupancy.resting_after_raise = None
    elif occupancy.raised and _observed_at_rest(row, slot):
        occupancy.resting_after_raise = row


def _copy_status(skill, current: _Occupancy | None, config: SkillCardUseInferenceConfig,
                 key: str | None = None) -> bool:
    probability = skill.copy_probability
    if probability >= config.copy_on_probability:
        return True
    if probability <= config.copy_off_probability:
        return False
    if current is not None and current.identity.key == (key or skill.skill_card_id):
        return current.identity.copy
    return probability >= 0.5


def _weak_reason(skill, config: SkillCardUseInferenceConfig) -> str | None:
    if skill.native_state in config.weak_native_states:
        return f"state_{skill.native_state}"
    if config.min_identity_similarity is not None and (
            skill.similarity is None or skill.similarity < config.min_identity_similarity):
        return "low_similarity"
    return None


def _base_interval_ms(config: SkillCardUseInferenceConfig) -> float:
    return 1000 / config.skill_recognition_fps


def _spans_base_samples(span_ms: int, count: int, config: SkillCardUseInferenceConfig) -> bool:
    """Require ``count`` observations to cover as much time as ``count`` base samples.

    Burst sampling packs extra frames after a skill use. Counting them alone
    would let a brief misrecognition confirm within a fraction of the base
    confirmation time. On a uniform base-rate stream this always holds.
    """
    return span_ms + 1 >= (count - 1) * _base_interval_ms(config)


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
    # Without a reliable timer, approximate battle time from skill-bearing
    # samples. Each sample contributes at most one base interval so denser
    # burst samples do not inflate elapsed time and gaps do not either.
    base_interval = _base_interval_ms(config)
    elapsed = sum(min(after.video_time_ms - before.video_time_ms, base_interval)
                  for before, after in zip(interval, interval[1:]) if after.raid.skills)
    return elapsed > 0 and elapsed <= config.position_only_proximity_ms


def _deduction_key(point):
    return point.evidence_start_video_time_ms, point.evidence_start_frame_index


def _compatible_burst(
    transition: _Transition, deduction: _Deduction, config: SkillCardUseInferenceConfig,
    *, late: bool = False,
) -> list[SceneObservation] | None:
    # The card must have been raised when the cost dropped (see
    # _burst_overlaps_deduction); an earlier, unrelated raise claims nothing.
    for burst in reversed(transition.old.raised):
        if _burst_overlaps_deduction(burst, deduction, config, late=late):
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


def _consecutive_deductions(first: _Deduction, second: _Deduction) -> bool:
    return (second.point_index == first.point_index + 1 and first.source == second.source
            and first.after.continuity_run == second.before.continuity_run)


def _burst_overlaps_deduction(burst, deduction, config, *, late: bool = False):
    """Was this raise in progress when the cost dropped?

    Strict: the card was already raised on the last sample before the drop.
    Late: the raise is first seen up to one sample after the drop, because
    geometry can be recognized a sample late. A late raise is weaker evidence:
    it is also what the next card looks like when it is picked right after a
    play, so it only counts when no card was raised strictly (see callers).
    """
    start_limit = (deduction.after.evidence_start_video_time_ms + 1000 / config.skill_recognition_fps
                   if late else None)
    started = (burst[0].video_time_ms <= start_limit if late
               else _key(burst[0]) <= _deduction_key(deduction.before))
    return started and _key(burst[-1]) >= _deduction_key(deduction.before)


@lru_cache(maxsize=None)
def _stateful_catalog(names: tuple[str, ...]) -> StatefulCardCatalog | None:
    return StatefulCardCatalog.load().restricted(names) if names else None


def _rio_student_id() -> str:
    return _stateful_catalog(("rio",)).families["rio"].student_id


def _roster_families(names: tuple[str, ...], roster: Collection[str] | None) -> tuple[str, ...]:
    """Stateful families whose student is on the team; all of them when the roster is unknown."""
    if roster is None or not names:
        return names
    catalog = _stateful_catalog(names)
    return tuple(name for name in names if catalog.families[name].student_id in roster)


def _slot_skill(row: SceneObservation, slot: int):
    return next((skill for skill in row.raid.skills if skill.x_slot == slot), None)


def _transition_tier(transition: _Transition, deduction: _Deduction, config) -> int:
    """How strongly a card change is tied to a spend: 0 raised, 1 raised late, 2 vanished, 3 neither."""
    if _compatible_burst(transition, deduction, config) is not None:
        return 0
    if _compatible_burst(transition, deduction, config, late=True) is not None:
        return 1
    return 2 if _disappeared_at_deduction(transition, deduction, config) else 3


def _stayed_after(occupancy: _Occupancy, deduction: _Deduction, config: SkillCardUseInferenceConfig,
                  active_ms: Mapping[int, int] | None) -> bool:
    """Is the card still seen in its slot ``in_place_min_persistence_ms`` (game time) after the spend?"""
    def game_ms(frame_index: int, video_time_ms: int) -> int:
        return active_ms.get(frame_index, video_time_ms) if active_ms else video_time_ms

    last = occupancy.observations[-1]
    spent = game_ms(deduction.after.evidence_start_frame_index, deduction.after.evidence_start_video_time_ms)
    return game_ms(last.frame_index, last.video_time_ms) - spent >= config.in_place_min_persistence_ms


def _claim_in_place_spends(
    occupancies: Sequence[_Occupancy], transitions: Sequence[_Transition], deductions: Sequence[_Deduction],
    catalog: StatefulCardCatalog | None, config: SkillCardUseInferenceConfig,
    active_ms: Mapping[int, int] | None, auto_spans: Sequence[tuple[int, int]] = (),
) -> dict[int, tuple[_Occupancy, list[SceneObservation] | None]]:
    """Spends paid by a stateful card that stayed in its slot (Sword of Light, Toki's gear redraw).

    Decided before ordinary ownership: once a family's versions are one card,
    its eventual departure would otherwise compete for every spend made while
    it sat in the hand. A card counts as staying when it is still seen
    ``in_place_min_persistence_ms`` after the spend; a played card is replaced sooner.
    Under AUTO there is no raise; a spend no card change can explain is then
    given to the card that stayed (tier 3), if it is the only such card.
    """
    if catalog is None:
        return {}

    stateful = [occupancy for occupancy in occupancies
                if not occupancy.identity.copy and occupancy.identity.key in catalog.families
                and any(catalog.families[occupancy.identity.key].in_place_outcomes(variant)
                        for variant in catalog.families[occupancy.identity.key].on_use)]
    base_interval = _base_interval_ms(config)
    claims = {}
    for deduction_id, deduction in enumerate(deductions):
        before, after = _deduction_key(deduction.before), _deduction_key(deduction.after)
        found = []
        for occupancy in stateful:
            if (occupancy.confirmed is None or not _key(occupancy.started) <= before
                    or not _stayed_after(occupancy, deduction, config, active_ms)):
                continue
            rivals = [_transition_tier(transition, deduction, config) for transition in transitions
                      if transition.old is not occupancy
                      and _key(transition.old.started) <= before
                      and _key(transition.old.started) < after <= _key(transition.new.started)]
            burst = None
            for late in (False, True):
                burst = next((b for b in reversed(occupancy.raised)
                              if _burst_overlaps_deduction(b, deduction, config, late=late)), None)
                if burst is not None:
                    tier = int(late)
                    break
            else:
                vanished = any(
                    (gap["reason"] in {"missing", "empty"} or gap["reason"].startswith("weak_"))
                    and before <= (gap["video_time_ms"], gap["frame_index"])
                    and gap["video_time_ms"] <= deduction.after.evidence_start_video_time_ms + base_interval
                    for gap in occupancy.gaps
                )
                if vanished:
                    tier = 2
                elif not rivals and _in_auto(auto_spans, deduction.after.evidence_start_video_time_ms):
                    tier = 3
                else:
                    continue
            if not rivals or tier < min(rivals):
                found.append((tier, occupancy, burst))
        best = [item for item in found if item[0] == min((item[0] for item in found), default=None)]
        if len(best) == 1:
            claims[deduction_id] = best[0][1], best[0][2]
    return claims


def _apply_stateful_families(
    *, catalog: StatefulCardCatalog, config: SkillCardUseInferenceConfig,
    attempt_index: int, team_index: int, occupancies: Sequence[_Occupancy],
    deductions: Sequence[_Deduction], claims: Mapping[int, tuple[_Occupancy, list | None]],
    decisions: list[dict], uses: list[SkillCardUse], use_by_decision: Mapping[int, int], by_key: Mapping,
    points: Sequence[_CostPoint] = (), tag_spans: Sequence[tuple[int, int]] = (),
    walk: _FamilyWalk | None = None,
) -> dict:
    """Walk 2: add in-place uses and relabel every family use from the family's state.

    For the families walked before ownership (``walk``), their spend-free
    in-place uses come from that walk, and their card leaving without a use,
    or timing out, ends the stance here too, so both walks agree.

    Events run in time order through one ``FamilyState`` per family:
    in-place spends (claimed above), in-place uses without a spend (a raise followed by
    the next version clearly arriving, for families whose versions are told
    apart reliably), uses where the card left, and Rio
    copies of a family card (the ally performs the EX, so it counts for them).
    A use that left is checked against its spend (Kisaki's stretches cost 0).
    An ``enter_on`` version seen clearly is a conversion, never a use
    (Ibuki's bloom): the card changes in hand or arrives already converted.
    """
    route_copies = "rio" in config.stateful_families
    by_id = {occupancy.id: occupancy for occupancy in occupancies}
    states: dict[str, FamilyState] = {}
    events = []
    claimed_bursts = defaultdict(list)
    for occupancy_id, group in _group_claims(claims, deductions).items():
        for deduction_ids, burst in group:
            anchor = by_key[_deduction_key(deductions[deduction_ids[0]].after)]
            events.append((_key(anchor), "in_place_cost", by_id[occupancy_id], (deduction_ids, burst)))
            if burst is not None:
                claimed_bursts[occupancy_id].append(_key(burst[0]))
    for index, use_index in use_by_decision.items():
        occupancy = by_id[decisions[index]["outgoing_occupancy_id"]]
        if occupancy.identity.key not in catalog.families or (occupancy.identity.copy and not route_copies):
            continue
        selection = decisions[index]["selection_start"]
        if selection is not None:
            claimed_bursts[occupancy.id].append((selection["video_time_ms"], selection["frame_index"]))
        events.append((_key(uses[use_index]), "copy" if occupancy.identity.copy else "leave", occupancy, index))
    walked = set(walk.free_uses) if walk is not None else set()
    for occupancy in occupancies:
        if occupancy.identity.copy or occupancy.identity.key not in catalog.families:
            continue
        enter_on = catalog.families[occupancy.identity.key].enter_on
        if enter_on is not None:
            seen = _clearly_seen(occupancy, catalog.families[occupancy.identity.key].card_ids[enter_on.state], config)
            if seen is not None:
                events.append((_key(seen), "convert", occupancy, enter_on.state))
        if occupancy.identity.key in walked:
            continue
        for position, burst in enumerate(occupancy.raised):
            if _key(burst[0]) in claimed_bursts[occupancy.id]:
                continue
            following = occupancy.raised[position + 1] if position + 1 < len(occupancy.raised) else None
            events.append((_key(burst[-1]), "in_place_free", occupancy, (burst, following)))
    if walk is not None:
        for free_uses in walk.free_uses.values():
            events.extend((_key(free.anchor), "in_place_free", free.occupancy, free) for free in free_uses)
        events.extend((key, "expire", None, name) for key, name in walk.expiries)
    for index, decision in enumerate(decisions):
        old = by_id[decision["outgoing_occupancy_id"]]
        family = catalog.families.get(old.identity.key)
        if (decision["use"] is None and not decision.get("in_place") and not old.identity.copy
                and family is not None and family.stance_ends_when_card_leaves
                and decision["reason"] != "rio_copy_transformation"
                and _card_left(old, by_id[decision["incoming_occupancy_id"]])):
            last = decision["last_outgoing_observation"]
            events.append(((last["video_time_ms"], last["frame_index"]), "left", old, decision["reason"]))
    priority = {"expire": 0, "in_place_cost": 1}
    events.sort(key=lambda event: (event[0], priority.get(event[1], 2)))

    added = []
    for (video_time_ms, _), kind, occupancy, payload in events:
        family = catalog.families[payload if kind == "expire" else occupancy.identity.key]
        state = states.setdefault(family.name, FamilyState(family))
        if kind == "convert":
            state.convert(payload, video_time_ms)
            continue
        if kind in ("left", "expire"):
            state.end_stance(video_time_ms, "state_expired" if kind == "expire" or payload == "state_expired"
                             else "left_without_use")
            continue
        if kind == "in_place_free" and not isinstance(payload, _FreeUse):
            burst, following = payload
            outcomes = family.in_place_outcomes(state.variant)
            if family.name not in config.in_place_label_families or not outcomes or not _next_version_arrives(
                    occupancy, burst, following, family.card_ids[outcomes[0].next_variant],
                    family.card_ids[state.variant], config):
                continue
            payload = _FreeUse(occupancy, burst[-1], burst, "in_place_variant_advance")
        in_place = kind.startswith("in_place")
        paid = votes = None
        if kind == "leave":
            paid = decisions[payload]["paid"]
            votes = _clear_votes(occupancy, family, config)
        used, conflict = state.apply(in_place=in_place, copy=kind == "copy", video_time_ms=video_time_ms,
                                     paid=paid, votes=votes)
        card_id = family.card_ids[used]
        if in_place:
            use, decision = _in_place_use(
                kind, occupancy, payload, card_id, family.card_ids[state.variant], deductions, by_key,
                attempt_index, team_index, len(decisions) + len(added), points, tag_spans, config)
            decision["stateful"] = {"family": family.name, "variant": used, "conflict": conflict}
            uses.append(use)
            added.append(decision)
        else:
            use_index = use_by_decision[payload]
            use = replace(uses[use_index], skill_card_id=card_id, character_id=card_id)
            uses[use_index] = use
            decision = decisions[payload]
            decision.update(outgoing_card_id=card_id, use=asdict(use),
                            stateful={"family": family.name, "variant": used, "conflict": conflict})
    decisions.extend(added)
    return {name: state.history for name, state in states.items()}


def _group_claims(claims, deductions) -> dict[int, list[tuple[list[int], list | None]]]:
    """Consecutive claimed readings of one occupancy are one spend, as in ownership."""
    grouped = defaultdict(list)
    for deduction_id in sorted(claims):
        occupancy, burst = claims[deduction_id]
        groups = grouped[occupancy.id]
        if groups and _consecutive_deductions(deductions[groups[-1][0][-1]], deductions[deduction_id]):
            groups[-1][0].append(deduction_id)
        else:
            groups.append(([deduction_id], burst))
    return grouped


def _rio_copy_windows(
    claims: Mapping[int, tuple[_Occupancy, list | None]], deductions: Sequence[_Deduction],
    catalog: StatefulCardCatalog | None,
) -> list[_CopyWindow]:
    """Where each Rio use leaves her copy; known before ownership.

    Rio pays and stays (her spend is claimed in place). Her card is then
    redrawn in that slot as a copy of an ally's card (``copy_of_ally``) and
    never comes back itself (``copy_rules.rio_card_returns_in_place``).
    """
    if catalog is None:
        return []
    by_id = {occupancy.id: occupancy for occupancy, _ in claims.values()}
    windows = []
    for occupancy_id, group in _group_claims(claims, deductions).items():
        occupancy = by_id[occupancy_id]
        if occupancy.identity.copy or not catalog.families[occupancy.identity.key].makes_copies:
            continue
        for deduction_ids, _ in group:
            windows.append(_CopyWindow(occupancy.slot, _deduction_key(deductions[deduction_ids[0]].after),
                                       occupancy.identity.key))
    return windows


def _copy_transformations(transitions: Sequence[_Transition]) -> set[int]:
    """Rio's card turning into her copy in its own slot: neither a use nor a payment."""
    return {index for index, transition in enumerate(transitions)
            if transition.new.copy_window is not None
            and transition.old.identity.key == transition.new.copy_window.rio_key}


@dataclass(frozen=True, slots=True)
class _Cast:
    """A screen dim that ended with the card in ``occupancy`` being cast."""
    occupancy: _Occupancy
    dim: DimSpan
    anchor: SceneObservation  # last sample of the dim


@dataclass(frozen=True, slots=True)
class _FreeUse:
    """An in-place use without a spend."""
    occupancy: _Occupancy
    anchor: SceneObservation
    burst: list[SceneObservation] | None
    reason: str
    dim: DimSpan | None = None


@dataclass(slots=True)
class _FamilyWalk:
    """What walk 1 learned before ownership (see ``_walk_families``)."""
    free_uses: dict[str, list[_FreeUse]] = field(default_factory=dict)
    # Card changes that are the card timing out (shuffle_out): never a use.
    expired: set[int] = field(default_factory=set)
    # (key, family): the timer ran out with no departure seen.
    expiries: list[tuple[tuple[int, int], str]] = field(default_factory=list)
    histories: dict[str, list[dict]] = field(default_factory=dict)
    casts: list[dict] = field(default_factory=list)
    # In-place spend claims refused because the card's version can only be used for free.
    rejected_claims: set[int] = field(default_factory=set)
    guard: list[dict] = field(default_factory=list)


def _attribute_casts(
    raids: Sequence[SceneObservation], occupancies: Sequence[_Occupancy], dims: Sequence[DimSpan],
    config: SkillCardUseInferenceConfig,
) -> tuple[list[_Cast], list[dict]]:
    """Which card each screen dim cast.

    A dim belongs to the slot raised on most of its samples; when none is
    raised during it, to the slot raised within one base sample after it
    ends (a cast note's slot reads blank under the dim). A dim starting within
    one base sample of the previous dim's end is that cast's tail, not a cast.
    """
    if not raids or not dims:
        return [], []
    base = _base_interval_ms(config)
    times = [row.video_time_ms for row in raids]
    by_slot = defaultdict(list)
    for occupancy in occupancies:
        by_slot[occupancy.slot].append(occupancy)
    casts, details, previous_end = [], [], None
    for dim in sorted(dims, key=lambda dim: dim.start_ms):
        tail = previous_end is not None and dim.start_ms - previous_end <= base
        previous_end = dim.end_ms
        if dim.end_ms < times[0] or dim.start_ms > times[-1]:
            continue
        detail = {"start_ms": dim.start_ms, "end_ms": dim.end_ms, "tail": tail, "x_slot": None, "occupancy_id": None}
        details.append(detail)
        if tail:
            continue
        inside = raids[bisect_left(times, dim.start_ms):bisect_right(times, dim.end_ms)]
        votes = Counter(slot for slot in map(_raised_slot, inside) if slot is not None)
        if not votes:
            after = raids[bisect_right(times, dim.end_ms):bisect_right(times, dim.end_ms + base)]
            votes = Counter(slot for slot in map(_raised_slot, after) if slot is not None)
        ranked = votes.most_common(2)
        if not ranked or (len(ranked) == 2 and ranked[0][1] == ranked[1][1]):
            continue
        slot = detail["x_slot"] = ranked[0][0]
        occupancy = next((item for item in reversed(by_slot[slot]) if item.started.video_time_ms <= dim.end_ms), None)
        if occupancy is None or occupancy.observations[-1].video_time_ms < dim.start_ms - base:
            continue
        position = bisect_right(times, dim.end_ms) - 1
        if position < 0 or times[position] < dim.start_ms:
            position += 1
        if position >= len(raids):
            continue
        detail["occupancy_id"] = occupancy.id
        casts.append(_Cast(occupancy, dim, raids[position]))
    return casts, details


def _walk_families(
    *, catalog: StatefulCardCatalog | None, config: SkillCardUseInferenceConfig,
    occupancies: Sequence[_Occupancy], transitions: Sequence[_Transition], transformations: Collection[int],
    deductions: Sequence[_Deduction], claims: Mapping[int, tuple[_Occupancy, list | None]],
    casts: Sequence[_Cast], active_ms: Mapping[int, int] | None, dims: Sequence[DimSpan] = (),
) -> _FamilyWalk:
    """Walk 1: the ``cast_dim_families`` before ownership, from what is seen without knowing who paid.

    One ``FamilyState`` per family takes, in time order: spends claimed in
    place, casts (screen dims) and raises of its card, the card leaving its
    slot, ``enter_on`` conversions and the family timer. It proves 0-cost
    in-place uses (Hina's notes, Ibuki's first EX). A cast counts when a later
    version is then clearly seen on the card; a raise without a cast falls
    back to the next version clearly arriving (``_next_version_arrives``).
    The card leaving ends a stance that ends with it (Hina's song), used or
    not; leaving as its timer expires is not a use. The timer runs on game
    time outside pauses and screen dims.
    """
    walk = _FamilyWalk()
    if catalog is None:
        return walk
    base = _base_interval_ms(config)
    dims = sorted(dims, key=lambda dim: dim.start_ms)

    def timer_ms(frame_index: int, video_time_ms: int) -> int:
        game = active_ms.get(frame_index, video_time_ms) if active_ms else video_time_ms
        return game - sum(max(0, min(dim.end_ms, video_time_ms) - dim.start_ms)
                          for dim in dims if dim.start_ms < video_time_ms)

    grouped = _group_claims(claims, deductions)
    for name in config.cast_dim_families:
        family = catalog.families.get(name)
        if family is None:
            continue
        mine = {occupancy.id: occupancy for occupancy in occupancies
                if not occupancy.identity.copy and occupancy.identity.key == name}
        if not mine:
            continue
        events = []
        claimed_bursts = {}
        for occupancy_id, group in grouped.items():
            if occupancy_id not in mine:
                continue
            for deduction_ids, burst in group:
                key = _deduction_key(deductions[deduction_ids[0]].after)
                events.append((key, 0, "claim", mine[occupancy_id], tuple(deduction_ids)))
                if burst is not None:
                    claimed_bursts[(occupancy_id, _key(burst[0]))] = tuple(deduction_ids)
        my_casts = [cast for cast in casts if cast.occupancy.id in mine]
        events.extend((_key(cast.anchor), 1, "cast", cast.occupancy, cast) for cast in my_casts)
        for occupancy in mine.values():
            near = [cast.dim for cast in my_casts if cast.occupancy is occupancy]
            for position, burst in enumerate(occupancy.raised):
                if any(burst[0].video_time_ms <= dim.end_ms + base and burst[-1].video_time_ms >= dim.start_ms - base
                       for dim in near):
                    continue
                following = occupancy.raised[position + 1] if position + 1 < len(occupancy.raised) else None
                claim = claimed_bursts.get((occupancy.id, _key(burst[0])))
                events.append((_key(burst[-1]), 2, "raise", occupancy, (burst, following, claim)))
            if family.enter_on is not None:
                seen = _clearly_seen(occupancy, family.card_ids[family.enter_on.state], config)
                if seen is not None:
                    events.append((_key(seen), 3, "convert", occupancy, family.enter_on.state))
        for index, transition in enumerate(transitions):
            if transition.old.id in mine and index not in transformations and _card_left(transition.old, transition.new):
                last = transition.old.observations[-1]
                events.append((_key(last), 4, "leave", transition.old, index))
        events.sort(key=lambda event: event[:2])

        state = FamilyState(family)
        timer, started = family.timer, None  # game time the timer started
        free = walk.free_uses.setdefault(name, [])
        accepted_claims, claim_times = set(), defaultdict(list)
        for key, _, kind, occupancy, payload in events:
            now = timer_ms(key[1], key[0])
            if (timer is not None and started is not None and state.variant != timer.on_expire
                    and now > started + timer.ms + config.timer_expiry_tolerance_ms):
                state.end_stance(key[0], "state_expired")
                walk.expiries.append((key, name))
                started = None
            before = state.variant
            if kind == "convert":
                state.convert(payload, key[0])
                continue
            if kind == "leave":
                if timer is not None and timer.card == "shuffle_out" and state.variant != timer.on_expire:
                    expired = started is not None and abs(now - started - timer.ms) <= config.timer_expiry_tolerance_ms
                    if expired:
                        walk.expired.add(payload)
                    state.end_stance(key[0], "state_expired" if expired else "card_left")
                    started = None
                continue
            outcomes = family.in_place_outcomes(state.variant)
            if kind == "claim":
                # A version that is only ever used for free cannot pay: the
                # spend is another card's (hlRVktpP7mc 7:41.27, a lone
                # gauge misread). Only once a seen use led to that version:
                # a starting state is assumed, not seen (Ibuki's start). The
                # classifier cannot overrule this: the card keeps showing its
                # previous, paid version for ~2.3 s after an in-place cast.
                if state.history and _free_only(family, state.variant):
                    walk.rejected_claims.update(payload)
                    walk.guard.append({"video_time_ms": key[0], "family": name, "variant": state.variant,
                                       "deduction_ids": list(payload), "kind": "in_place_claim_rejected"})
                    continue
                accepted_claims.add(payload)
                claim_times[occupancy.id].append(key[0])
            elif kind == "cast":
                # The dim of a paid in-place use belongs to that use.
                if (any(abs(payload.anchor.video_time_ms - time) <= base for time in claim_times[occupancy.id])
                        or not outcomes or any(outcome.cost > 0 for outcome in outcomes)
                        or not _later_version_seen(occupancy, payload.anchor, family, state.variant, config)):
                    continue
                free.append(_FreeUse(occupancy, payload.anchor, _burst_near(occupancy, payload.dim, base),
                                     "in_place_cast", payload.dim))
            elif kind == "raise":
                burst, following, claim = payload
                if claim in accepted_claims or not outcomes or not _next_version_arrives(
                        occupancy, burst, following, family.card_ids[outcomes[0].next_variant],
                        family.card_ids[state.variant], config):
                    continue
                free.append(_FreeUse(occupancy, burst[-1], burst, "in_place_variant_advance"))
            state.apply(in_place=True, video_time_ms=key[0])
            if timer is not None and (timer.renew_on_use or before == timer.on_expire):
                started = now
            if timer is not None and state.variant == timer.on_expire:
                started = None
        walk.histories[name] = state.history
    return walk


def _card_left(old: _Occupancy, new: _Occupancy) -> bool:
    """A confirmed card was replaced by another confirmed card, not briefly misread."""
    return old.confirmed is not None and new.confirmed is not None and new.identity.key != old.identity.key


def _burst_near(occupancy: _Occupancy, dim: DimSpan, base: float) -> list[SceneObservation] | None:
    """The card's raise during, or one base sample around, a dim."""
    return next((burst for burst in occupancy.raised
                 if burst[0].video_time_ms <= dim.end_ms + base and burst[-1].video_time_ms >= dim.start_ms - base),
                None)


def _later_version_seen(occupancy: _Occupancy, after: SceneObservation, family, variant: str,
                        config: SkillCardUseInferenceConfig) -> bool:
    """After ``after``, a version the card can only reach by using ``variant`` is clearly seen twice."""
    later = {family.card_ids[item] for item in family.later_variants(variant)}
    clear = 0
    for row, card_id in _clear_frames(occupancy, config):
        if _key(row) > _key(after) and card_id in later:
            clear += 1
            if clear >= 2:
                return True
    return False


def _free_only(family, variant: str) -> bool:
    """Every use of this version costs nothing (Hina's notes and Final Song, Ibuki's first EX)."""
    return all(outcome.cost == 0 for outcome in family.on_use[variant])


def _paid_version_seen(occupancy: _Occupancy, family, variant: str, since_ms: int, until_ms: int,
                       config: SkillCardUseInferenceConfig) -> bool:
    """Between the state change and now, the classifier clearly saw a paid version, never ``variant``.

    The state is then probably wrong (a missed reset), so it does not overrule
    the card: the design keeps a confident classifier and flags the conflict.
    """
    variants = {card_id: name for name, card_id in family.card_ids.items()}
    votes = Counter(variants[card_id] for row, card_id in _clear_frames(occupancy, config)
                    if since_ms < row.video_time_ms <= until_ms and card_id in variants)
    return (not votes[variant] and any(count >= config.identity_min_observations and family.costs[name] > 0
                                       for name, count in votes.items()))


def _zero_cost_card(walk: _FamilyWalk, catalog: StatefulCardCatalog | None, occupancy: _Occupancy,
                    at_ms: int, config: SkillCardUseInferenceConfig) -> str | None:
    """``excluded`` when walk 1 saw this card reach a version only ever used for free; ``conflict``
    when the classifier clearly disagrees; None when the guard does not apply.

    A starting state is assumed, not seen, so it never excludes (Ibuki's
    start: her first EX can be missed while her later card pays).
    """
    if catalog is None or occupancy.identity.copy:
        return None
    history = walk.histories.get(occupancy.identity.key)
    last = next((entry for entry in reversed(history or ()) if entry["video_time_ms"] <= at_ms), None)
    if last is None:
        return None
    family = catalog.families[occupancy.identity.key]
    if not _free_only(family, last["next"]):
        return None
    if _paid_version_seen(occupancy, family, last["next"], last["video_time_ms"], at_ms, config):
        return "conflict"
    return "excluded"


def _clear_frames(occupancy: _Occupancy, config: SkillCardUseInferenceConfig):
    """Frames where the slot's card is read with high similarity."""
    for row in occupancy.observations:
        skill = _slot_skill(row, occupancy.slot)
        if skill is not None and (skill.similarity or 0) >= config.in_place_arrival_similarity:
            yield row, skill.skill_card_id


def _clear_votes(occupancy: _Occupancy, family, config: SkillCardUseInferenceConfig) -> dict[str, int]:
    """Variants the classifier clearly saw on this card, at least ``identity_min_observations`` times."""
    variants = {card_id: variant for variant, card_id in family.card_ids.items()}
    votes = Counter(variants[card_id] for _, card_id in _clear_frames(occupancy, config) if card_id in variants)
    return {variant: count for variant, count in votes.items() if count >= config.identity_min_observations}


def _clearly_seen(occupancy: _Occupancy, card_id: str, config: SkillCardUseInferenceConfig):
    """The frame on which ``card_id`` has been clearly seen ``identity_min_observations`` times."""
    seen = 0
    for row, observed in _clear_frames(occupancy, config):
        seen += observed == card_id
        if seen >= config.identity_min_observations:
            return row
    return None


def _next_version_arrives(occupancy, burst, following, expected_card_id, current_card_id, config) -> bool:
    """A 0-cost in-place use: after the raise, the next version shows clearly.

    The search runs to the end of the next raise: players often raise the new
    version the moment it lands. Arriving cards are usually greyed out, so any
    native state counts; only the similarity must be high.
    """
    if expected_card_id == current_card_id:
        return False
    start, stop = _key(burst[-1]), (_key(following[-1]) if following is not None else None)
    clear = 0
    for row in occupancy.observations:
        if _key(row) <= start or (stop is not None and _key(row) > stop):
            continue
        skill = _slot_skill(row, occupancy.slot)
        if (skill is not None and skill.skill_card_id == expected_card_id
                and (skill.similarity or 0) >= config.in_place_arrival_similarity):
            clear += 1
            if clear >= 2:
                return True
    return False


def _in_place_use(kind, occupancy, payload, card_id, next_card_id, deductions, by_key,
                  attempt_index, team_index, decision_id, points, tag_spans,
                  config: SkillCardUseInferenceConfig) -> tuple[SkillCardUse, dict]:
    if kind == "in_place_cost":
        deduction_ids, burst = payload
        first, last = deductions[deduction_ids[0]], deductions[deduction_ids[-1]]
        anchor = by_key[_deduction_key(first.after)]
        before, after = first.before.value, last.after.value
        inferred = round(before - after, 2)
        lower = {"frame_index": first.before.evidence_start_frame_index,
                 "video_time_ms": first.before.evidence_start_video_time_ms}
        timing_method, reason = "cost_deduction", "in_place_cost"
    else:
        free = payload
        deduction_ids, anchor, burst = [], free.anchor, free.burst
        before = after = inferred = None
        lower = _stamp(anchor)
        timing_method = "cast_dim" if free.dim is not None else "position_estimate"
        reason = free.reason
    evidence_start = burst[0] if burst else anchor
    evidence_start_key = min(_key(evidence_start), (lower["video_time_ms"], lower["frame_index"]))
    timer = anchor.raid.timer or None
    paid = True if kind == "in_place_cost" else _paid(
        False, evidence_start_key[0], anchor.video_time_ms + config.free_use_cost_window_ms,
        points, deductions)
    use = SkillCardUse(
        attempt_index, team_index, anchor.frame_index, anchor.video_time_ms,
        timer, parse_raid_timer_ms(timer or ""), occupancy.slot, card_id, card_id,
        before, after, inferred, evidence_start_key[1], evidence_start_key[0],
        anchor.frame_index, anchor.video_time_ms, burst is not None,
        kind != "in_place_cost" and payload.dim is not None
        or bool(burst and any(row.raid.brightness_darkened_triggered for row in burst)),
        kind == "in_place_cost", "confirmed", False,
        _in_auto(tag_spans, anchor.video_time_ms), cost_reduction=_cost_reduction(inferred, paid),
    )
    decision = {
        "id": decision_id, "x_slot": occupancy.slot, "outgoing_occupancy_id": occupancy.id,
        "incoming_occupancy_id": occupancy.id, "outgoing_card_id": card_id, "incoming_card_id": next_card_id,
        "outgoing_copy": False, "incoming_copy": False, "in_place": True,
        "last_outgoing_observation": _stamp(anchor), "replacement_onset": _stamp(anchor),
        "replacement_confirmation": None, "candidate_deduction_ids": list(deduction_ids),
        "deduction_ids": list(deduction_ids), "status": "confirmed", "reason": reason,
        "selection_start": _stamp(burst[0]) if burst else None, "outgoing_identity_confirmed": True,
        "disappearance_evidence": burst is None and kind == "in_place_cost",
        "timing_method": timing_method,
        "execution_interval": {"start": lower, "end": _stamp(anchor)}, "use": asdict(use),
    }
    return use, decision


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
    use_legacy_badge: bool = False, active_ms: Mapping[int, int] | None = None,
    auto_spans: Sequence[tuple[int, int]] = (), tag_spans: Sequence[tuple[int, int]] | None = None,
    roster: Collection[str] | None = None, dims: Sequence[DimSpan] = (),
) -> SkillCardUseInferenceResult:
    """``auto_spans`` steer decisions (only with ``use_auto_state``); ``tag_spans`` (default: the
    same) only set ``SkillCardUse.auto``. With a ``roster`` (student ids), a stateful family is
    active only when its student is on the team, and copies only when Rio is. ``dims``
    (screen dims, video time) time the casts of ``cast_dim_families``."""
    raids = sorted((row for row in raids if row.raid is not None), key=_key)
    tag_spans = tuple(auto_spans if tag_spans is None else tag_spans)
    auto_spans = tuple(auto_spans) if config.use_auto_state else ()
    if not raids:
        return SkillCardUseInferenceResult((), (), config)
    roster = None if roster is None else {str(student_id) for student_id in roster}
    families = _roster_families(tuple(config.stateful_families), roster)
    allow_copies = roster is None or _rio_student_id() in roster
    catalog = _stateful_catalog(families)
    occupancies, transitions = _track_occupancies(raids, config, active_ms, catalog, allow_copies)
    resolved = (() if use_legacy_badge else tuple(resolved_costs) if resolved_costs is not None
                else resolve_scene_observation_costs(raids))
    points = _reconcile_costs(raids, config, resolved_costs=resolved, use_legacy_badge=use_legacy_badge)
    deductions = [_Deduction(before, after, index)
                  for index, (before, after) in enumerate(zip(points, points[1:]), 1)
                  if before.continuity_run == after.continuity_run and before.value - after.value >= .75]
    deductions.sort(key=lambda deduction: _deduction_key(deduction.after))
    in_place_claims = _claim_in_place_spends(occupancies, transitions, deductions, catalog, config,
                                             active_ms, auto_spans)
    # Copy flags are part of a card's identity, so once Rio's uses are known
    # the slots are tracked again with her copies in place.
    copy_windows = _rio_copy_windows(in_place_claims, deductions, catalog) if allow_copies else []
    if copy_windows:
        occupancies, transitions = _track_occupancies(raids, config, active_ms, catalog, allow_copies,
                                                      copy_windows)
        in_place_claims = _claim_in_place_spends(occupancies, transitions, deductions, catalog, config,
                                                 active_ms, auto_spans)
    transformations = _copy_transformations(transitions)
    casts, cast_details = _attribute_casts(raids, occupancies, dims, config) if catalog is not None else ([], [])
    walk = _walk_families(catalog=catalog, config=config, occupancies=occupancies, transitions=transitions,
                          transformations=transformations, deductions=deductions, claims=in_place_claims,
                          casts=casts, active_ms=active_ms, dims=dims)
    walk.casts = cast_details
    # Card changes that the state machine knows are not plays.
    not_played = transformations | walk.expired
    # Spends the walk refused to a card that can only be used for free go to ordinary ownership.
    for deduction_id in walk.rejected_claims:
        in_place_claims.pop(deduction_id, None)
    incoming_occupancies = {transition.new.id for transition in transitions}
    by_key = {_key(row): row for row in raids}
    row_indexes = {_key(row): index for index, row in enumerate(raids)}
    owners = defaultdict(list)
    candidates_by_transition = defaultdict(list)
    deduction_details = []

    paid_by_raise = set()

    def available(index: int, deduction_id: int) -> bool:
        # One card change pays for one spend; a spend split across consecutive
        # cost readings is still one spend. Once a raise has tied a card to a
        # spend, it stops competing for later ones. Without a raise, two
        # separate spends stay ambiguous (both are dropped below).
        owned = owners[index]
        return (not owned or index not in paid_by_raise
                or _consecutive_deductions(deductions[owned[-1]], deductions[deduction_id]))

    for deduction_id, deduction in enumerate(deductions):  # time order
        if deduction_id in in_place_claims:
            occupancy, _ = in_place_claims[deduction_id]
            deduction_details.append({
                "id": deduction_id, "before": asdict(deduction.before), "after": asdict(deduction.after),
                "source": deduction.source, "in_place_occupancy_id": occupancy.id,
                "assigned_transition_id": None, "reason": "in_place_claim",
                "auto": _in_auto(auto_spans, deduction.after.evidence_start_video_time_ms),
            })
            continue
        candidates, preferred, late, disappeared, taken, stayed = [], [], [], [], [], []
        free_only, free_conflicts = [], []
        # Under AUTO nothing is raised; the played card is the one replaced
        # right after the spend.
        in_auto = _in_auto(auto_spans, deduction.after.evidence_start_video_time_ms)
        auto_replaced = []
        for index, transition in enumerate(transitions):
            if not (_key(transition.old.started) <= _deduction_key(deduction.before)
                    and _key(transition.old.started) < _deduction_key(deduction.after) <= _key(transition.new.started)):
                continue
            if index in not_played:
                continue
            # A card the state machine saw reach a free-only version cannot pay
            # (Hina's queued Final Song took NY Fuuka's spend at hlRVktpP7mc 8:04.93).
            guard = _zero_cost_card(walk, catalog, transition.old, deduction.after.evidence_start_video_time_ms, config)
            if guard == "excluded":
                free_only.append(index)
                continue
            if guard == "conflict":
                free_conflicts.append(index)
            # A card still in its slot after the spend did not pay it by leaving:
            # it was held and put back (CH0258 at 14:53 on hlRVktpP7mc). Cards
            # that pay and stay (Aris, Rio, Toki) were claimed in place above.
            if _stayed_after(transition.old, deduction, config, active_ms):
                stayed.append(index)
                continue
            candidates_by_transition[index].append(deduction_id)
            if not available(index, deduction_id):
                taken.append(index)
                continue
            burst = _compatible_burst(transition, deduction, config)
            late_burst = None if burst is not None else _compatible_burst(transition, deduction, config, late=True)
            # A short replacement needs independent position AND cost support.
            outgoing_supported = (transition.old.confirmed is not None
                                  or transition.old.id not in incoming_occupancies)
            raised = burst or late_burst
            if ((transition.new.confirmed is not None or raised is not None)
                    and (outgoing_supported or raised is not None)):
                candidates.append(index)
                if burst is not None:
                    preferred.append(index)
                elif late_burst is not None:
                    late.append(index)
                elif _disappeared_at_deduction(transition, deduction, config):
                    disappeared.append(index)
                elif (in_auto and transition.new.started.video_time_ms
                      - deduction.after.evidence_start_video_time_ms <= config.auto_replacement_window_ms):
                    auto_replaced.append(index)
        if len(preferred) > 1:
            # Switch: a card put back just before another is played. The most
            # recent raise is the card actually played.
            ends = {index: _key(_compatible_burst(transitions[index], deduction, config)[-1])
                    for index in preferred}
            latest = max(ends.values())
            if sum(end == latest for end in ends.values()) == 1:
                preferred = [index for index, end in ends.items() if end == latest]
        eligible = preferred or late or disappeared or auto_replaced or candidates
        owner = eligible[0] if len(eligible) == 1 else None
        if owner is not None:
            owners[owner].append(deduction_id)
            if preferred or late:
                paid_by_raise.add(owner)
        deduction_details.append({
            "id": deduction_id, "before": asdict(deduction.before), "after": asdict(deduction.after),
            "source": deduction.source, "auto": in_auto,
            "candidate_transition_ids": candidates, "position_supported_transition_ids": preferred,
            "late_position_transition_ids": late,
            "disappearance_supported_transition_ids": disappeared,
            "auto_replacement_transition_ids": auto_replaced,
            "already_paid_transition_ids": taken,
            "stayed_transition_ids": stayed,
            "free_only_transition_ids": free_only, "free_only_conflict_transition_ids": free_conflicts,
            "in_place_claim_rejected": deduction_id in walk.rejected_claims,
            "assigned_transition_id": owner,
            "reason": "unique_position_match" if owner is not None and preferred else
                      "unique_late_position_match" if owner is not None and late else
                      "unique_disappearance_match" if owner is not None and disappeared else
                      "unique_auto_replacement_match" if owner is not None and auto_replaced else
                      "unique_temporal_match" if owner is not None else
                      "ambiguous_ownership" if eligible else "no_supported_transition",
        })
    uses, decisions, use_by_decision = [], [], {}
    for index, transition in enumerate(transitions):
        old, new = transition.old, transition.new
        assigned = owners[index]
        # Disjoint deductions within one occupancy do not establish which spend
        # consumed it. Only consecutive uniquely-owned decreases may be grouped.
        consecutive = all(_consecutive_deductions(deductions[a], deductions[b])
                          for a, b in zip(assigned, assigned[1:]))
        if not consecutive:
            for deduction_id in assigned:
                deduction_details[deduction_id].update(assigned_transition_id=None, reason="multiple_separate_deductions")
            assigned = []
        selected_burst = old.raised[-1] if old.raised else None
        position_close = bool(selected_burst and _position_is_close(selected_burst[-1], new.started, raids, config, row_indexes))
        cost_supported = bool(assigned)
        if cost_supported:
            selected_burst = (_compatible_burst(transition, deductions[assigned[0]], config)
                              or _compatible_burst(transition, deductions[assigned[0]], config, late=True))
        position_supported = bool(selected_burst) if cost_supported else position_close
        outgoing_supported = old.confirmed is not None or old.id not in incoming_occupancies
        transformation, expired = index in transformations, index in walk.expired
        supported = index not in not_played and (
            (cost_supported and (outgoing_supported or position_supported))
            or (position_close and new.confirmed is not None and outgoing_supported))
        # Under AUTO a confirmed card that leaves for a confirmed replacement
        # was played, unless the cost was readable and did not drop (death, misread).
        last_ms = old.observations[-1].video_time_ms
        auto_change = (not supported and index not in not_played and bool(auto_spans)
                       and not candidates_by_transition[index]
                       and old.confirmed is not None and new.confirmed is not None
                       and _in_auto(auto_spans, last_ms)
                       and not _cost_covers(points, last_ms - config.auto_replacement_window_ms,
                                            new.started.video_time_ms))
        if auto_change:
            supported, selected_burst = True, None
        decision = {
            "id": index, "x_slot": old.slot, "outgoing_occupancy_id": old.id,
            "incoming_occupancy_id": new.id, "outgoing_card_id": old.identity.skill_card_id,
            "incoming_card_id": new.identity.skill_card_id,
            "outgoing_copy": old.identity.copy, "incoming_copy": new.identity.copy,
            "last_outgoing_observation": _stamp(old.observations[-1]),
            "replacement_onset": _stamp(new.started),
            "replacement_confirmation": _stamp(new.confirmed) if new.confirmed else None,
            "candidate_deduction_ids": candidates_by_transition[index], "deduction_ids": assigned,
            "status": "confirmed" if supported else "ambiguous" if candidates_by_transition[index] else "unsupported",
            "reason": "rio_copy_transformation" if transformation else "state_expired" if expired else
                      "cost_and_position" if cost_supported and position_supported else
                      "cost_only" if cost_supported else "auto_change" if auto_change else
                      "position_only" if supported else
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
            "timing_method": None, "execution_interval": None, "use": None, "paid": None,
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
                anchor = old.observations[-1] if auto_change else selected_burst[-1]
                lower, upper = _stamp(anchor), _stamp(new.started)
                timing_method = "position_estimate"
            evidence_start = selected_burst[0] if selected_burst else anchor
            evidence_start_key = min(_key(evidence_start), (lower["video_time_ms"], lower["frame_index"]))
            end = new.confirmed or new.started
            timer = anchor.raid.timer or None
            paid = _paid(cost_supported, evidence_start_key[0], new.started.video_time_ms, points, deductions)
            use = SkillCardUse(
                attempt_index, team_index, anchor.frame_index, anchor.video_time_ms,
                timer, parse_raid_timer_ms(timer or ""), old.slot, old.identity.skill_card_id,
                old.identity.character_id, before, after, inferred,
                evidence_start_key[1], evidence_start_key[0],
                end.frame_index, end.video_time_ms, position_supported,
                bool(selected_burst and any(row.raid.brightness_darkened_triggered for row in selected_burst)),
                cost_supported, "confirmed", old.identity.copy,
                _in_auto(tag_spans, anchor.video_time_ms), cost_reduction=_cost_reduction(inferred, paid),
            )
            use_by_decision[index] = len(uses)
            uses.append(use)
            decision.update(timing_method=timing_method, execution_interval={"start": lower, "end": upper},
                            use=asdict(use), paid=paid)
        decisions.append(decision)
    family_history = {}
    if catalog is not None:
        family_history = _apply_stateful_families(
            catalog=catalog, config=config, attempt_index=attempt_index, team_index=team_index,
            occupancies=occupancies, deductions=deductions, claims=in_place_claims,
            decisions=decisions, uses=uses, use_by_decision=use_by_decision, by_key=by_key,
            points=points, tag_spans=tag_spans, walk=walk,
        )
    diagnostic = {
        "attempt_index": attempt_index, "team_index": team_index,
        "occupancies": [{
            "id": occupancy.id, "x_slot": occupancy.slot, **asdict(occupancy.identity),
            "observations": [_stamp(row) for row in occupancy.observations],
            "confirmation": _stamp(occupancy.confirmed) if occupancy.confirmed else None,
            "copy_window_start": ({"video_time_ms": occupancy.copy_window.start[0],
                                   "frame_index": occupancy.copy_window.start[1]}
                                  if occupancy.copy_window else None),
            "gaps": occupancy.gaps,
            "raised_bursts": [[_stamp(row) for row in burst] for burst in occupancy.raised],
        } for occupancy in occupancies],
        "deductions": deduction_details, "transitions": decisions,
        "stateful_families": family_history,
        "active_stateful_families": list(families), "copies_allowed": allow_copies,
        "family_walk": {"histories": walk.histories, "casts": walk.casts, "guard": walk.guard},
        "copy_windows": [{"x_slot": window.slot, "video_time_ms": window.start[0], "frame_index": window.start[1]}
                         for window in copy_windows],
        "auto_spans": [list(span) for span in auto_spans
                       if span[1] >= raids[0].video_time_ms and span[0] <= raids[-1].video_time_ms],
    }
    return SkillCardUseInferenceResult(tuple(sorted(uses, key=lambda use: (*_key(use), use.x_slot))), (diagnostic,), config)


_SOURCE_BARRIER_ONLY = frozenset({"gauge_accepted", "source_barrier"})


def _trusted_cost_value(item: ResolvedCostPoint, previous_gauge: float | None) -> float | None:
    """Cost value to use for spend detection, or None when the reading is untrusted.

    A gauge reading is trusted when safe, or when its only flag is the switch
    from the badge (``source_barrier``). A badge-only reading carries no
    fraction, so it is combined with the previous real gauge value g:
    same whole number -> g; next whole number -> the badge; lower -> badge + frac(g).
    Anything else (jump of 2+ up, no previous gauge) is untrusted.
    """
    if item.source == "gauge":
        if item.value is None:
            return None
        if item.safe_for_inference or set((item.reason or "").split(";")) <= _SOURCE_BARRIER_ONLY:
            return float(item.value)
        return None
    if item.source != "badge_fallback" or item.raw_badge_value is None or previous_gauge is None:
        return None
    badge = float(item.raw_badge_value)
    whole = math.floor(previous_gauge)
    if badge == whole:
        return previous_gauge
    if badge == whole + 1:
        return badge
    if badge < whole:
        return badge + (previous_gauge - whole)
    return None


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
        last_time: int | None = None
        previous_gauge: float | None = None
        for item in resolved:
            value = _trusted_cost_value(item, previous_gauge)
            if value is None:
                last_time = None
                continue
            if item.source == "gauge":
                previous_gauge = value
            if last_time is None or item.video_time_ms - last_time > config.cost_max_gap_ms:
                continuity_run += 1
            points.append(_CostPoint(
                value=value, frame_index=item.frame_index,
                video_time_ms=item.video_time_ms,
                evidence_start_frame_index=item.frame_index,
                evidence_start_video_time_ms=item.video_time_ms,
                continuity_run=continuity_run,
            ))
            last_time = item.video_time_ms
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
