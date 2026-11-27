"""Which character-select (formation) frames may contribute to a team roster.

Kept free of ``cv2``/OCR imports (config is plain dataclasses) so both the
live session aggregator and the read-only roster-review evidence reader can
share one rule.  Eligibility itself
is detected in :mod:`kronos_analyzer.character_select` (``StudentResult.eligible``);
this module only decides what a frame's per-slot flags mean for roster pooling.

Game rule relied on: a squad containing a "参加不可" student cannot be deployed.
A frame where ANY slot is flagged therefore shows a squad other than the one
being deployed (typically the player browsing an already-used 部隊 tab), so the
whole frame is dropped -- keeping its eligible slots would mix two squads.
Unknown eligibility (``None``: badge area hidden, or legacy payloads written
before the field existed) keeps the frame.

Which squad was deployed is decided first by the selected 部隊1-4 tab
(:func:`select_deployed_run`); the badge predicate is then a backstop on the
frames of that run.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Generic, Iterable, Mapping, Sequence, TypeVar

from .config import CHARACTER_SELECT_CONFIG

T = TypeVar("T")


def _field(frame: Any, name: str) -> Any:
    if isinstance(frame, Mapping):
        return frame.get(name)
    return getattr(frame, name, None)


def frame_selected_squad(frame: Any) -> int | None:
    value = _field(frame, "selected_squad")
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _time_ms(frame: Any) -> int:
    return int(_field(frame, "video_time_ms") or 0)


def _sampling_step_ms(frames: Sequence[Any]) -> int:
    """Sampling step of the episode: the smallest positive time step between
    consecutive frames (holes only ever make steps longer); 0 if unknown."""
    steps = [
        delta
        for delta in (_time_ms(b) - _time_ms(a) for a, b in zip(frames, frames[1:]))
        if delta > 0
    ]
    return min(steps) if steps else 0


def _has_students(frame: Any) -> bool:
    return bool(_field(frame, "students"))


def _slot_eligible(student: Any) -> bool | None:
    if isinstance(student, Mapping):
        value = student.get("eligible")
    else:
        value = getattr(student, "eligible", None)
    return value if isinstance(value, bool) else None


def is_deployable_formation_frame(students: Iterable[Any] | None) -> bool:
    """True unless some slot on this frame is explicitly ``eligible == False``.

    ``students`` may hold ``StudentResult`` objects or raw payload dicts (the
    ``"students"`` list of a stored character-select payload).
    """
    return not any(_slot_eligible(student) is False for student in students or ())


@dataclass(frozen=True)
class DeployedRunSelection(Generic[T]):
    """Outcome of :func:`select_deployed_run` for one formation episode.

    ``frames`` are the frames to pool into the roster vote.  Counts only cover
    frames that carry student rows (frames without any cannot change a vote).
    """

    frames: tuple[T, ...]
    # Frames of the deployed run before the badge backstop (all frames in the
    # fallback).
    run_frames: tuple[T, ...]
    # Squad number of the deployed run; None when no frame had a known tab.
    deployed_squad: int | None
    tab_known: bool
    used_count: int
    outside_run_count: int
    badge_dropped_count: int

    @property
    def badge_in_deployed_run(self) -> bool:
        """The tab-selected run still showed 参加不可: a tab or badge misread.

        The game refuses to deploy a squad holding a used student, so the last
        run of the deployed tab should never carry a badge.
        """
        return self.tab_known and self.badge_dropped_count > 0

    @property
    def all_ineligible(self) -> bool:
        """Student frames were considered but every one was badge-dropped."""
        return self.used_count == 0 and self.badge_dropped_count > 0


def select_deployed_run(
    frames: Sequence[T],
    *,
    editing_gap_ms: int | None = None,
) -> DeployedRunSelection[T]:
    """Pick the frames showing the squad that was actually deployed.

    ``frames`` are the time-ordered select frames of one episode; each exposes
    ``video_time_ms``, ``selected_squad`` (int or None) and ``students``
    (attributes or mapping keys).  The deployed squad is the tab selected on
    the last tab-known frame, and its frames are the *last continuous run* of
    that tab, walking back from the end.  The run breaks at

    * a frame showing a different known tab, or
    * an editing gap: tab-unknown select frames (student picker, preset
      editor) lasting at least ``editing_gap_ms`` between two consecutive
      tab-known frames.  Each tab-unknown frame lasts one sampling step (the
      episode's smallest frame-to-frame step), so at 5 fps five such frames
      reach 1000 ms.  Time with no select frame at all (a confirmation or
      start-skill dialog classified as another scene) is not counted: those
      dialogs do not edit the roster.

    Tab-unknown frames inside the run (tap circles, fades) and after its last
    tab-known frame are kept while their stretch is shorter than the gap.
    Unknown frames before the run's first tab-known frame belong to the break
    and are excluded -- unless the run was never broken, in which case a
    short stretch of them (a fade-in) is kept.  The badge predicate then drops
    any remaining frame showing a 参加不可 slot.  When no frame has a known
    tab, every frame is kept before the badge filter (the pre-tab behaviour).

    ``editing_gap_ms`` defaults to ``CharacterSelectSquadTabConfig.editing_gap_ms``.
    """
    if editing_gap_ms is None:
        editing_gap_ms = CHARACTER_SELECT_CONFIG.squad_tab.editing_gap_ms
    ordered = list(frames)
    known = [index for index, frame in enumerate(ordered) if frame_selected_squad(frame) is not None]
    if not known:
        run = ordered
        deployed: int | None = None
    else:
        deployed = frame_selected_squad(ordered[known[-1]])
        step_ms = _sampling_step_ms(ordered)
        start = known[-1]
        broken = False
        for previous, current in zip(reversed(known[:-1]), reversed(known[1:])):
            if frame_selected_squad(ordered[previous]) != deployed:
                broken = True
                break
            if (current - previous - 1) * step_ms >= editing_gap_ms:
                broken = True
                break
            start = previous
        if not broken:
            # The run reaches the episode's first tab-known frame: a short
            # stretch of unknown frames before it (fade-in) is kept.
            leading = start
            while start > 0 and (leading - start + 1) * step_ms < editing_gap_ms:
                start -= 1
        # Trailing unknown frames are kept while their stretch stays short.
        end = known[-1] + 1
        while end < len(ordered) and (end - known[-1]) * step_ms < editing_gap_ms:
            end += 1
        run = ordered[start:end]
    run_ids = {id(frame) for frame in run}
    kept = tuple(frame for frame in run if is_deployable_formation_frame(_field(frame, "students")))
    return DeployedRunSelection(
        frames=kept,
        run_frames=tuple(run),
        deployed_squad=deployed,
        tab_known=bool(known),
        used_count=sum(1 for frame in kept if _has_students(frame)),
        outside_run_count=sum(
            1 for frame in ordered if id(frame) not in run_ids and _has_students(frame)),
        badge_dropped_count=sum(
            1 for frame in run
            if _has_students(frame)
            and not is_deployable_formation_frame(_field(frame, "students"))),
    )


__all__ = [
    "DeployedRunSelection",
    "frame_selected_squad",
    "is_deployable_formation_frame",
    "select_deployed_run",
]
