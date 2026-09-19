"""Read-only diagnostics for HP continuity between reviewed teams."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal


@dataclass(frozen=True)
class HPContinuityConfig:
    """Tolerance for small OCR disagreement at a team boundary."""

    tolerance_ratio: float = 0.001
    tolerance_absolute: int = 1_000


@dataclass(frozen=True)
class HPContinuityAssessment:
    status: Literal["match", "mismatch", "not_comparable"]
    previous_exit_hp: int | None
    next_entry_hp: int | None
    delta_hp: int | None
    tolerance_hp: int | None
    previous_frame_index: int | None
    next_frame_index: int | None
    reason: str | None = None
    warning: str | None = None


def assess_team_continuity(
    previous: Any,
    following: Any,
    *,
    config: HPContinuityConfig | None = None,
) -> HPContinuityAssessment:
    """Assess one boundary without changing HP or sequence membership.

    Callers must group teams by the reviewed logical sequence before invoking
    this function. A mismatch is supporting evidence only: edited footage,
    omitted frames, or OCR error are all possible explanations.
    """
    policy = config or HPContinuityConfig()
    previous_exit = _optional_int(getattr(previous, "exit_hp", None))
    next_entry = _optional_int(getattr(following, "entry_hp", None))
    previous_frame = _optional_int(getattr(previous, "ended_at_frame_index", None))
    next_frame = _optional_int(getattr(following, "started_at_frame_index", None))

    if previous_exit is None or next_entry is None:
        return _not_comparable(
            previous_exit,
            next_entry,
            previous_frame,
            next_frame,
            "missing_boundary_hp",
        )

    previous_total = _optional_int(getattr(previous, "total_hp", None))
    next_total = _optional_int(getattr(following, "total_hp", None))
    if previous_total is None or next_total is None:
        return _not_comparable(
            previous_exit,
            next_entry,
            previous_frame,
            next_frame,
            "missing_total_hp",
        )
    if previous_total != next_total:
        return _not_comparable(
            previous_exit,
            next_entry,
            previous_frame,
            next_frame,
            "incompatible_total_hp",
        )

    previous_phase = _boundary_phase(previous, last=True)
    next_phase = _boundary_phase(following, last=False)
    if previous_phase is not None and next_phase is not None and previous_phase != next_phase:
        return _not_comparable(
            previous_exit,
            next_entry,
            previous_frame,
            next_frame,
            "phase_transition",
        )

    tolerance = max(
        policy.tolerance_absolute,
        int(round(previous_total * policy.tolerance_ratio)),
    )
    delta = next_entry - previous_exit
    if abs(delta) <= tolerance:
        return HPContinuityAssessment(
            status="match",
            previous_exit_hp=previous_exit,
            next_entry_hp=next_entry,
            delta_hp=delta,
            tolerance_hp=tolerance,
            previous_frame_index=previous_frame,
            next_frame_index=next_frame,
        )

    direction = "higher" if delta > 0 else "lower"
    warning = (
        "cross_team_hp_mismatch: "
        f"next entry is {abs(delta)} HP {direction} than previous exit "
        f"(frames {previous_frame}->{next_frame}); possible OCR error, "
        "omitted footage, or edited/showcase segment"
    )
    return HPContinuityAssessment(
        status="mismatch",
        previous_exit_hp=previous_exit,
        next_entry_hp=next_entry,
        delta_hp=delta,
        tolerance_hp=tolerance,
        previous_frame_index=previous_frame,
        next_frame_index=next_frame,
        reason="boundary_hp_mismatch",
        warning=warning,
    )


def _boundary_phase(team: Any, *, last: bool) -> int | None:
    ticks = getattr(team, "raid_timeline", None) or ()
    ordered = reversed(ticks) if last else iter(ticks)
    for tick in ordered:
        phase = _optional_int(getattr(tick, "phase_index", None))
        if phase is not None:
            return phase
    return None


def _not_comparable(
    previous_exit: int | None,
    next_entry: int | None,
    previous_frame: int | None,
    next_frame: int | None,
    reason: str,
) -> HPContinuityAssessment:
    return HPContinuityAssessment(
        status="not_comparable",
        previous_exit_hp=previous_exit,
        next_entry_hp=next_entry,
        delta_hp=None,
        tolerance_hp=None,
        previous_frame_index=previous_frame,
        next_frame_index=next_frame,
        reason=reason,
    )


def _optional_int(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


__all__ = [
    "HPContinuityAssessment",
    "HPContinuityConfig",
    "assess_team_continuity",
]
