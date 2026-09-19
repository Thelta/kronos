"""Shared, non-persistent corrections for reviewed downstream consumers."""
from __future__ import annotations

from typing import Any, Iterable, Mapping

from .session_aggregator import SceneObservation, SessionSummary

CORRECTION_POLICY_VERSION = "reviewed-timeline-1"


def apply_cost_corrections(
    observations: Iterable[SceneObservation],
    summaries: list[SessionSummary],
    *,
    reviewed_rosters: Mapping[tuple[int, int], tuple[str, ...]] | None = None,
    raid_boss: str | None = None,
) -> dict[int, Any]:
    """Fill resolved fields, preserving raw badge and gauge values on every tick.

    Bounds identify the reviewed team, not its potentially changing ordinal.
    Unknown rosters are deliberately unconstrained by character absence.
    """
    from .cost_correction import RosterCostContext, resolve_scene_observation_costs

    require_supported_cost_boss(raid_boss)
    observations = tuple(observations)
    reviewed_rosters = reviewed_rosters or {}
    points: dict[int, Any] = {}
    for summary in summaries:
        for team in summary.teams:
            key = (team.started_at_frame_index, team.ended_at_frame_index)
            sids = reviewed_rosters.get(key)
            roster = RosterCostContext(canonical_sids=sids or (), complete=sids is not None)
            raids = [o for o in observations if o.raid is not None and
                     key[0] <= o.frame_index <= key[1]]
            corrected = resolve_scene_observation_costs(raids, roster=roster)
            by_frame = {p.frame_index: p for p in corrected}
            points.update(by_frame)
            for tick in team.raid_timeline:
                point = by_frame.get(tick.frame_index)
                tick.cost_resolved = point.value if point else None
                tick.cost_source = point.source if point else "unresolved"
                tick.cost_correction_reason = point.reason if point else "no_observation"
                tick.cost_safe_for_inference = bool(point and point.safe_for_inference)
    return points


def require_supported_cost_boss(raid_boss: str | None) -> None:
    """Reject the owner's unsupported Yesod mechanics before runtime setup."""
    if not raid_boss:
        return
    from .raid_boss_catalog import resolve_raid_boss
    try:
        canonical = resolve_raid_boss(raid_boss).label
    except ValueError:
        canonical = raid_boss
    if "yesod" in canonical.casefold() or "イェソド" in canonical or "예소드" in canonical:
        raise ValueError("Yesod analysis and cost correction are unsupported until lantern cost mechanics are implemented")
