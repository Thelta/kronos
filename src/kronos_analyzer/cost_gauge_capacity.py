"""Team-local gauge capacity and capacity-independent fill fraction.

The cost bar keeps one physical width. Capacity (10, plus 0.5 per special unit
on the team) only sets the segment pitch, so a frame's fill fraction of the bar
does not depend on it, while ``cost = fraction * capacity`` does. Capacity is
constant for one team, so it is decided from every frame of the team: the
capacity whose ``floor(cost)`` agrees with the badge most often wins. That
needs no separators, which are invisible on empty segments in dark scenes.

Pure Python: it works on stored gauge diagnostics and never decodes frames.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
from statistics import median
from typing import Any, Mapping, Sequence


@dataclass(frozen=True, slots=True)
class GaugeCapacityConfig:
    allowed_capacities: tuple[float, ...] = (10.0, 10.5, 11.0)
    # A 5% capacity step moves cost by 0.15-0.45 here, enough to flip floor().
    # Below 3 the steps are too small to tell apart; the badge tops out near 9.
    vote_badge_min: int = 3
    vote_badge_max: int = 9
    min_vote_frames: int = 60
    min_vote_margin: float = 0.05
    # A frame whose bar is wider, narrower or shifted against the team's bar
    # (a fraction of one segment for the shift) is a bad geometry.
    span_tolerance: float = 0.03
    shift_tolerance: float = 0.10


@dataclass(frozen=True, slots=True)
class GaugeBar:
    """One accepted reading's geometry in full-frame x coordinates."""

    capacity: float
    left: float
    right: float
    front: float | None


@dataclass(frozen=True, slots=True)
class GaugeSample:
    raw: float | None
    badge: int | None
    bar: GaugeBar | None


@dataclass(frozen=True, slots=True)
class GaugeRefit:
    capacity: float | None
    conclusive: bool
    rates: Mapping[float, float]
    votes: int
    values: tuple[float | None, ...]


def bar_from_gauge_diagnostics(diagnostics: Any) -> GaugeBar | None:
    """Rebuild a reading's bar from ``scene_diagnostics['cost_gauge']``."""
    if not isinstance(diagnostics, Mapping) or diagnostics.get("accepted") is not True:
        return None
    try:
        capacity = float(diagnostics["capacity"])
        origin = float(diagnostics["region_xyxy"][0])
        quad = diagnostics["bar_quad_xy"]
        left, right = origin + float(quad[0][0]), origin + float(quad[2][0])
        front = diagnostics.get("fill_front_x")
        front = None if front is None else origin + float(front)
    except (KeyError, IndexError, TypeError, ValueError):
        return None
    if not (math.isfinite(capacity) and capacity > 0 and right > left):
        return None
    return GaugeBar(capacity, left, right, front)


def refit_team_gauge(
    samples: Sequence[GaugeSample], config: GaugeCapacityConfig | None = None,
) -> GaugeRefit:
    """Decide one capacity for a team and rescale every reading to it.

    Samples without bar geometry pass through unchanged. A reading whose bar
    width or position disagrees with the team's is re-measured against the
    team's median bar, or dropped when its fill front is unknown.
    """
    cfg = config or GaugeCapacityConfig()
    unchanged = tuple(sample.raw for sample in samples)
    usable = [s for s in samples if s.raw is not None and s.bar is not None]
    if not usable:
        return GaugeRefit(None, False, {}, 0, unchanged)
    span = median(s.bar.right - s.bar.left for s in usable)
    wide_enough = [s for s in usable
                   if abs((s.bar.right - s.bar.left) - span) <= cfg.span_tolerance * span]
    if not wide_enough:
        return GaugeRefit(None, False, {}, 0, unchanged)
    left = median(s.bar.left for s in wide_enough)
    right = median(s.bar.right for s in wide_enough)

    def sound(bar: GaugeBar) -> bool:
        shift = cfg.shift_tolerance * (right - left) / bar.capacity
        return (abs((bar.right - bar.left) - span) <= cfg.span_tolerance * span
                and abs(bar.left - left) <= shift and abs(bar.right - right) <= shift)

    trusted = [s for s in usable if sound(s.bar)]
    if not trusted:
        return GaugeRefit(None, False, {}, 0, unchanged)

    def fraction(sample: GaugeSample) -> float | None:
        bar = sample.bar
        if sample.raw is None or bar is None:
            return None
        if sound(bar):
            return min(1.0, abs(sample.raw) / bar.capacity)
        if bar.front is None:
            return None
        return min(1.0, max(0.0, (bar.front - left) / (right - left)))

    voters = [
        (fraction(s), s.badge) for s in trusted
        if s.badge is not None and cfg.vote_badge_min <= s.badge <= cfg.vote_badge_max
    ]
    rates = {
        hypothesis: (sum(math.floor(f * hypothesis + 1e-9) == badge for f, badge in voters)
                     / len(voters)) if voters else 0.0
        for hypothesis in cfg.allowed_capacities
    }
    ranked = sorted(rates, key=lambda h: (-rates[h], h))
    margin = rates[ranked[0]] - rates[ranked[1]] if len(ranked) > 1 else 1.0
    conclusive = len(voters) >= cfg.min_vote_frames and margin >= cfg.min_vote_margin
    if conclusive:
        capacity = ranked[0]
    else:
        # No usable vote: keep the detector's most common capacity for the team.
        counts = Counter(s.bar.capacity for s in trusted)
        capacity = min(counts, key=lambda c: (-counts[c], c))

    values: list[float | None] = []
    for sample in samples:
        if sample.raw is None or sample.bar is None:
            values.append(sample.raw)
            continue
        if sound(sample.bar) and sample.bar.capacity == capacity:
            values.append(sample.raw)  # nothing to rescale; keep full precision
            continue
        f = fraction(sample)
        values.append(None if f is None
                      else math.copysign(f * capacity, sample.raw) if sample.raw else 0.0)
    return GaugeRefit(capacity, conclusive, rates, len(voters), tuple(values))
