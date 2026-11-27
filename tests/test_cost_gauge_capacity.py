from __future__ import annotations

import math
import random
import sys
from pathlib import Path
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kronos_analyzer.cost_correction import observations_from_scene_raids  # noqa: E402
from kronos_analyzer.cost_gauge_capacity import (  # noqa: E402
    GaugeBar,
    GaugeCapacityConfig,
    GaugeSample,
    bar_from_gauge_diagnostics,
    refit_team_gauge,
)

LEFT, RIGHT = 100.0, 460.0


def _sample(fraction: float, true_capacity: float, stored_capacity: float, *,
            left: float = LEFT, right: float = RIGHT) -> GaugeSample:
    """A reading as the tracker would store it under ``stored_capacity``."""
    front = left + fraction * (right - left)
    raw = fraction * stored_capacity
    return GaugeSample(raw=raw, badge=math.floor(fraction * true_capacity + 1e-9),
                       bar=GaugeBar(stored_capacity, left, right, front))


def _team(true_capacity: float, stored: tuple[float, ...], count: int = 300) -> list[GaugeSample]:
    rng = random.Random(7)
    return [_sample(rng.uniform(0.05, 0.9), true_capacity, stored[i % len(stored)])
            for i in range(count)]


def test_vote_finds_each_capacity_from_the_badge_without_reaching_ten() -> None:
    for true_capacity in (10.0, 10.5, 11.0):
        samples = _team(true_capacity, (true_capacity,))
        assert max(s.badge for s in samples) <= 9 or true_capacity > 10
        refit = refit_team_gauge(samples)
        assert refit.conclusive
        assert refit.capacity == true_capacity


def test_mislabeled_frames_are_rescaled_to_the_team_capacity() -> None:
    # The detector flipped between 10.5 and 10.0 inside one 10.5 team.
    samples = _team(10.5, (10.5, 10.5, 10.5, 10.0))
    refit = refit_team_gauge(samples)
    assert refit.capacity == 10.5
    for sample, value in zip(samples, refit.values):
        expected = (sample.bar.front - LEFT) / (RIGHT - LEFT) * 10.5
        assert abs(value - expected) < 1e-9
        if sample.bar.capacity == 10.5:
            assert value == sample.raw  # untouched frames keep full precision


def test_inconclusive_vote_keeps_the_detectors_most_common_capacity() -> None:
    samples = _team(10.5, (10.5, 10.5, 10.0), count=30)
    refit = refit_team_gauge(samples)
    assert not refit.conclusive
    assert refit.capacity == 10.5


def test_low_cost_only_team_is_not_voted() -> None:
    rng = random.Random(3)
    samples = [_sample(rng.uniform(0.0, 0.25), 10.5, 10.0) for _ in range(300)]
    refit = refit_team_gauge(samples)
    assert not refit.conclusive and refit.votes == 0
    assert refit.capacity == 10.0


def test_bad_geometry_is_remeasured_against_the_team_bar() -> None:
    samples = _team(10.0, (10.0,))
    # Same true fill, but a lattice locked on the wrong pitch: narrow bar.
    bad = _sample(0.5, 10.0, 10.0, right=LEFT + 0.89 * (RIGHT - LEFT))
    bad = GaugeSample(raw=0.5 * 10.0 * 1.12, badge=5, bar=GaugeBar(
        10.0, LEFT, LEFT + 0.89 * (RIGHT - LEFT), LEFT + 0.5 * (RIGHT - LEFT)))
    refit = refit_team_gauge(samples + [bad])
    assert abs(refit.values[-1] - 5.0) < 1e-9
    unfixable = GaugeSample(raw=4.0, badge=4, bar=GaugeBar(10.0, LEFT, LEFT + 300.0, None))
    assert refit_team_gauge(samples + [unfixable]).values[-1] is None


def test_samples_without_geometry_pass_through() -> None:
    samples = [GaugeSample(raw=3.2, badge=3, bar=None), GaugeSample(raw=None, badge=None, bar=None)]
    refit = refit_team_gauge(samples)
    assert refit.capacity is None and refit.values == (3.2, None)


def test_negative_readings_keep_their_sign() -> None:
    samples = _team(10.5, (10.0,))
    negative = GaugeSample(raw=-1.0, badge=-1, bar=GaugeBar(10.0, LEFT, RIGHT, LEFT + 0.1 * (RIGHT - LEFT)))
    refit = refit_team_gauge(samples + [negative])
    assert refit.values[-1] < 0
    assert abs(refit.values[-1] - -1.05) < 1e-9


def test_diagnostics_parser_requires_an_accepted_reading_with_geometry() -> None:
    good = {"accepted": True, "capacity": 10.5, "region_xyxy": [1000, 50, 1500, 90],
            "bar_quad_xy": [[8.0, 7.0], [480.0, 7.0], [480.0, 28.0], [8.0, 28.0]],
            "fill_front_x": 260.0}
    bar = bar_from_gauge_diagnostics(good)
    assert bar == GaugeBar(10.5, 1008.0, 1480.0, 1260.0)
    assert bar_from_gauge_diagnostics({**good, "accepted": False}) is None
    assert bar_from_gauge_diagnostics({"accepted": True, "capacity": 10.0}) is None
    assert bar_from_gauge_diagnostics(None) is None


def _scene(frame: int, sample: GaugeSample, detector_capacity: float) -> SimpleNamespace:
    bar = sample.bar
    return SimpleNamespace(
        frame_index=frame, video_time_ms=frame * 200,
        raid=SimpleNamespace(timer=f"02:{59 - frame // 5:02d}.{(frame % 5) * 200:03d}",
                             cost_gauge_raw=sample.raw, cost=sample.badge),
        scene_diagnostics={
            "cost_gauge": {"accepted": True, "issue": None, "capacity": detector_capacity,
                           "region_xyxy": [0, 0, 600, 40],
                           "bar_quad_xy": [[bar.left, 7.0], [bar.right, 7.0], [bar.right, 28.0], [bar.left, 28.0]],
                           "fill_front_x": bar.front},
            "fields": [],
        })


def test_scene_adapter_refits_the_team_to_one_capacity() -> None:
    samples = _team(10.5, (10.5, 10.5, 10.5, 10.0), count=200)
    scenes = [_scene(i + 1, s, s.bar.capacity) for i, s in enumerate(samples)]
    adapted = observations_from_scene_raids(scenes)
    assert {item.gauge_capacity for item in adapted} == {10.5}
    for sample, item in zip(samples, adapted):
        assert abs(item.gauge_value - (sample.bar.front - LEFT) / (RIGHT - LEFT) * 10.5) < 1e-9


def test_scene_adapter_leaves_frames_with_a_failed_gauge_alone() -> None:
    scene = SimpleNamespace(
        frame_index=1, video_time_ms=200,
        raid=SimpleNamespace(timer="02:59.800", cost_gauge_raw=3.2, cost=3),
        scene_diagnostics={"cost_gauge": {"accepted": False, "issue": "cached_geometry_unverified"},
                           "fields": []})
    adapted = observations_from_scene_raids([scene])[0]
    assert adapted.gauge_value == 3.2 and not adapted.gauge_reliable


def test_shifted_bar_is_remeasured_but_a_small_drift_keeps_its_own_reading() -> None:
    samples = _team(10.0, (10.0,))
    front = LEFT + 0.5 * (RIGHT - LEFT)
    shift = 0.4 * (RIGHT - LEFT) / 10  # same width, lattice locked 0.4 segment to the right
    shifted = GaugeSample(raw=(front - (LEFT + shift)) / (RIGHT - LEFT) * 10, badge=5,
                          bar=GaugeBar(10.0, LEFT + shift, RIGHT + shift, front))
    drift = 3.0  # px, well under a tenth of a 36 px segment
    drifted = GaugeSample(raw=(front - (LEFT + drift)) / (RIGHT - LEFT) * 10, badge=5,
                          bar=GaugeBar(10.0, LEFT + drift, RIGHT + drift, front))
    refit = refit_team_gauge(samples + [shifted, drifted])
    assert abs(refit.values[-2] - 5.0) < 1e-9
    assert refit.values[-1] == drifted.raw
