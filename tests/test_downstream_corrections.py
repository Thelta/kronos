from types import SimpleNamespace

import pytest

from kronos_analyzer.downstream import apply_cost_corrections, require_supported_cost_boss
from kronos_analyzer.raid import RaidResult
from kronos_analyzer.session_aggregator import SceneObservation


def test_downstream_preserves_raw_measurements_and_resolves_per_team():
    raids = [SceneObservation(frame_index=i, video_time_ms=i * 200, scene="raid",
                             raid=RaidResult(boss_remaining_hp=None, boss_total_hp=None,
                                             timer=f"02:59.{800-i*200:03d}", cost=3,
                                             cost_gauge_raw=value))
             for i, value in enumerate((3.1, 3.15, 3.2))]
    ticks = [SimpleNamespace(frame_index=i, cost=3, cost_gauge_raw=value)
             for i, value in enumerate((3.1, 3.15, 3.2))]
    team = SimpleNamespace(started_at_frame_index=0, ended_at_frame_index=2, raid_timeline=ticks)
    points = apply_cost_corrections(raids, [SimpleNamespace(teams=[team])],
                                   reviewed_rosters={(0, 2): ("10001",)})
    assert len(points) == 3
    assert ticks[1].cost_resolved == 3.15
    assert ticks[1].cost == 3
    assert ticks[1].cost_gauge_raw == 3.15
    assert ticks[1].cost_source == "gauge"


@pytest.mark.parametrize("boss", ["Yesod", "Decagrammaton: Yesod", "イェソド", "叶索德"])
def test_yesod_rejected_before_any_model_setup(boss):
    with pytest.raises(ValueError, match="unsupported"):
        require_supported_cost_boss(boss)


def test_other_boss_is_supported():
    require_supported_cost_boss("Binah")
