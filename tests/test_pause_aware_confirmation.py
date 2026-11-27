from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from kronos_analyzer.session_aggregator import SceneObservation
from kronos_analyzer.skill_card_use_inference import (
    SkillCardUseInferenceConfig, _active_times, _track_occupancies,
)
from test_copy_identity import card, row

CONFIG = SkillCardUseInferenceConfig()


def gameplay(index, time_ms):
    return replace(row(index, card(0, "A")), video_time_ms=time_ms)


def pause(index, time_ms):
    return SceneObservation(index * 12, time_ms, "raid_pause")


def confirmed(observations):
    raids = [item for item in observations if item.scene == "raid"]
    occupancies, _ = _track_occupancies(raids, CONFIG, _active_times(observations, CONFIG))
    return [item for item in occupancies if item.slot == 0 and item.confirmed is not None]


class PauseAwareConfirmationTests(unittest.TestCase):
    def test_pause_stepping_confirms(self):
        # Gameplay frames 1.2 s apart in video time, a pause frame between each pair.
        observations = [gameplay(0, 0), pause(1, 1000), gameplay(2, 1200),
                        pause(3, 2200), gameplay(4, 2400)]
        self.assertEqual(len(confirmed(observations)), 1)

    def test_same_gaps_without_pauses_do_not_confirm(self):
        observations = [gameplay(0, 0), gameplay(2, 1200), gameplay(4, 2400)]
        self.assertEqual(confirmed(observations), [])

    def test_no_pauses_leaves_times_unchanged(self):
        observations = [gameplay(i, i * 200) for i in range(5)]
        self.assertEqual(_active_times(observations, CONFIG),
                         {item.frame_index: item.video_time_ms for item in observations})
        self.assertEqual(len(confirmed(observations)), 1)


if __name__ == "__main__":
    unittest.main()
