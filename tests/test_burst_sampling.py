from __future__ import annotations

import unittest

from kronos_analyzer.burst_sampling import (
    BaseFrame,
    LumaSample,
    TimerReading,
    detect_dims,
    pause_spans,
    plan_burst_frames,
)
from kronos_analyzer.config import BurstSamplingConfig

FRAME_MS = 1000 / 60
BASE_EVERY = 12  # 5 fps base pass on a 60 fps video
TIMER_START_MS = 180_000


def _video(duration_ms, luma_at, scene_at=lambda t: "raid", timer_at=None):
    """60 fps luma for every frame, plus 5 fps base frames and timer readings."""

    count = int(duration_ms / FRAME_MS)
    luma, base, timer = [], [], []
    for index in range(count):
        time = round(index * FRAME_MS)
        luma.append(LumaSample(index, time, float(luma_at(time))))
        if index % BASE_EVERY == 0:
            base.append(BaseFrame(index, time, scene_at(time)))
            if timer_at is not None and scene_at(time) == "raid":
                timer.append(TimerReading(time, round(timer_at(time))))
    return luma, base, timer


def _steady(level=80.0, **dims):
    spans = [(start, end, value) for start, end, value in dims.get("spans", ())]

    def at(time):
        for start, end, value in spans:
            if start <= time < end:
                return value
        return level

    return at


def _ends(plan):
    return list(plan.dim_ends_ms)


class DimDetectionTest(unittest.TestCase):
    def test_short_dim_has_one_end_at_its_recovery(self) -> None:
        luma, _base, _timer = _video(10_000, _steady(spans=[(4000, 4600, 60.0)]))
        dims = detect_dims(luma)
        self.assertEqual(len(dims), 1)
        self.assertAlmostEqual(dims[0].start_ms, 4000, delta=FRAME_MS)
        self.assertAlmostEqual(dims[0].end_ms, 4600, delta=FRAME_MS)

    def test_shallow_wobble_is_not_a_dim(self) -> None:
        luma, _base, _timer = _video(10_000, _steady(spans=[(4000, 4600, 74.0)]))
        self.assertEqual(detect_dims(luma), [])

    def test_long_hold_does_not_drag_the_level_onto_itself(self) -> None:
        luma, _base, _timer = _video(30_000, _steady(spans=[(5000, 17_000, 55.0)]))
        dims = detect_dims(luma)
        self.assertEqual([round(dim.end_ms / 100) for dim in dims], [170])

    def test_gap_in_eligible_frames_leaves_the_dim_without_an_end(self) -> None:
        luma, _base, _timer = _video(10_000, _steady(spans=[(4000, 6000, 60.0)]))
        cut = [sample for sample in luma if not 5000 <= sample.video_time_ms < 7000]
        self.assertEqual(detect_dims(cut), [])


class PostPassPlanTest(unittest.TestCase):
    def test_pause_opening_during_a_held_card_is_not_a_dim_end(self) -> None:
        # Card held from 4 s; PAUSE (bright menu) opens at 5 s while it is held,
        # closes at 8 s with the card still held, and the card is used at 10 s.
        def luma_at(time):
            if 5000 <= time < 8000:
                return 105.0
            if 4000 <= time < 10_000:
                return 55.0
            return 80.0

        def scene_at(time):
            return "raid_pause" if 5000 <= time < 8000 else "raid"

        luma, base, timer = _video(16_000, luma_at, scene_at)
        plan = plan_burst_frames(luma, base, timer)
        self.assertEqual([round(end / 100) for end in _ends(plan)], [100])
        burst_times = [luma[index].video_time_ms for index in plan.frame_indices]
        self.assertTrue(all(10_000 <= time < 10_650 for time in burst_times))

    def test_luma_alone_would_see_the_pause_opening(self) -> None:
        # Guard for the test above: without base-pass scenes the pause opening
        # is a recovery from the hold.
        def luma_at(time):
            if 5000 <= time < 8000:
                return 105.0
            if 4000 <= time < 10_000:
                return 55.0
            return 80.0

        luma, _base, _timer = _video(16_000, luma_at)
        self.assertIn(50, [round(dim.end_ms / 100) for dim in detect_dims(luma)])

    def test_window_is_twenty_fps_for_600_ms_and_skips_base_frames(self) -> None:
        luma, base, timer = _video(
            12_000,
            _steady(spans=[(5000, 5500, 60.0)]),
            timer_at=lambda time: TIMER_START_MS - time,
        )
        plan = plan_burst_frames(luma, base, timer)
        self.assertEqual(len(plan.dims), 1)
        end = plan.dims[0].end_ms
        base_indices = {frame.frame_index for frame in base}
        burst_times = [luma[index].video_time_ms for index in plan.frame_indices]
        self.assertFalse(base_indices & set(plan.frame_indices))
        self.assertTrue(all(end <= time < end + 600 for time in burst_times))
        # 12 targets at 50 ms, minus the 3 that coincide with 200 ms base frames.
        self.assertEqual(len(burst_times), 9)

    def test_window_is_measured_in_game_time(self) -> None:
        # The timer runs at 0.25x after the dim ends (another card is held),
        # so 600 game ms span 2.4 s of video.
        def timer_at(time):
            if time < 5500:
                return TIMER_START_MS - time
            return TIMER_START_MS - 5500 - (time - 5500) * 0.25

        luma, base, timer = _video(
            12_000, _steady(spans=[(5000, 5500, 60.0)]), timer_at=timer_at
        )
        plan = plan_burst_frames(luma, base, timer)
        burst_times = [luma[index].video_time_ms for index in plan.frame_indices]
        self.assertGreater(max(burst_times), 7500)
        self.assertLess(max(burst_times), 8000)

    def test_window_is_capped_when_game_time_stops(self) -> None:
        config = BurstSamplingConfig(max_window_ms=1000, frozen_timer_min_ms=10_000)

        def timer_at(time):
            return TIMER_START_MS - min(time, 5500)

        luma, base, timer = _video(
            12_000, _steady(spans=[(5000, 5500, 60.0)]), timer_at=timer_at
        )
        plan = plan_burst_frames(luma, base, timer, config)
        burst_times = [luma[index].video_time_ms for index in plan.frame_indices]
        self.assertLessEqual(max(burst_times) - plan.dims[0].end_ms, 1000)

    def test_no_frames_on_non_raid_scenes(self) -> None:
        # A dim ending as the result screen fades in, and one inside a menu.
        def scene_at(time):
            if time >= 9000:
                return "result"
            if 2000 <= time < 4000:
                return None
            return "raid"

        luma, base, timer = _video(
            14_000,
            _steady(spans=[(2500, 3000, 60.0), (8600, 9000, 60.0), (11_000, 11_500, 60.0)]),
            scene_at,
        )
        plan = plan_burst_frames(luma, base, timer)
        self.assertEqual(plan.frame_indices, ())

    def test_frames_near_a_non_raid_base_frame_are_dropped(self) -> None:
        def scene_at(time):
            return "raid_notification" if 6000 <= time < 6400 else "raid"

        luma, base, timer = _video(12_000, _steady(spans=[(5200, 5700, 60.0)]), scene_at)
        plan = plan_burst_frames(luma, base, timer)
        self.assertEqual(len(plan.dims), 1)
        burst_times = [luma[index].video_time_ms for index in plan.frame_indices]
        self.assertTrue(burst_times)
        self.assertTrue(all(time < 6000 - 100 for time in burst_times))


class PauseSpanTest(unittest.TestCase):
    def test_frozen_timer_is_a_pause_span(self) -> None:
        base = [BaseFrame(index, index * 200, "raid") for index in range(20)]
        timer = [
            TimerReading(index * 200, TIMER_START_MS - min(index * 200, 1000))
            for index in range(20)
        ]
        # Readings are 200 ms apart, so a frozen stretch needs a longer gap.
        timer = timer[:6] + timer[-1:]
        spans = pause_spans(base, timer)
        self.assertEqual(spans, [(1000, 3800)])

    def test_pause_scene_span_is_padded_and_merged(self) -> None:
        scenes = ["raid", "raid_pause", "raid_pause", "raid", "raid"]
        base = [BaseFrame(index, index * 200, scene) for index, scene in enumerate(scenes)]
        self.assertEqual(pause_spans(base, []), [(100 - 150, 500 + 150)])


class BurstSamplingConfigTest(unittest.TestCase):
    def test_rejects_window_beyond_cap(self) -> None:
        with self.assertRaises(ValueError):
            BurstSamplingConfig(window_game_ms=2000, max_window_ms=1000)


if __name__ == "__main__":
    unittest.main()
