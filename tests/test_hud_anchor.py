"""Pause-button (HUD anchor) dim signal: locating, reading, dim detection, storage."""

from __future__ import annotations

import tempfile
from pathlib import Path
from types import SimpleNamespace

from kronos_analyzer.burst_sampling import BaseFrame, LumaSample, detect_hud_dims, find_dims
from kronos_analyzer.config import BurstSamplingConfig

FRAME_MS = 1000 / 30


def _frame_with_button(*, dim: float = 1.0, letterbox: int = 0, button: bool = True, seed: int = 0):
    """A 1920x1080 BGR frame: textured battlefield, the native button pasted top-right."""
    import cv2
    import numpy as np

    from kronos_analyzer.hud_anchor import _native_template, load_hud_anchor_config

    rng = np.random.default_rng(seed)
    frame = rng.integers(40, 160, size=(1080, 1920, 3), dtype=np.uint8)
    frame = cv2.GaussianBlur(frame, (9, 9), 0)
    frame[:letterbox] = 0
    if button:
        data = (Path(__file__).resolve().parents[1] / "src/kronos_analyzer/data"
                / load_hud_anchor_config().template).read_bytes()
        rgba = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        scaled = cv2.resize(rgba, (100, 81), interpolation=cv2.INTER_AREA).astype(np.float32)
        alpha = scaled[..., 3:] / 255.0
        y, x = 32 + letterbox, 1799
        patch = frame[y:y + 81, x:x + 100].astype(np.float32)
        frame[y:y + 81, x:x + 100] = (scaled[..., :3] * alpha + patch * (1 - alpha)).astype(np.uint8)
        assert _native_template(load_hud_anchor_config().template)[0].shape == (126, 156)
    return (frame.astype(np.float32) * dim).astype(np.uint8)


def _read(tracker, image, time_ms=0):
    return tracker.read(SimpleNamespace(image_array=image, video_time_ms=time_ms))


def test_tracker_finds_the_button_and_reads_its_plate():
    from kronos_analyzer.hud_anchor import HudAnchorTracker

    tracker = HudAnchorTracker()
    value = _read(tracker, _frame_with_button())
    assert tracker.match_score is not None and tracker.match_score >= 0.9
    x, y, width, height = tracker.box
    assert abs(x - 1799) <= 2 and abs(y - 32) <= 2 and abs(height - 81) <= 2
    assert value is not None and value > 200


def test_hold_dims_the_reading_but_keeps_the_lock():
    from kronos_analyzer.hud_anchor import HudAnchorTracker

    tracker = HudAnchorTracker()
    normal = _read(tracker, _frame_with_button())
    held = _read(tracker, _frame_with_button(dim=0.38), time_ms=33)
    assert held is not None and 0.3 < held / normal < 0.45
    assert tracker.box is not None


def test_letterboxed_frame_is_found_lower_down():
    from kronos_analyzer.hud_anchor import HudAnchorTracker

    tracker = HudAnchorTracker()
    assert _read(tracker, _frame_with_button(letterbox=94)) is not None
    assert abs(tracker.box[1] - (32 + 94)) <= 2


def test_no_button_reads_nothing_and_searches_at_most_once_per_interval(monkeypatch):
    import kronos_analyzer.hud_anchor as hud_anchor

    calls = []
    original = hud_anchor.locate_anchor
    monkeypatch.setattr(hud_anchor, "locate_anchor", lambda *a, **k: calls.append(1) or original(*a, **k))
    tracker = hud_anchor.HudAnchorTracker()
    image = _frame_with_button(button=False)
    assert [_read(tracker, image, t) for t in (0, 500, 999, 1000)] == [None] * 4
    assert tracker.box is None and len(calls) == 2


def test_losing_the_button_drops_the_box_after_repeated_misses():
    from kronos_analyzer.hud_anchor import HudAnchorTracker

    tracker = HudAnchorTracker()
    _read(tracker, _frame_with_button())
    gone = _frame_with_button(button=False, seed=1)
    for step in range(tracker.config.reacquire_after_misses):
        assert _read(tracker, gone, 33 * (step + 1)) is None
    assert tracker.box is None


def _samples(duration_ms, luma_at, hud_at):
    out = []
    for index in range(int(duration_ms / FRAME_MS)):
        time = round(index * FRAME_MS)
        out.append(LumaSample(index, time, float(luma_at(time)), hud_at(time)))
    return out


def test_hud_dims_ignore_lighting_and_start_at_the_hold():
    # Whole-frame luma drifts down 10 at 1.0 s (an effect) and the hold starts at 3.0 s;
    # the button only changes for the hold.
    samples = _samples(
        6_000,
        lambda t: 95 - (10 if t >= 1_000 else 0) - (40 if 3_000 <= t < 4_000 else 0),
        lambda t: 74.0 if 3_000 <= t < 4_000 else 195.0,
    )
    dims = detect_hud_dims(samples, BurstSamplingConfig())
    assert len(dims) == 1
    assert abs(dims[0].start_ms - 3_000) <= FRAME_MS and abs(dims[0].end_ms - 4_000) <= FRAME_MS


def test_short_note_hold_is_a_dim():
    samples = _samples(2_000, lambda t: 95, lambda t: 74.0 if 1_000 <= t < 1_070 else 195.0)
    dims = detect_hud_dims(samples, BurstSamplingConfig())
    assert len(dims) == 1 and dims[0].end_ms - dims[0].start_ms < 120


def test_find_dims_uses_the_button_when_covered_and_luma_otherwise():
    luma_at = lambda t: 95 - (40 if 3_000 <= t < 4_000 else 0) - (12 if 1_000 <= t < 2_000 else 0)
    base = [BaseFrame(index, round(index * FRAME_MS), "raid") for index in range(0, 180, 6)]
    covered = _samples(6_000, luma_at, lambda t: 74.0 if 3_000 <= t < 4_000 else 195.0)
    _, _, dims = find_dims(covered, base, [], BurstSamplingConfig())
    assert [round(d.start_ms / 1000) for d in dims] == [3]
    missing = _samples(6_000, luma_at, lambda t: None)
    _, _, fallback = find_dims(missing, base, [], BurstSamplingConfig())
    # Whole-frame luma also sees the 12-point effect at 1 s as a dim.
    assert [round(d.start_ms / 1000) for d in fallback] == [1, 3]


def test_hud_luma_round_trips_through_the_store_and_reader():
    import duckdb
    from kronos_analyzer.analysis_store import VideoAnalysisStore
    from test_raid_skills import _artifacts

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "video.duckdb"
        store = VideoAnalysisStore(output_path=path, source_video_path="test.mp4", analysis_fps=10,
                                   artifacts=_artifacts())
        store.record_frame_luma(0, 0, 100.0, auto_goldness=1.0, hud_luma=195.5)
        store.record_frame_luma(1, 33, 99.0)
        store.finalize()
        with duckdb.connect(str(path), read_only=True) as db:
            rows = db.execute("select frame_index, hud_luma from frame_luma order by 1").fetchall()
        assert rows == [(0, 195.5), (1, None)]
