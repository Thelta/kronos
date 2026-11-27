"""Decoder-side AUTO/HUD signals match the per-frame readers they replace."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from test_hud_anchor import _frame_with_button

torch = pytest.importorskip("torch")


class _Batch:
    def __init__(self, data, pts):
        self.data, self.pts_seconds = data, pts

    def __len__(self):
        return int(self.data.shape[0])


class _Decoder:
    """TorchCodec-shaped decoder over a fixed list of RGB frames, 200 ms apart."""

    def __init__(self, frames):
        self._frames = frames

    def __len__(self):
        return len(self._frames)

    def get_frames_in_range(self, start, stop):
        return _Batch(torch.stack(self._frames[start:stop]), [index * 0.2 for index in range(start, stop)])


def _rgb(image_bgr):
    return torch.from_numpy(image_bgr[..., ::-1].copy())


def _sequence():
    button, dim = _rgb(_frame_with_button()), _rgb(_frame_with_button(dim=0.38))
    gone = _rgb(_frame_with_button(button=False, seed=1))
    moved = _rgb(_frame_with_button(letterbox=94))
    # Found, held, lost for longer than reacquire_after_misses, then re-found at a
    # new box in the middle of a batch.
    return [button] * 3 + [dim] * 2 + [gone] * 18 + [moved] * 17


def _source(frames):
    from kronos_analyzer.video import TorchCodecVideoSource

    return TorchCodecVideoSource(lambda *_args, **_kwargs: _Decoder(frames), decode_batch_size=8)


def test_batched_signals_equal_per_frame_reads(tmp_path: Path):
    from kronos_analyzer.burst_sampling import frame_auto_goldness, load_auto_button_config
    from kronos_analyzer.hud_anchor import HudAnchorTracker
    from kronos_analyzer.video import _batch_luma

    frames = _sequence()
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"")
    config, batched_tracker = load_auto_button_config(), HudAnchorTracker()
    decoded = list(
        _source(frames).iter_frames(video, auto_button_config=config, hud_tracker=batched_tracker)
    )

    reference_tracker = HudAnchorTracker()
    expected = []
    for index, tensor in enumerate(frames):
        frame = SimpleNamespace(rgb_tensor=tensor, video_time_ms=index * 200)
        expected.append((frame_auto_goldness(frame, config), reference_tracker.read(frame)))

    assert [(frame.signals.auto_goldness, frame.signals.hud_luma) for frame in decoded] == expected
    assert [frame.luma for frame in decoded] == [
        value for start in range(0, len(frames), 8) for value in _batch_luma(torch.stack(frames[start:start + 8]), 8)
    ]
    assert batched_tracker.box == reference_tracker.box is not None
    # The sequence really exercised a found box, a drop and a re-find.
    hud = [value for _, value in expected]
    assert hud[0] is not None and hud[10] is None and hud[-1] is not None


def test_stable_box_reads_no_per_frame_patches(tmp_path: Path, monkeypatch):
    import kronos_analyzer.hud_anchor as hud_anchor
    from kronos_analyzer.burst_sampling import load_auto_button_config

    frames = [_rgb(_frame_with_button())] * 16
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"")
    calls = []
    original = hud_anchor.frame_luma_region
    monkeypatch.setattr(hud_anchor, "frame_luma_region", lambda *a, **k: calls.append(1) or original(*a, **k))
    tracker = hud_anchor.HudAnchorTracker()
    iterator = _source(frames).iter_frames(
        video, auto_button_config=load_auto_button_config(), hud_tracker=tracker
    )
    first = [next(iterator) for _ in range(8)]
    calls_after_first_batch = len(calls)
    second = list(iterator)

    assert all(frame.signals.hud_luma is not None for frame in first + second)
    # The first batch starts without a box, so it searches and reads per frame;
    # the second uses the batched patches only.
    assert calls_after_first_batch > 0 and len(calls) == calls_after_first_batch


def test_frames_carry_no_signals_without_readers(tmp_path: Path):
    frames = [_rgb(_frame_with_button())] * 3
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"")
    decoded = list(_source(frames).iter_frames(video))
    assert all(frame.signals is None and frame.luma is not None for frame in decoded)


def test_batched_readers_equal_single_frame_readers():
    from kronos_analyzer.burst_sampling import (
        load_auto_button_config,
        tensor_auto_goldness_value,
        tensor_auto_goldness_values,
    )
    from kronos_analyzer.hud_anchor import tensor_luma_region, tensor_luma_regions

    generator = torch.Generator().manual_seed(7)
    frames = list(torch.randint(0, 256, (5, 108, 192, 3), dtype=torch.uint8, generator=generator))
    config = load_auto_button_config()

    batched = tensor_auto_goldness_values(frames, config)
    assert torch.equal(batched, torch.stack([tensor_auto_goldness_value(frame, config) for frame in frames]))
    patches = tensor_luma_regions(frames, 150, 10, 181, 37)
    assert torch.equal(patches, torch.stack([tensor_luma_region(frame, 150, 10, 181, 37) for frame in frames]))
