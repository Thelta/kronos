"""Second-pass (burst) runtime behaviour of the offline mobile pipeline."""

from __future__ import annotations

import asyncio
from pathlib import Path
import tempfile

import numpy as np

from kronos_analyzer.evidence_checkpoint import CheckpointIdentity, MobileEvidenceCheckpoint
from kronos_analyzer.ocr_engine import OCRRecognitionCrop, OCRRecognitionResult, OCRRun
from kronos_analyzer.offline_analyzer import (
    _CostFrameWork,
    _ModelResult,
    _run_cost_node,
    _run_or_restore_mobile_pass,
)
from kronos_analyzer.offline_runtime import BoundedCloseableQueue, MessageKey
from kronos_analyzer.raid_tracker import RaidTracker
from kronos_analyzer.schemas import OCRDump
from kronos_analyzer.timer_crop_arena import TimerCropArena


class _SourceFrame:
    def __init__(self, index: int):
        self.frame_index = index
        self.video_time_ms = index * 50
        self.image_name = f"video.frame_{index:06d}.png"
        self.luma = 80.0

    def materialize_image(self):
        return np.zeros((2, 2, 3), dtype=np.uint8)


class _Source:
    def __init__(self, count: int):
        self.count = count

    def iter_frames(self, _path):
        yield from (_SourceFrame(index) for index in range(self.count))


class _SchedulerEngine:
    """Cross-batch recognition scheduler; crops wait for the age flush."""

    recognition_batch_size = 64

    def __init__(self):
        self.ocr_frames: list[str] = []

    def prepare_detection_batch(self, _images, names, *, model_preset):
        self.ocr_frames.extend(names)
        return tuple(names)

    def infer_detection_batch(self, names, *, model_preset):
        return names

    def postprocess_detection_batch(self, names, *, model_preset):
        return names

    def classify_crop_batch(self, names, *, model_preset):
        return names

    def split_recognition_batch(self, names, *, model_preset):
        return tuple(
            OCRRecognitionCrop(crop=name, source=None, box=None, width=320, aspect_ratio=1.0)
            for name in names
        )

    def recognize_scheduled_crops(self, crops, *, bucket_width, model_preset):
        return tuple(OCRRecognitionResult(str(crop.crop), 1.0, None) for crop in crops)

    def recognize_crop_batch(self, _classified, *, model_preset):
        raise AssertionError("the cross-batch scheduler must be used")

    def merge_recognition_batch(self, names, results, *, rec_seconds, model_preset):
        return tuple(result.text for result in results)

    def assemble_ocr_batch(self, names, *, model_preset):
        return tuple(
            OCRRun(dump=OCRDump(name, 0, "", []), _write_visualization=lambda _path: None)
            for name in names
        )


def _record(index: int) -> dict:
    name = f"video.frame_{index:06d}.png"
    return {
        "frame_index": index,
        "video_time_ms": index * 50,
        "image_name": name,
        "dump": {"image": name, "line_count": 0, "combined_text": "", "lines": []},
        "scene_detection": {
            "scene": None,
            "matched_keywords": {},
            "matched_scenes": [],
            "failure_reason": "no_match",
        },
        "ocr_provenance": {"preset": "mobile"},
    }


def test_selected_pass_mixes_restored_and_new_frames_in_order() -> None:
    # Base frames were analyzed by the first pass and are in the checkpoint;
    # burst frames between them need OCR. With batches of two, a fresh batch
    # (8, 9) is followed by fully restored ones (10, 11), which must not
    # overtake it while its crops are still queued for recognition.
    base = [index for index in range(40) if index % 10 < 8]
    burst = [index for index in range(40) if index % 10 >= 8 and index < 38]
    selection = {index: "base" for index in base} | {index: "burst" for index in burst}
    with tempfile.TemporaryDirectory() as directory:
        checkpoint = MobileEvidenceCheckpoint(
            directory, CheckpointIdentity("video", "source.mp4", "policy")
        )
        checkpoint.commit([_record(index) for index in base])
        engine = _SchedulerEngine()
        frames, decoded, _, _, _ = _run_or_restore_mobile_pass(
            Path("source.mp4"),
            _Source(40),
            stream_id="video",
            interval_ms=200,
            engine=engine,
            checkpoint=checkpoint,
            raid_tracker=RaidTracker(),
            timer_arena=TimerCropArena(directory),
            mobile_ocr_batch_size=2,
            frame_selection=selection,
        )
    assert [frame.frame_index for frame in frames] == sorted(selection)
    assert {frame.frame_index: frame.sampling_reason for frame in frames} == selection
    assert engine.ocr_frames == [f"video.frame_{index:06d}.png" for index in burst]
    # Frames past the last selected one are not consumed.
    assert decoded == max(selection) + 2


def test_long_restored_run_after_fresh_batch_does_not_deadlock() -> None:
    # Pass 2 shape: a burst window (fresh OCR) followed by a long run of
    # restored base frames. The restored batches wait behind the fresh
    # batch's queued crops while holding frame residency; once residency is
    # full no fresh batch can arrive to trigger the age flush, so waiting
    # must flush by itself.
    import shutil
    import threading

    from kronos_analyzer.offline_analyzer import MAX_RESIDENT_FRAMES

    period = MAX_RESIDENT_FRAMES + 8
    count = period * 3
    burst = [index for index in range(count) if index % period < 2]
    base = [index for index in range(count) if index % period >= 2]
    selection = {index: "base" for index in base} | {index: "burst" for index in burst}
    directory = tempfile.mkdtemp()
    outcome: dict = {}

    def run_pass() -> None:
        try:
            checkpoint = MobileEvidenceCheckpoint(
                directory, CheckpointIdentity("video", "source.mp4", "policy")
            )
            checkpoint.commit([_record(index) for index in base])
            outcome["frames"] = _run_or_restore_mobile_pass(
                Path("source.mp4"),
                _Source(count),
                stream_id="video",
                interval_ms=200,
                engine=_SchedulerEngine(),
                checkpoint=checkpoint,
                raid_tracker=RaidTracker(),
                timer_arena=TimerCropArena(directory),
                mobile_ocr_batch_size=2,
                frame_selection=selection,
            )[0]
        except BaseException as exc:  # surfaced below
            outcome["error"] = exc

    # Daemon thread: a deadlock fails the test instead of hanging pytest.
    worker = threading.Thread(target=run_pass, daemon=True)
    worker.start()
    worker.join(timeout=30)
    try:
        assert not worker.is_alive(), "post-pass pipeline deadlocked"
        if "error" in outcome:
            raise outcome["error"]
        assert [frame.frame_index for frame in outcome["frames"]] == sorted(selection)
    finally:
        if not worker.is_alive():
            shutil.rmtree(directory, ignore_errors=True)


def test_base_pass_samples_fixed_interval_and_records_every_luma() -> None:
    lumas: list[int] = []
    with tempfile.TemporaryDirectory() as directory:
        frames, decoded, _, _, _ = _run_or_restore_mobile_pass(
            Path("source.mp4"),
            _Source(20),
            stream_id="video",
            interval_ms=200,
            engine=_SchedulerEngine(),
            checkpoint=MobileEvidenceCheckpoint(
                directory, CheckpointIdentity("video", "source.mp4", "policy")
            ),
            raid_tracker=RaidTracker(),
            timer_arena=TimerCropArena(directory),
            mobile_ocr_batch_size=2,
            luma_sink=lambda index, _time, _luma, auto_goldness=None, hud_luma=None: lumas.append(index),
        )
    assert decoded == 20
    assert lumas == list(range(20))
    assert [frame.frame_index for frame in frames] == [0, 4, 8, 12, 16]
    assert {frame.sampling_reason for frame in frames} == {"base"}


def test_cached_cost_result_skips_inference() -> None:
    class Layer:
        calls = 0

        def predict_batch(self, images, colors):
            Layer.calls += 1
            return ["fresh"] * len(images)

    async def scenario() -> list[_ModelResult]:
        input_queue = BoundedCloseableQueue[_CostFrameWork](4, name="in")
        output_queue = BoundedCloseableQueue[_ModelResult](4, name="out")
        cached = _ModelResult(MessageKey("video", 0), "cached", True)
        node = asyncio.create_task(_run_cost_node(input_queue, output_queue, Layer()))
        await input_queue.put(_CostFrameWork(MessageKey("video", 0), None, cached=cached))
        await input_queue.put(_CostFrameWork(MessageKey("video", 1), ("crop", "color")))
        await input_queue.close()
        results = []
        while (item := await output_queue.get()) is not None:
            results.append(item)
        await node
        return results

    results = asyncio.run(scenario())
    assert [(result.key.frame_index, result.value) for result in results] == [
        (0, "cached"),
        (1, "fresh"),
    ]
    assert Layer.calls == 1


def test_reduce_reuses_non_raid_results_without_rerunning_them() -> None:
    from types import SimpleNamespace

    from kronos_analyzer.offline_analyzer import _Frame, _ordered_reduce, _ReducedEvidence

    class Tracker:
        resets = 0

        def reset_scene_epoch(self) -> None:
            Tracker.resets += 1

    key = MessageKey("video", 3)
    frame = _Frame(
        key=key,
        frame_index=3,
        video_time_ms=150,
        image_name="video.frame_000003.png",
        dump=OCRDump("video.frame_000003.png", 0, "", []),
        detection=SimpleNamespace(scene="character_select"),
    )
    earlier = SimpleNamespace(frame_index=3, scene="character_select")
    reusable = {
        key: _ReducedEvidence(
            observation=earlier,
            dump=frame.dump,
            diagnostics={"from": "pass1"},
            detections=(),
        )
    }
    capture: dict = {}
    # No pixels: rebuilding the observation (and its crop OCR) would raise.
    observations, count = _ordered_reduce(
        [frame],
        video_path=None,
        video_source=None,
        engine=None,
        tracker=Tracker(),
        cost_by_key={},
        skills_by_key={},
        persist=None,
        materialized_images={},
        capture=capture,
        reusable=reusable,
    )
    assert observations == [earlier]
    assert count == 0
    assert Tracker.resets == 1
    assert capture[key].diagnostics == {"from": "pass1"}


def test_burst_ocr_stream_then_ordered_pass_runs_no_further_ocr() -> None:
    base = list(range(0, 40, 4))
    burst = [index for index in range(40) if index % 4 in (1, 2)]
    with tempfile.TemporaryDirectory() as directory:
        checkpoint = MobileEvidenceCheckpoint(
            directory, CheckpointIdentity("video", "source.mp4", "policy")
        )
        checkpoint.commit([_record(index) for index in base])
        options = dict(
            stream_id="video",
            interval_ms=200,
            checkpoint=checkpoint,
            raid_tracker=RaidTracker(),
            timer_arena=TimerCropArena(directory),
            mobile_ocr_batch_size=8,
        )
        ocr_engine = _SchedulerEngine()
        frames, _, observations, reduced, _ = _run_or_restore_mobile_pass(
            Path("source.mp4"),
            _Source(40),
            engine=ocr_engine,
            frame_selection={index: "burst" for index in burst},
            allow_unsampled_checkpoint=True,
            ocr_only=True,
            **options,
        )
        assert [frame.frame_index for frame in frames] == burst
        assert observations == [] and reduced == {}
        assert ocr_engine.ocr_frames == [f"video.frame_{index:06d}.png" for index in burst]
        assert checkpoint.count == len(base) + len(burst)

        ordered_engine = _SchedulerEngine()
        selection = {index: "base" for index in base} | {index: "burst" for index in burst}
        frames, *_ = _run_or_restore_mobile_pass(
            Path("source.mp4"),
            _Source(40),
            engine=ordered_engine,
            frame_selection=selection,
            **options,
        )
    assert [frame.frame_index for frame in frames] == sorted(selection)
    assert ordered_engine.ocr_frames == []


def _run_with_timeout(target, timeout: float = 30.0):
    import threading

    outcome: dict = {}

    def run() -> None:
        try:
            outcome["result"] = target()
        except BaseException as exc:  # surfaced to the test
            outcome["error"] = exc

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    worker.join(timeout)
    assert not worker.is_alive(), "burst post pass hung"
    return outcome


class _SlowEngine(_SchedulerEngine):
    def __init__(self, *, delay: float = 0.0, fail_on: str | None = None):
        super().__init__()
        self.delay = delay
        self.fail_on = fail_on

    def prepare_detection_batch(self, images, names, *, model_preset):
        import time

        time.sleep(self.delay)
        if self.fail_on is not None and self.fail_on in names:
            raise ValueError("ocr boom")
        return super().prepare_detection_batch(images, names, model_preset=model_preset)


def _post_pass(directory: str, engine, *, base, burst, count: int, checkpoint_base=None):
    from kronos_analyzer.offline_analyzer import _run_burst_post_pass

    checkpoint = MobileEvidenceCheckpoint(
        directory, CheckpointIdentity("video", "source.mp4", "policy")
    )
    checkpoint.commit([_record(index) for index in (checkpoint_base or base)])
    options = dict(
        video_path=Path("source.mp4"),
        video_source=_Source(count),
        stream_id="video",
        interval_ms=200,
        engine=engine,
        checkpoint=checkpoint,
        raid_tracker=RaidTracker(),
        timer_arena=TimerCropArena(directory),
        mobile_ocr_batch_size=4,
    )
    return lambda: _run_burst_post_pass(
        options,
        base_selection={index: "base" for index in base},
        burst_indices=burst,
        model_results={},
        reusable_reduced=None,
        pipeline_profiler=None,
    )


def test_ordered_pass_waits_for_slow_concurrent_burst_ocr() -> None:
    import shutil

    base = list(range(0, 120, 4))
    burst = [index for index in range(120) if index % 4 in (1, 2)]
    engine = _SlowEngine(delay=0.02)
    directory = tempfile.mkdtemp()
    outcome = _run_with_timeout(_post_pass(directory, engine, base=base, burst=burst, count=120))
    shutil.rmtree(directory, ignore_errors=True)
    assert "error" not in outcome, outcome.get("error")
    frames = outcome["result"][0]
    assert [frame.frame_index for frame in frames] == sorted(base + burst)
    assert {frame.frame_index for frame in frames if frame.sampling_reason == "burst"} == set(burst)
    # Only the burst OCR thread ran OCR.
    assert engine.ocr_frames == [f"video.frame_{index:06d}.png" for index in burst]


def test_burst_ocr_failure_fails_the_ordered_pass() -> None:
    import shutil

    base = list(range(0, 120, 4))
    burst = [index for index in range(120) if index % 4 in (1, 2)]
    engine = _SlowEngine(fail_on="video.frame_000061.png")
    directory = tempfile.mkdtemp()
    outcome = _run_with_timeout(_post_pass(directory, engine, base=base, burst=burst, count=120))
    shutil.rmtree(directory, ignore_errors=True)
    error = outcome.get("error")
    assert error is not None
    assert "ocr boom" in repr(error) + repr(error.__cause__)


def test_ordered_pass_failure_stops_burst_ocr() -> None:
    import shutil

    base = list(range(0, 400, 4))
    burst = [index for index in range(400) if index % 4 in (1, 2)]
    engine = _SlowEngine(delay=0.05)
    directory = tempfile.mkdtemp()
    # Frame 8 is planned as a base frame but missing from the checkpoint, so
    # the ordered pass fails early while burst OCR is still running.
    outcome = _run_with_timeout(
        _post_pass(
            directory,
            engine,
            base=base,
            burst=burst,
            count=400,
            checkpoint_base=[index for index in base if index != 8],
        )
    )
    shutil.rmtree(directory, ignore_errors=True)
    error = outcome.get("error")
    assert error is not None and "no base-pass OCR evidence" in str(error)
    # The OCR thread stopped instead of finishing all 200 burst frames.
    assert len(engine.ocr_frames) < len(burst)


def test_handoff_fails_frames_the_ocr_stream_never_produced() -> None:
    import concurrent.futures

    from kronos_analyzer.offline_analyzer import _BurstOCRHandoff

    handoff = _BurstOCRHandoff([1, 2, 3])
    handoff.publish(1, {"frame_index": 1})
    handoff.finish()
    assert handoff.future(1).result(timeout=1) == {"frame_index": 1}
    for index in (2, 3):
        try:
            handoff.future(index).result(timeout=1)
        except RuntimeError as exc:
            assert f"no result for frame {index}" in str(exc)
        except concurrent.futures.TimeoutError:
            raise AssertionError("missing frame left pending")
        else:
            raise AssertionError("missing frame resolved")

    failing = _BurstOCRHandoff([5])
    failing.fail(ValueError("ocr boom"))
    failing.finish()
    try:
        failing.future(5).result(timeout=1)
    except ValueError as exc:
        assert "ocr boom" in str(exc)
