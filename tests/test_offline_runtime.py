from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import gc
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from kronos_analyzer.evidence_checkpoint import (
    AsyncCheckpointWriter,
    CheckpointIdentity,
    MobileEvidenceCheckpoint,
)
from kronos_analyzer.offline_analyzer import (
    _CostFrameWork,
    _DecodedFrame,
    _Frame,
    _FramePlan,
    _ModelResult,
    _OwnerOCREngineProxy,
    _recognition_bucket_limits,
    _recognition_bucket_width,
    _recognition_crop_is_overwide,
    _release_torch_cuda_cache,
    _SingleOwnerModelExecutor,
    _SkillFrameWork,
    _cost_owner_factory,
    _run_cost_node,
    _run_frame_join_node,
    _run_or_restore_mobile_pass,
    _run_skill_arcface_node,
    _run_skill_yolo_node,
    _skill_arcface_owner_factory,
    _skill_yolo_owner_factory,
    _wait_for_recognition_input_or_decode,
)
from kronos_analyzer.config import RAID_SKILL_CONFIG
from kronos_analyzer.raid_skills import RaidSkillAnalyzer
from kronos_analyzer.offline_runtime import (
    AsyncBatchWorker,
    BoundedCloseableQueue,
    MessageKey,
    QueueClosed,
    WorkItem,
    collect_ordered,
    run_pipeline_tasks,
    shutdown_executor,
)
from kronos_analyzer.offline_stages import MobileOCREvidence, ordered_frame_join
from kronos_analyzer.ocr_engine import OCRRecognitionCrop, OCRRecognitionResult
from kronos_analyzer.raid_tracker import RaidTracker
from kronos_analyzer.schemas import OCRDump, OCRLine
from kronos_analyzer.timer_ctc_policy import select_tier1_timer_records
from kronos_analyzer.timer_crop_arena import (
    AsyncTimerCropWriter,
    TimerCropArena,
    TimerCropWrite,
)


def run(coroutine):
    return asyncio.run(coroutine)


class OfflineRuntimeTests(unittest.TestCase):
 def test_auxiliary_owners_transfer_existing_layers_without_opposite_model_references(self) -> None:
    class Layer:
        constructions = 0

        def __init__(self):
            type(self).constructions += 1
            self._profiler = None
            self.releases = 0

        def release_runtime_session(self):
            self.releases += 1

        def claim_runtime_owner(self):
            self.claimed = True

    class Recognizer:
        def __init__(self, layer):
            self.layer = layer

    detector = Layer()
    skill_layer = Layer()
    recognizer = Recognizer(skill_layer)
    analyzer = RaidSkillAnalyzer(detector, skill_layer, recognizer, RAID_SKILL_CONFIG)

    yolo_owner = _skill_yolo_owner_factory(analyzer)()
    arcface_owner = _skill_arcface_owner_factory(analyzer)()

    self.assertEqual(Layer.constructions, 2)
    self.assertIs(yolo_owner.detector, detector)
    self.assertIs(arcface_owner.skill_layer, skill_layer)
    self.assertIs(arcface_owner.recognizer, recognizer)
    self.assertFalse(hasattr(yolo_owner, "skill_layer"))
    self.assertFalse(hasattr(yolo_owner, "recognizer"))
    self.assertFalse(hasattr(arcface_owner, "detector"))
    yolo_owner.release_runtime_session()
    arcface_owner.release_runtime_session()
    self.assertEqual(detector.releases, 1)
    self.assertEqual(skill_layer.releases, 1)

 def test_cost_owner_factory_transfers_the_original_layer_without_reconstruction(self) -> None:
    from pathlib import Path
    from kronos_analyzer.battle_cost_recognition import (
        BattleCostModelConfig,
        BattleCostModelLayer,
    )
    from kronos_analyzer.ort_runtime import OrtSessionBinding

    class Session:
        def get_inputs(self):
            return [SimpleNamespace(name="images")]
        def get_outputs(self):
            return [SimpleNamespace(name="logits")]
        def get_modelmeta(self):
            return SimpleNamespace(custom_metadata_map={
                "model_kind": "battle_cost_direct",
                "input_layout": "NCHW",
                "input_color": "RGB",
                "input_size": "[192,160]",
                "class_count": "45",
                "temperature": "1.0",
            })

    binding = OrtSessionBinding(
        Session(), Path("cost.onnx"), "test", ("CPUExecutionProvider",), None, None
    )
    layer = BattleCostModelLayer(BattleCostModelConfig(Path("cost.onnx")), binding=binding)
    owner_factory = _cost_owner_factory(layer)
    self.assertIs(owner_factory(), layer)

 def test_owner_release_runs_once_on_the_inference_thread_for_transferred_model(self) -> None:
    async def scenario() -> None:
        calls: list[tuple[str, int]] = []

        class Model:
            def infer(self):
                calls.append(("infer", threading.get_ident()))
            def release_runtime_session(self):
                calls.append(("release", threading.get_ident()))

        model = Model()
        owner = _SingleOwnerModelExecutor(
            name="test-transferred-model",
            factory=lambda: (
                calls.append(("create", threading.get_ident())) or model
            ),
            release_runtime_session=True,
        )
        await owner.call(lambda value: value.infer())
        await owner.close()
        self.assertEqual([name for name, _ in calls], ["create", "infer", "release"])
        self.assertEqual({thread_id for _, thread_id in calls}, {calls[0][1]})

    run(scenario())

 def test_auxiliary_owner_releases_transferred_model_without_candidates(self) -> None:
    async def scenario() -> None:
        released_on: list[int] = []

        class Model:
            def predict_batch(self, images, colors):
                raise AssertionError("empty input must not infer")
            def release_runtime_session(self):
                released_on.append(threading.get_ident())

        input_queue = BoundedCloseableQueue[_CostFrameWork](1)
        output_queue = BoundedCloseableQueue[_ModelResult](1)
        await input_queue.close()
        await _run_cost_node(input_queue, output_queue, Model())
        self.assertEqual(len(released_on), 1)

    run(scenario())

 def test_recognition_bucket_ladder_and_limits_cover_narrow_crops(self) -> None:
    self.assertEqual(
        [_recognition_bucket_width(width) for width in (96, 97, 128, 129, 320, 321)],
        [96, 128, 128, 192, 320, 512],
    )
    self.assertEqual(
        tuple(_recognition_bucket_limits(32).values()),
        (32, 32, 32, 32, 32, 32, 24, 16, 8),
    )
    self.assertEqual(_recognition_bucket_width(1665), 1664)

 def test_recognition_overwide_threshold_is_strict_and_scale_invariant(self) -> None:
    accepted = OCRRecognitionCrop(None, None, None, 128, 1.0, 1920, 1440)
    rejected = OCRRecognitionCrop(None, None, None, 128, 1.0, 1920, 1441)
    scaled = OCRRecognitionCrop(None, None, None, 128, 1.0, 960, 721)
    unknown = OCRRecognitionCrop(None, None, None, 128, 1.0)

    self.assertFalse(_recognition_crop_is_overwide(accepted))
    self.assertTrue(_recognition_crop_is_overwide(rejected))
    self.assertTrue(_recognition_crop_is_overwide(scaled))
    self.assertFalse(_recognition_crop_is_overwide(unknown))

 def test_release_torch_cuda_cache_synchronizes_collects_and_empties(self) -> None:
    calls: list[str] = []
    allocated = iter((64 * 1024 * 1024, 0))
    reserved = iter((128 * 1024 * 1024, 0))
    fake_cuda = SimpleNamespace(
        is_available=lambda: True,
        memory_allocated=lambda: next(allocated),
        memory_reserved=lambda: next(reserved),
        synchronize=lambda: calls.append("synchronize"),
        empty_cache=lambda: calls.append("empty_cache"),
    )
    fake_torch = SimpleNamespace(cuda=fake_cuda)

    with (
        patch.dict(sys.modules, {"torch": fake_torch}),
        patch(
            "kronos_analyzer.offline_analyzer.gc.collect",
            side_effect=lambda: calls.append("gc"),
        ),
    ):
        _release_torch_cuda_cache("test")

    self.assertEqual(calls, ["synchronize", "gc", "empty_cache"])

 def test_queue_close_drains_items_and_rejects_new_puts(self) -> None:
    async def scenario():
        queue = BoundedCloseableQueue[int](1)
        await queue.put(1)
        await queue.close()
        assert await queue.get() == 1
        assert await queue.get() is None
        with self.assertRaises(QueueClosed):
            await queue.put(2)

    run(scenario())


 def test_bounded_queue_applies_backpressure(self) -> None:
    async def scenario():
        queue = BoundedCloseableQueue[int](1)
        await queue.put(1)
        blocked = asyncio.create_task(queue.put(2))
        await asyncio.sleep(0)
        assert not blocked.done()
        assert await queue.get() == 1
        await blocked
        assert await queue.get() == 2
        assert queue.high_water_mark == 1

    run(scenario())


 def test_batch_worker_flushes_full_and_end_of_stream_partial_batches(self) -> None:
    async def scenario():
        incoming = BoundedCloseableQueue[WorkItem[int]](8)
        outgoing = BoundedCloseableQueue[WorkItem[int]](8)
        calls: list[list[int]] = []

        def predict(values: list[int]) -> list[int]:
            calls.append(values)
            return [value * 10 for value in values]

        worker = AsyncBatchWorker(
            input_queue=incoming,
            output_queue=outgoing,
            batch_size=2,
            predict_batch=predict,
            execution_permit=asyncio.Semaphore(1),
        )
        task = asyncio.create_task(worker.run())
        keys = [MessageKey("video", index) for index in range(3)]
        for key, value in zip(keys, range(3), strict=True):
            await incoming.put(WorkItem(key, value))
        await incoming.close()
        joined = await collect_ordered(outgoing, keys)
        await task
        assert calls == [[0, 1], [2]]
        assert [item.payload for item in joined] == [0, 10, 20]

    run(scenario())


 def test_collect_ordered_ignores_completion_order(self) -> None:
    async def scenario():
        queue = BoundedCloseableQueue[WorkItem[str]](4)
        keys = [MessageKey("video", index) for index in range(3)]
        for key in reversed(keys):
            await queue.put(WorkItem(key, str(key.frame_index)))
        await queue.close()
        result = await collect_ordered(queue, keys)
        assert [item.key for item in result] == keys

    run(scenario())


 def test_pipeline_failure_cancels_sibling(self) -> None:
    async def scenario():
        cancelled = asyncio.Event()

        async def hangs():
            try:
                await asyncio.Future()
            finally:
                cancelled.set()

        async def fails():
            await asyncio.sleep(0)
            raise RuntimeError("boom")

        with self.assertRaisesRegex(RuntimeError, "boom"):
            await run_pipeline_tasks(hangs(), fails())
        assert cancelled.is_set()

    run(scenario())


 def test_cost_and_yolo_execute_concurrently_without_global_gpu_lock(self) -> None:
    async def scenario():
        barrier = threading.Barrier(2)

        class CostLayer:
            def predict_batch(self, images, colors):
                barrier.wait(timeout=2)
                return ["cost"] * len(images)

        class SkillAnalyzer:
            def detect_prepared_frames(self, frames):
                barrier.wait(timeout=2)
                return ["detected"] * len(frames)

        cost_input = BoundedCloseableQueue[_CostFrameWork](2)
        cost_output = BoundedCloseableQueue[_ModelResult](2)
        skill_input = BoundedCloseableQueue[_SkillFrameWork](2)
        skill_output = BoundedCloseableQueue(2)
        key = MessageKey("video", 0)
        await cost_input.put(_CostFrameWork(key, (object(), object())))
        await skill_input.put(_SkillFrameWork(key, object()))
        await cost_input.close()
        await skill_input.close()
        await asyncio.wait_for(
            asyncio.gather(
                _run_cost_node(cost_input, cost_output, CostLayer()),
                _run_skill_yolo_node(
                    skill_input,
                    skill_output,
                    SkillAnalyzer(),
                ),
            ),
            timeout=4,
        )
        assert (await cost_output.get()).value == "cost"
        envelope = await skill_output.get()
        assert envelope.items[0][1] == "detected"

    run(scenario())


 def test_auxiliary_ocr_pins_classification_and_recognition_to_own_threads(
     self,
 ) -> None:
    async def scenario():
        classifier_threads = []
        recognizer_threads = []

        class Engine:
            def classify_crops(self, crops, *, model_preset=None):
                classifier_threads.append(threading.get_ident())
                return SimpleNamespace(images=list(crops))

            def recognize_classified_crops(
                self,
                classified,
                *,
                model_preset=None,
            ):
                recognizer_threads.append(threading.get_ident())
                return []

        engine = Engine()
        detector_owner = _SingleOwnerModelExecutor(
            name="test-ocr-det",
            factory=lambda: engine,
        )
        classification_owner = _SingleOwnerModelExecutor(
            name="test-ocr-classification",
            factory=lambda: engine,
        )
        recognition_owner = _SingleOwnerModelExecutor(
            name="test-ocr-recognition",
            factory=lambda: engine,
        )
        proxy = _OwnerOCREngineProxy(
            engine=engine,
            loop=asyncio.get_running_loop(),
            detector_owner=detector_owner,
            classification_owner=classification_owner,
            recognition_owner=recognition_owner,
        )
        try:
            await asyncio.gather(
                asyncio.to_thread(proxy.recognize_crops, [object()]),
                asyncio.to_thread(proxy.recognize_crops, [object()]),
            )
        finally:
            await detector_owner.close()
            await classification_owner.close()
            await recognition_owner.close()

        assert len(classifier_threads) == 2
        assert len(set(classifier_threads)) == 1
        assert len(recognizer_threads) == 2
        assert len(set(recognizer_threads)) == 1
        # Classification must not queue behind recognition on one worker.
        assert classifier_threads[0] != recognizer_threads[0]

    run(scenario())


 def test_sparse_optional_model_work_flushes_without_deadlock(self) -> None:
    async def scenario():
        class CostLayer:
            def __init__(self):
                self.batch_sizes = []

            def predict_batch(self, images, colors):
                self.batch_sizes.append(len(images))
                return list(range(len(images)))

        class SkillAnalyzer:
            def __init__(self):
                self.detect_batch_sizes = []
                self.recognize_batch_sizes = []

            def detect_prepared_frames(self, frames):
                self.detect_batch_sizes.append(len(frames))
                return [f"detected-{index}" for index in range(len(frames))]

            def recognize_detected_frames(self, frames, *, card_batch_size):
                self.recognize_batch_sizes.append((len(frames), card_batch_size))
                return [(frame,) for frame in frames]

        cost_layer = CostLayer()
        skill_analyzer = SkillAnalyzer()
        cost_input = BoundedCloseableQueue[_CostFrameWork](32)
        cost_output = BoundedCloseableQueue[_ModelResult](32)
        skill_input = BoundedCloseableQueue[_SkillFrameWork](16)
        envelopes = BoundedCloseableQueue(4)
        skill_output = BoundedCloseableQueue[_ModelResult](32)
        for index in range(17):
            key = MessageKey("video", index)
            cost_payload = (object(), object()) if index in {0, 16} else None
            await cost_input.put(_CostFrameWork(key, cost_payload))
        for index in range(9):
            key = MessageKey("video", index)
            await skill_input.put(
                _SkillFrameWork(key, object() if index == 8 else None)
            )
        await cost_input.close()
        await skill_input.close()
        await asyncio.wait_for(
            asyncio.gather(
                _run_cost_node(cost_input, cost_output, cost_layer),
                _run_skill_yolo_node(
                    skill_input,
                    envelopes,
                    skill_analyzer,
                ),
                _run_skill_arcface_node(
                    envelopes,
                    skill_output,
                    skill_analyzer,
                ),
            ),
            timeout=4,
        )
        cost_results = [await cost_output.get() for _ in range(17)]
        skill_results = [await skill_output.get() for _ in range(9)]
        assert [result.candidate for result in cost_results].count(True) == 2
        assert [result.candidate for result in skill_results].count(True) == 1
        assert cost_layer.batch_sizes == [1, 1]
        assert skill_analyzer.detect_batch_sizes == [1]
        assert skill_analyzer.recognize_batch_sizes == [(1, 32)]

    run(scenario())


 def test_join_emits_in_plan_order_despite_result_completion_order(self) -> None:
    async def scenario():
        plans = BoundedCloseableQueue[_FramePlan](4)
        costs = BoundedCloseableQueue[_ModelResult](4)
        skills = BoundedCloseableQueue[_ModelResult](4)
        complete = BoundedCloseableQueue(4)
        keys = [MessageKey("video", index) for index in range(3)]
        task = asyncio.create_task(
            _run_frame_join_node(plans, costs, skills, complete)
        )
        for key in keys:
            await plans.put(
                _FramePlan(
                    _Frame(
                        key=key,
                        frame_index=key.frame_index,
                        video_time_ms=key.frame_index * 200,
                        image_name=f"{key.frame_index}.png",
                    ),
                    np.zeros((1, 1, 3), dtype=np.uint8),
                )
            )
        for key in reversed(keys):
            await skills.put(_ModelResult(key, f"skill-{key.frame_index}", True))
            await costs.put(_ModelResult(key, f"cost-{key.frame_index}", True))
        await plans.close()
        await costs.close()
        await skills.close()
        await task
        joined = [await complete.get() for _ in keys]
        assert [item.plan.metadata.key for item in joined] == keys

    run(scenario())


 def test_join_rejects_duplicate_and_missing_results(self) -> None:
    async def duplicate_scenario():
        plans = BoundedCloseableQueue[_FramePlan](2)
        costs = BoundedCloseableQueue[_ModelResult](2)
        skills = BoundedCloseableQueue[_ModelResult](2)
        complete = BoundedCloseableQueue(2)
        key = MessageKey("video", 0)
        await plans.put(
            _FramePlan(_Frame(key, 0, 0, "0.png"), object())
        )
        await costs.put(_ModelResult(key, None, False))
        await costs.put(_ModelResult(key, None, False))
        await skills.put(_ModelResult(key, (), False))
        await plans.close()
        await costs.close()
        await skills.close()
        with self.assertRaisesRegex(ValueError, "duplicate cost"):
            await _run_frame_join_node(plans, costs, skills, complete)

    async def missing_scenario():
        plans = BoundedCloseableQueue[_FramePlan](2)
        costs = BoundedCloseableQueue[_ModelResult](2)
        skills = BoundedCloseableQueue[_ModelResult](2)
        complete = BoundedCloseableQueue(2)
        key = MessageKey("video", 0)
        await plans.put(
            _FramePlan(_Frame(key, 0, 0, "0.png"), object())
        )
        await costs.put(_ModelResult(key, None, False))
        await plans.close()
        await costs.close()
        await skills.close()
        with self.assertRaisesRegex(RuntimeError, "incomplete"):
            await _run_frame_join_node(plans, costs, skills, complete)

    run(duplicate_scenario())
    run(missing_scenario())


 def test_checkpoint_recovers_and_truncates_partial_tail(self) -> None:
    with tempfile.TemporaryDirectory() as directory:
        identity = CheckpointIdentity("video", "source.mp4", "policy")
        checkpoint = MobileEvidenceCheckpoint(directory, identity)
        checkpoint.commit(
            [
                {
                    "frame_index": 1,
                    "video_time_ms": 200,
                    "image_name": "video.frame_000001.png",
                    "dump": {"image": "frame.png", "line_count": 0, "combined_text": "", "lines": []},
                    "scene_detection": {"scene": None},
                    "ocr_provenance": {"preset": "mobile"},
                }
            ]
        )
        recovered = MobileEvidenceCheckpoint(directory, identity)
        assert recovered.count == 1
        assert recovered.last_frame_index == 1
        assert list(recovered.records())[0]["frame_index"] == 1
        assert not recovered.is_mobile_complete()


 def test_async_checkpoint_writer_commits_full_and_partial_groups(self) -> None:
    async def scenario(directory: str):
        identity = CheckpointIdentity("video", "source.mp4", "policy")
        checkpoint = MobileEvidenceCheckpoint(directory, identity)
        writer = AsyncCheckpointWriter(checkpoint, commit_size=2)
        task = asyncio.create_task(writer.run())
        for index in range(3):
            await writer.queue.put(
                {
                    "frame_index": index,
                    "video_time_ms": index * 200,
                    "image_name": f"{index}.png",
                    "dump": {"image": f"{index}.png", "line_count": 0, "combined_text": "", "lines": []},
                    "scene_detection": {"scene": None},
                    "ocr_provenance": {"preset": "mobile"},
                }
            )
        await writer.queue.close()
        await task
        assert checkpoint.count == 3
        assert checkpoint.last_frame_index == 2
        assert checkpoint.is_mobile_complete()

    with tempfile.TemporaryDirectory() as directory:
        run(scenario(directory))


 def test_checkpoint_writer_applies_backpressure_while_commit_runs(self) -> None:
    async def scenario(directory: str):
        identity = CheckpointIdentity("video", "source.mp4", "policy")
        checkpoint = MobileEvidenceCheckpoint(directory, identity)
        original_commit = checkpoint.commit
        commit_started = threading.Event()
        release_commit = threading.Event()
        first = True

        def blocking_commit(records, *, mobile_complete=False):
            nonlocal first
            if first:
                first = False
                commit_started.set()
                release_commit.wait(timeout=5)
            return original_commit(records, mobile_complete=mobile_complete)

        checkpoint.commit = blocking_commit  # type: ignore[method-assign]
        writer = AsyncCheckpointWriter(checkpoint, commit_size=1)
        writer_task = asyncio.create_task(writer.run())

        def record(index: int):
            return {
                "frame_index": index,
                "video_time_ms": index * 200,
                "image_name": f"{index}.png",
                "dump": {"image": f"{index}.png", "line_count": 0, "combined_text": "", "lines": []},
                "scene_detection": {"scene": None},
                "ocr_provenance": {"preset": "mobile"},
            }

        await writer.queue.put(record(0))
        assert await asyncio.to_thread(commit_started.wait, 2)
        for index in range(1, 129):
            await writer.queue.put(record(index))
        blocked = asyncio.create_task(writer.queue.put(record(129)))
        await asyncio.sleep(0)
        assert not blocked.done()
        release_commit.set()
        await blocked
        await writer.queue.close()
        await writer_task
        assert checkpoint.count == 130

    with tempfile.TemporaryDirectory() as directory:
        run(scenario(directory))


 def test_checkpoint_transaction_rolls_back_whole_invalid_group(self) -> None:
    with tempfile.TemporaryDirectory() as directory:
        checkpoint = MobileEvidenceCheckpoint(
            directory,
            CheckpointIdentity("video", "source.mp4", "policy"),
        )

        def record(index: int):
            return {
                "frame_index": index,
                "video_time_ms": index * 200,
                "image_name": f"{index}.png",
                "dump": {"image": f"{index}.png", "line_count": 0, "combined_text": "", "lines": []},
                "scene_detection": {"scene": None},
                "ocr_provenance": {"preset": "mobile"},
            }

        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            checkpoint.commit([record(1), record(1)])
        assert checkpoint.count == 0
        assert list(checkpoint.records()) == []


 def test_timer_arena_recovers_index_and_reads_via_mmap(self) -> None:
    with tempfile.TemporaryDirectory() as directory:
        crop = np.arange(36, dtype=np.uint8).reshape(3, 4, 3)
        arena = TimerCropArena(directory)
        record = arena.append(
            stream_id="video",
            frame_index=8,
            crop=crop,
            candidate_reason="local_timer_anomaly",
        )
        with arena.data_path.open("ab") as handle:
            handle.write(b"orphaned-uncommitted-tail")
        recovered = TimerCropArena(directory)
        assert recovered.records == (record,)
        np.testing.assert_array_equal(recovered.read(record.record_id), crop)
        assert recovered.data_path.stat().st_size == record.offset + record.length


 def test_timer_arena_writer_runs_off_loop_and_flushes_at_eos(self) -> None:
    async def scenario(directory: str):
        arena = TimerCropArena(directory)
        writer = AsyncTimerCropWriter(arena)
        task = asyncio.create_task(writer.run())
        for index in range(3):
            await writer.queue.put(
                TimerCropWrite(
                    stream_id="video",
                    frame_index=index,
                    crop=np.full((2, 3, 3), index, dtype=np.uint8),
                    candidate_reason="local_timer_anomaly",
                )
            )
        await writer.queue.close()
        await task
        assert [record.frame_index for record in arena.records] == [0, 1, 2]

    with tempfile.TemporaryDirectory() as directory:
        run(scenario(directory))


 def test_timer_writer_cancellation_does_not_join_worker_on_event_loop(self) -> None:
    async def scenario() -> None:
        append_started = threading.Event()
        release_append = threading.Event()

        class BlockingArena:
            def append(self, **_kwargs):
                append_started.set()
                release_append.wait()

        writer = AsyncTimerCropWriter(BlockingArena())
        task = asyncio.create_task(writer.run())
        await writer.queue.put(
            TimerCropWrite("video", 1, np.zeros((1, 1, 3), dtype=np.uint8), "test")
        )
        await asyncio.to_thread(append_started.wait)
        task.cancel()
        # Cleanup is waiting for the private worker, but the event loop must
        # remain available for cancellation propagation and sibling cleanup.
        await asyncio.sleep(0.01)
        self.assertFalse(task.done())
        release_append.set()
        with self.assertRaises(asyncio.CancelledError):
            await task

    run(scenario())


 def test_split_decode_cancellation_drains_worker_off_event_loop(self) -> None:
    async def scenario() -> None:
        decode_started = threading.Event()
        release_decode = threading.Event()
        loop_remained_live = False

        def blocked_decode() -> None:
            decode_started.set()
            release_decode.wait()

        async def recognition_stage() -> None:
            executor = ThreadPoolExecutor(max_workers=1)
            decode = asyncio.ensure_future(
                asyncio.get_running_loop().run_in_executor(executor, blocked_decode)
            )
            try:
                await asyncio.to_thread(decode_started.wait)
                await decode
            finally:
                decode.cancel()
                await asyncio.gather(decode, return_exceptions=True)
                await shutdown_executor(executor)

        async def fail_pipeline() -> None:
            await asyncio.to_thread(decode_started.wait)
            raise RuntimeError("cancel split decode")

        pipeline = asyncio.create_task(
            run_pipeline_tasks(recognition_stage(), fail_pipeline())
        )
        await asyncio.to_thread(decode_started.wait)
        await asyncio.sleep(0.01)
        loop_remained_live = True
        self.assertFalse(pipeline.done())
        release_decode.set()
        with self.assertRaisesRegex(RuntimeError, "cancel split decode"):
            await pipeline
        self.assertTrue(loop_remained_live)

    run(scenario())


 def _legacy_replay_materializes_only_selected_sampled_frames(self) -> None:
    calls: list[int] = []

    class SourceFrame:
        def __init__(self, index: int):
            self.frame_index = index
            self.video_time_ms = index * 200
            self.image_name = f"video.frame_{index:06d}.png"

        def materialize_image(self):
            calls.append(self.frame_index)
            return np.full((2, 2, 3), self.frame_index, dtype=np.uint8)

    class Source:
        def iter_frames(self, _path):
            yield from (SourceFrame(index) for index in range(4))

    frames = [
        _Frame(
            key=MessageKey("video", index),
            frame_index=index,
            video_time_ms=index * 200,
            image_name=f"video.frame_{index:06d}.png",
        )
        for index in range(4)
    ]
    replayed = list(
        _iter_replayed_frames(
            frames,
            video_path=__import__("pathlib").Path("source.mp4"),
            video_source=Source(),
            materialize_indices={1, 3},
        )
    )
    assert [frame.frame_index for frame, _ in replayed] == [0, 1, 2, 3]
    assert calls == [1, 3]
    assert replayed[0][1] is None
    assert replayed[1][1] is not None


 def test_mobile_restart_does_not_materialize_committed_frames(self) -> None:
    materialized: list[int] = []

    class SourceFrame:
        def __init__(self, index: int, time_ms: int):
            self.frame_index = index
            self.video_time_ms = time_ms
            self.image_name = f"video.frame_{index:06d}.png"

        def materialize_image(self):
            materialized.append(self.frame_index)
            return np.zeros((2, 2, 3), dtype=np.uint8)

    class Source:
        def iter_frames(self, _path):
            yield SourceFrame(0, 0)
            yield SourceFrame(1, 100)
            yield SourceFrame(2, 200)

    class Engine:
        def run(self, *_args, **_kwargs):
            raise AssertionError("committed OCR evidence must not be rerun")

    def record(index: int):
        return {
            "frame_index": index,
            "video_time_ms": index * 100,
            "image_name": f"video.frame_{index:06d}.png",
            "dump": {
                "image": f"video.frame_{index:06d}.png",
                "line_count": 0,
                "combined_text": "",
                "lines": [],
            },
            "scene_detection": {
                "scene": None,
                "matched_keywords": {},
                "matched_scenes": [],
                "failure_reason": "no_match",
            },
            "ocr_provenance": {"preset": "mobile"},
        }

    with tempfile.TemporaryDirectory() as directory:
        checkpoint = MobileEvidenceCheckpoint(
            directory,
            CheckpointIdentity("video", "source.mp4", "policy"),
        )
        checkpoint.commit([record(0), record(2)], mobile_complete=True)
        frames, decoded, observations, reduced, skill_count = _run_or_restore_mobile_pass(
            __import__("pathlib").Path("source.mp4"),
            Source(),
            stream_id="video",
            interval_ms=200,
            engine=Engine(),
            checkpoint=checkpoint,
            raid_tracker=RaidTracker(),
            timer_arena=TimerCropArena(directory),
        )
        assert decoded == 3
        assert [frame.frame_index for frame in frames] == [0, 2]
        assert observations == []
        assert len(reduced) == 2
        assert skill_count == 0
        assert materialized == [0, 2]


 def test_mobile_raid_brightness_is_scanned_once_and_reused_by_reduce(self) -> None:
    class SourceFrame:
        frame_index = 0
        video_time_ms = 0
        image_name = "video.frame_000000.png"

        @staticmethod
        def materialize_image():
            return np.full((32, 32, 3), 100, dtype=np.uint8)

    class Source:
        @staticmethod
        def iter_frames(_path):
            yield SourceFrame()

    class Engine:
        @staticmethod
        def run(*_args, **_kwargs):
            raise AssertionError("committed OCR evidence must not be rerun")

    box = [[2, 2], [24, 2], [24, 6], [2, 6]]
    record = {
        "frame_index": 0,
        "video_time_ms": 0,
        "image_name": SourceFrame.image_name,
        "dump": {
            "image": SourceFrame.image_name,
            "line_count": 2,
            "combined_text": "50000/100000 03:00.000",
            "lines": [
                {"text": "50000/100000", "score": 0.99, "box": box},
                {"text": "03:00.000", "score": 0.99, "box": box},
            ],
        },
        "scene_detection": {
            "scene": "raid",
            "matched_keywords": {},
            "matched_scenes": ["raid"],
            "failure_reason": None,
        },
        "ocr_provenance": {"preset": "mobile"},
    }

    with tempfile.TemporaryDirectory() as directory:
        checkpoint = MobileEvidenceCheckpoint(
            directory,
            CheckpointIdentity("video", "source.mp4", "policy"),
        )
        checkpoint.commit([record], mobile_complete=True)
        from kronos_analyzer import raid_tracker as raid_tracker_module

        with patch(
            "kronos_analyzer.raid_tracker._mean_frame_brightness",
            wraps=raid_tracker_module._mean_frame_brightness,
        ) as brightness:
            _, _, observations, _, _ = _run_or_restore_mobile_pass(
                __import__("pathlib").Path("source.mp4"),
                Source(),
                stream_id="video",
                interval_ms=200,
                engine=Engine(),
                checkpoint=checkpoint,
                raid_tracker=RaidTracker(),
                timer_arena=TimerCropArena(directory),
            )

    assert brightness.call_count == 1
    assert len(observations) == 1
    assert observations[0].raid is not None
    assert observations[0].raid.frame_brightness == 100.0


 def test_mobile_restart_batches_only_missing_ocr_after_restored_prefix(self) -> None:
    materialized: list[int] = []

    class SourceFrame:
        def __init__(self, index: int):
            self.frame_index = index
            self.video_time_ms = index * 100
            self.image_name = f"video.frame_{index:06d}.png"

        def materialize_image(self):
            materialized.append(self.frame_index)
            return np.zeros((2, 2, 3), dtype=np.uint8)

    class Source:
        def iter_frames(self, _path):
            yield from (SourceFrame(index) for index in range(4))

    class Engine:
        def __init__(self):
            self.batches = []

        def prepare_detection_batch(self, images, names, *, model_preset):
            self.batches.append((len(images), list(names), model_preset))
            return tuple(names)

        def infer_detection_batch(self, prepared, *, model_preset):
            return prepared

        def postprocess_detection_batch(self, detected, *, model_preset):
            return detected

        def classify_crop_batch(self, crops, *, model_preset):
            return crops

        def recognize_crop_batch(self, classified, *, model_preset):
            return classified

        def assemble_ocr_batch(self, names, *, model_preset):
            from kronos_analyzer.ocr_engine import OCRRun

            return tuple(
                OCRRun(
                    dump=OCRDump(name, 0, "", []),
                    _write_visualization=lambda _path: None,
                )
                for name in names
            )

    def record(index: int):
        return {
            "frame_index": index,
            "video_time_ms": index * 100,
            "image_name": f"video.frame_{index:06d}.png",
            "dump": {
                "image": f"video.frame_{index:06d}.png",
                "line_count": 0,
                "combined_text": "",
                "lines": [],
            },
            "scene_detection": {
                "scene": None,
                "matched_keywords": {},
                "matched_scenes": [],
                "failure_reason": "no_match",
            },
            "ocr_provenance": {"preset": "mobile"},
        }

    with tempfile.TemporaryDirectory() as directory:
        checkpoint = MobileEvidenceCheckpoint(
            directory,
            CheckpointIdentity("video", "source.mp4", "policy"),
        )
        checkpoint.commit([record(0), record(1)])
        engine = Engine()
        frames, decoded, _, _, _ = _run_or_restore_mobile_pass(
            __import__("pathlib").Path("source.mp4"),
            Source(),
            stream_id="video",
            interval_ms=100,
            engine=engine,
            checkpoint=checkpoint,
            raid_tracker=RaidTracker(),
            timer_arena=TimerCropArena(directory),
            mobile_ocr_batch_size=4,
        )
        assert decoded == 4
        assert [frame.frame_index for frame in frames] == [0, 1, 2, 3]
        assert engine.batches == [
            (
                2,
                [
                    "video.frame_000002.png",
                    "video.frame_000003.png",
                ],
                "mobile",
            )
        ]
        assert materialized == [0, 1, 2, 3]
        assert checkpoint.count == 4
        assert checkpoint.is_mobile_complete()


 def test_primary_pipeline_keeps_live_frames_bounded(self) -> None:
    live = 0
    peak = 0

    class TrackedImage:
        def __init__(self):
            nonlocal live, peak
            live += 1
            peak = max(peak, live)

        def __del__(self):
            nonlocal live
            live -= 1

    class SourceFrame:
        def __init__(self, index: int):
            self.frame_index = index
            self.video_time_ms = index * 200
            self.image_name = f"video.frame_{index:06d}.png"

        def materialize_image(self):
            return TrackedImage()

    class Source:
        def iter_frames(self, _path):
            for index in range(200):
                yield SourceFrame(index)

    class Engine:
        def prepare_detection_batch(self, _images, names, *, model_preset):
            return tuple(names)

        def infer_detection_batch(self, prepared, *, model_preset):
            return prepared

        def postprocess_detection_batch(self, detected, *, model_preset):
            return detected

        def classify_crop_batch(self, crops, *, model_preset):
            return crops

        def recognize_crop_batch(self, classified, *, model_preset):
            return classified

        def assemble_ocr_batch(self, names, *, model_preset):
            from kronos_analyzer.ocr_engine import OCRRun

            return tuple(
                OCRRun(
                    dump=OCRDump(image_name, 0, "", []),
                    _write_visualization=lambda _path: None,
                )
                for image_name in names
            )

    with tempfile.TemporaryDirectory() as directory:
        checkpoint = MobileEvidenceCheckpoint(
            directory,
            CheckpointIdentity("video", "source.mp4", "policy"),
        )
        frames, decoded, _, _, _ = _run_or_restore_mobile_pass(
            __import__("pathlib").Path("source.mp4"),
            Source(),
            stream_id="video",
            interval_ms=200,
            engine=Engine(),
            checkpoint=checkpoint,
            raid_tracker=RaidTracker(),
            timer_arena=TimerCropArena(directory),
        )
        assert decoded == 200
        assert len(frames) == 200
    gc.collect()
    assert live == 0
    assert peak <= 2 * 16 + 16 + 2


 def test_recognition_scheduler_flushes_by_age_then_end_of_stream(self) -> None:
    calls: list[tuple[int, int]] = []
    first_decode_started = threading.Event()
    second_inference_started = threading.Event()
    second_decode_finished = threading.Event()

    class SourceFrame:
        def __init__(self, index: int):
            self.frame_index = index
            self.video_time_ms = index * 100
            self.image_name = f"video.frame_{index:06d}.png"

        def materialize_image(self):
            return np.zeros((2, 2, 3), dtype=np.uint8)

    class Source:
        def iter_frames(self, _path):
            yield from (SourceFrame(index) for index in range(20))

    class Engine:
        recognition_batch_size = 32

        def prepare_detection_batch(self, _images, names, *, model_preset):
            return tuple(names)

        def infer_detection_batch(self, names, *, model_preset):
            return names

        def postprocess_detection_batch(self, names, *, model_preset):
            return names

        def classify_crop_batch(self, names, *, model_preset):
            return names

        def split_recognition_batch(self, names, *, model_preset):
            return tuple(
                OCRRecognitionCrop(
                    crop=name,
                    source=None,
                    box=None,
                    width=320,
                    aspect_ratio=1.0,
                )
                for name in names
            )

        def infer_scheduled_crops(self, crops, *, bucket_width, model_preset):
            calls.append((bucket_width, len(crops)))
            if len(calls) == 2:
                second_inference_started.set()
            return tuple(crops)

        def decode_scheduled_recognition(self, crops, *, model_preset):
            if len(crops) == 16:
                first_decode_started.set()
                assert second_inference_started.wait(timeout=5)
                assert second_decode_finished.wait(timeout=5)
            results = tuple(
                OCRRecognitionResult(str(crop.crop), 1.0, None)
                for crop in crops
            )
            if len(crops) == 4:
                second_decode_finished.set()
            return results

        def recognize_scheduled_crops(self, _crops, *, bucket_width, model_preset):
            raise AssertionError("split inference/decode path must be used")

        def recognize_crop_batch(self, _classified, *, model_preset):
            raise AssertionError("envelope-local recognition must be bypassed")

        def merge_recognition_batch(self, names, results, *, rec_seconds, model_preset):
            assert len(names) == len(results)
            return tuple(result.text for result in results)

        def assemble_ocr_batch(self, names, *, model_preset):
            from kronos_analyzer.ocr_engine import OCRRun

            return tuple(
                OCRRun(
                    dump=OCRDump(name, 0, "", []),
                    _write_visualization=lambda _path: None,
                )
                for name in names
            )

    with tempfile.TemporaryDirectory() as directory:
        frames, decoded, _, _, _ = _run_or_restore_mobile_pass(
            __import__("pathlib").Path("source.mp4"),
            Source(),
            stream_id="video",
            interval_ms=100,
            engine=Engine(),
            checkpoint=MobileEvidenceCheckpoint(
                directory,
                CheckpointIdentity("video", "source.mp4", "policy"),
            ),
            raid_tracker=RaidTracker(),
            timer_arena=TimerCropArena(directory),
            mobile_ocr_batch_size=8,
        )

    assert decoded == 20
    assert [frame.frame_index for frame in frames] == list(range(20))
    assert calls == [(320, 16), (320, 4)]
    assert first_decode_started.is_set()
    assert second_inference_started.is_set()
    assert second_decode_finished.is_set()


 def test_completed_split_decode_wakes_scheduler_when_residency_is_full(self) -> None:
    async def scenario() -> None:
        input_never_arrives = asyncio.create_task(asyncio.Event().wait())

        async def finish_decode() -> str:
            await asyncio.sleep(0.01)
            return "decoded"

        decode = asyncio.create_task(finish_decode())
        await asyncio.wait_for(
            _wait_for_recognition_input_or_decode(input_never_arrives, decode),
            timeout=0.2,
        )
        assert decode.result() == "decoded"
        input_never_arrives.cancel()
        await asyncio.gather(input_never_arrives, return_exceptions=True)

    run(scenario())


 def test_recognition_scheduler_skips_overwide_crop_without_reordering(self) -> None:
    calls: list[tuple[int, int]] = []
    merged_texts: list[str] = []

    class SourceFrame:
        frame_index = 0
        video_time_ms = 0
        image_name = "video.frame_000000.png"

        def materialize_image(self):
            return np.zeros((2, 2, 3), dtype=np.uint8)

    class Source:
        def iter_frames(self, _path):
            yield SourceFrame()

    class Engine:
        recognition_batch_size = 32

        def prepare_detection_batch(self, _images, names, *, model_preset):
            return tuple(names)

        def infer_detection_batch(self, names, *, model_preset):
            return names

        def postprocess_detection_batch(self, names, *, model_preset):
            return names

        def classify_crop_batch(self, names, *, model_preset):
            return names

        def split_recognition_batch(self, _names, *, model_preset):
            return tuple(
                OCRRecognitionCrop(
                    crop=f"crop-{index}",
                    source=None,
                    box=None,
                    width=128,
                    aspect_ratio=1.0,
                    source_width=1920,
                    pixel_width=pixel_width,
                )
                for index, pixel_width in enumerate((1440, 1441, 100))
            )

        def recognize_scheduled_crops(self, crops, *, bucket_width, model_preset):
            calls.append((bucket_width, len(crops)))
            return tuple(OCRRecognitionResult(crop.crop, 1.0, None) for crop in crops)

        def recognize_crop_batch(self, _classified, *, model_preset):
            raise AssertionError("envelope-local recognition must be bypassed")

        def merge_recognition_batch(self, _names, results, *, rec_seconds, model_preset):
            merged_texts.extend(result.text for result in results)
            return results

        def assemble_ocr_batch(self, _recognized, *, model_preset):
            from kronos_analyzer.ocr_engine import OCRRun

            return (
                OCRRun(
                    dump=OCRDump("video.frame_000000.png", 0, "", []),
                    _write_visualization=lambda _path: None,
                ),
            )

    with tempfile.TemporaryDirectory() as directory:
        _run_or_restore_mobile_pass(
            __import__("pathlib").Path("source.mp4"),
            Source(),
            stream_id="video",
            interval_ms=100,
            engine=Engine(),
            checkpoint=MobileEvidenceCheckpoint(
                directory,
                CheckpointIdentity("video", "source.mp4", "policy"),
            ),
            raid_tracker=RaidTracker(),
            timer_arena=TimerCropArena(directory),
            mobile_ocr_batch_size=1,
        )

    self.assertEqual(calls, [(128, 2)])
    self.assertEqual(merged_texts, ["crop-0", "", "crop-2"])


 def test_mobile_detector_next_batch_overlaps_previous_recognition(self) -> None:
    first_detection_waited = threading.Event()
    second_detection_started = threading.Event()
    first_recognition_waited = threading.Event()

    class SourceFrame:
        def __init__(self, index: int):
            self.frame_index = index
            self.video_time_ms = index * 100
            self.image_name = f"video.frame_{index:06d}.png"

        def materialize_image(self):
            return np.zeros((2, 2, 3), dtype=np.uint8)

    class Source:
        def iter_frames(self, _path):
            yield from (SourceFrame(index) for index in range(16))

    class Engine:
        def prepare_detection_batch(self, _images, names, *, model_preset):
            return tuple(names)

        def infer_detection_batch(self, names, *, model_preset):
            if names[0].endswith("000000.png"):
                assert second_detection_started.wait(timeout=2)
                first_detection_waited.set()
            elif names[0].endswith("000008.png"):
                second_detection_started.set()
            return names

        def postprocess_detection_batch(self, names, *, model_preset):
            return names

        def classify_crop_batch(self, names, *, model_preset):
            return names

        def recognize_crop_batch(self, names, *, model_preset):
            if names[0].endswith("000000.png"):
                assert second_detection_started.wait(timeout=2)
                first_recognition_waited.set()
            return names

        def assemble_ocr_batch(self, names, *, model_preset):
            from kronos_analyzer.ocr_engine import OCRRun

            return tuple(
                OCRRun(
                    dump=OCRDump(name, 0, "", []),
                    _write_visualization=lambda _path: None,
                )
                for name in names
            )

    with tempfile.TemporaryDirectory() as directory:
        frames, _, _, _, _ = _run_or_restore_mobile_pass(
            __import__("pathlib").Path("source.mp4"),
            Source(),
            stream_id="video",
            interval_ms=100,
            engine=Engine(),
            checkpoint=MobileEvidenceCheckpoint(
                directory,
                CheckpointIdentity("video", "source.mp4", "policy"),
            ),
            raid_tracker=RaidTracker(),
            timer_arena=TimerCropArena(directory),
            mobile_ocr_batch_size=8,
        )

    assert len(frames) == 16
    assert first_detection_waited.is_set()
    assert second_detection_started.is_set()
    assert first_recognition_waited.is_set()


 def test_final_join_is_ordered_and_independent_of_mapping_order(self) -> None:
    def mobile(index: int) -> MobileOCREvidence:
        return MobileOCREvidence(
            key=MessageKey("video", index),
            video_time_ms=index * 200,
            image_name=f"{index}.png",
            dump=OCRDump(f"{index}.png", 0, "", []),
            scene_detection={"scene": None},
            scene=None,
            ocr_provenance={"preset": "mobile"},
        )

    joined = ordered_frame_join([mobile(2), mobile(0), mobile(1)])
    assert [item.mobile.key.frame_index for item in joined] == [0, 1, 2]


class SkillBatchOverrideTests(unittest.TestCase):
 def test_single_frame_yolo_and_three_portrait_limit(self):
    async def scenario():
        class Analyzer:
            def __init__(self):
                self.detect_sizes = []
                self.card_limits = []

            def detect_prepared_frames(self, frames):
                self.detect_sizes.append(len(frames))
                return frames

            def recognize_detected_frames(self, frames, *, card_batch_size):
                self.card_limits.append(card_batch_size)
                return [(frame,) for frame in frames]

        analyzer = Analyzer()
        inputs = BoundedCloseableQueue(8)
        envelopes = BoundedCloseableQueue(4)
        outputs = BoundedCloseableQueue(8)
        keys = [MessageKey("test", index, index * 200) for index in range(5)]
        for key in keys:
            await inputs.put(_SkillFrameWork(key, object()))
        await inputs.close()
        await asyncio.wait_for(asyncio.gather(
            _run_skill_yolo_node(inputs, envelopes, analyzer, batch_size=1),
            _run_skill_arcface_node(envelopes, outputs, analyzer, batch_size=3),
        ), timeout=4)
        results = [await outputs.get() for _ in keys]
        self.assertEqual([result.key for result in results], keys)
        self.assertEqual(analyzer.detect_sizes, [1] * 5)
        self.assertEqual(analyzer.card_limits, [3] * 5)
        self.assertIsNone(await outputs.get())

    run(scenario())
