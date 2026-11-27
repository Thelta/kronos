from __future__ import annotations

import asyncio
import json
from pathlib import Path
import tempfile
import time

from kronos_analyzer.offline_runtime import BoundedCloseableQueue
from kronos_analyzer.offline_analyzer import _AsyncVideoReader
from kronos_analyzer.pipeline_profiler import (
    PipelineProfiler,
    profile_span,
    run_profiled_executor,
)


def test_profiler_writes_valid_trace_summary_and_detector_overlap() -> None:
    with tempfile.TemporaryDirectory() as directory:
        trace_path = Path(directory) / "sample.pipeline-trace.json"
        profiler = PipelineProfiler(trace_path)
        base = time.perf_counter_ns()
        profiler.complete(
            "phase",
            "mobile",
            base,
            base + 10_000_000,
        )
        profiler.complete(
            "service",
            "ocr.detect",
            base + 1_000_000,
            base + 5_000_000,
            args={"batch_id": 0},
            thread_name="detector-0",
        )
        profiler.complete(
            "service",
            "ocr.detect",
            base + 3_000_000,
            base + 7_000_000,
            args={"batch_id": 1},
            thread_name="detector-1",
        )
        profiler.finalize(success=True)

        trace = json.loads(trace_path.read_text(encoding="utf-8"))
        summary_path = Path(directory) / "sample.pipeline-summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))

        assert trace["metadata"] == {"success": True, "complete": True}
        assert len(trace["traceEvents"]) == 3
        assert summary["detector"]["runs"] == 2
        assert summary["detector"]["overlap_ms"] == 2.0
        assert summary["detector"]["effective_concurrency"] == 1.333


def test_profiler_gzips_trace_and_keeps_plain_summary() -> None:
    import gzip

    with tempfile.TemporaryDirectory() as directory:
        trace_path = Path(directory) / "sample.pipeline-trace.json.gz"
        profiler = PipelineProfiler(trace_path)
        base = time.perf_counter_ns()
        profiler.complete("phase", "mobile", base, base + 1_000_000)
        profiler.finalize(success=True)

        trace = json.loads(gzip.decompress(trace_path.read_bytes()))
        summary_path = Path(directory) / "sample.pipeline-summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))

        assert trace["traceEvents"][0]["name"] == "mobile"
        assert summary["stages"]["phase.mobile"]["count"] == 1


def test_profiled_queue_records_backpressure_and_high_water_mark() -> None:
    async def scenario(trace_path: Path) -> None:
        profiler = PipelineProfiler(trace_path)
        queue = BoundedCloseableQueue[int](
            1,
            name="test",
            profiler=profiler,
        )
        await queue.put(1)
        blocked = asyncio.create_task(queue.put(2))
        await asyncio.sleep(0)
        assert not blocked.done()
        assert await queue.get() == 1
        await blocked
        assert await queue.get() == 2
        waiting = asyncio.create_task(queue.get())
        await asyncio.sleep(0)
        assert not waiting.done()
        await queue.close()
        assert await waiting is None
        profiler.finalize(success=True)

    with tempfile.TemporaryDirectory() as directory:
        trace_path = Path(directory) / "queue.pipeline-trace.json"
        asyncio.run(scenario(trace_path))
        summary = json.loads(
            (Path(directory) / "queue.pipeline-summary.json").read_text(
                encoding="utf-8"
            )
        )
        assert summary["queues"]["test"]["high_water_mark"] == 1
        assert summary["queues"]["test"]["full_put_count"] == 1
        assert summary["queues"]["test"]["empty_get_count"] >= 1


def test_profiled_executor_separates_wait_and_service() -> None:
    async def scenario(trace_path: Path) -> None:
        from concurrent.futures import ThreadPoolExecutor

        profiler = PipelineProfiler(trace_path)
        executor = ThreadPoolExecutor(max_workers=1)
        try:
            assert (
                await run_profiled_executor(
                    executor,
                    lambda: 7,
                    profiler=profiler,
                    name="model.test",
                )
                == 7
            )
        finally:
            executor.shutdown(wait=True)
        profiler.finalize(success=False)

    with tempfile.TemporaryDirectory() as directory:
        trace_path = Path(directory) / "executor.pipeline-trace.json"
        asyncio.run(scenario(trace_path))
        trace = json.loads(trace_path.read_text(encoding="utf-8"))
        categories = {
            (event["cat"], event["name"])
            for event in trace["traceEvents"]
            if event["ph"] == "X"
        }
        assert ("executor_wait", "model.test") in categories
        assert ("service", "model.test") in categories
        assert trace["metadata"] == {"success": False, "complete": False}


def test_profiled_video_reader_flushes_decode_events() -> None:
    class Source:
        def iter_frames(self, _path):
            yield "frame"

    async def scenario(trace_path: Path) -> None:
        profiler = PipelineProfiler(trace_path)
        reader = _AsyncVideoReader(Source(), Path("source.mp4"), profiler=profiler)
        assert await reader.next() == "frame"
        assert await reader.next() is None
        await reader.close()
        profiler.finalize(success=True)

    with tempfile.TemporaryDirectory() as directory:
        trace_path = Path(directory) / "reader.pipeline-trace.json"
        asyncio.run(scenario(trace_path))
        trace = json.loads(trace_path.read_text(encoding="utf-8"))
        decode_events = [
            event
            for event in trace["traceEvents"]
            if event["name"] == "video.decode_next"
        ]
        assert len(decode_events) == 2


def test_nested_spans_keep_bounded_metadata_and_close_on_exception() -> None:
    with tempfile.TemporaryDirectory() as directory:
        trace_path = Path(directory) / "nested.pipeline-trace.json"
        profiler = PipelineProfiler(trace_path)
        try:
            with profile_span(
                profiler,
                "model",
                "model.skill.arcface.session_run",
                {
                    "batch_size": 8,
                    "chunk_index": 1,
                    "input_shape": [8, 3, 128, 128],
                },
            ):
                raise RuntimeError("expected")
        except RuntimeError:
            pass
        profiler.finalize(success=False)
        trace = json.loads(trace_path.read_text(encoding="utf-8"))
        event = trace["traceEvents"][0]
        assert event["name"] == "model.skill.arcface.session_run"
        assert event["dur"] >= 0
        assert event["args"] == {
            "batch_size": 8,
            "chunk_index": 1,
            "input_shape": [8, 3, 128, 128],
        }


def test_disabled_span_is_a_noop_context_manager() -> None:
    with profile_span(None, "model", "model.skill.arcface.session_run"):
        pass
