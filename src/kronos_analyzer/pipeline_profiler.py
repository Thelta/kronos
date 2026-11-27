"""Low-overhead opt-in tracing for the offline analyzer."""

from __future__ import annotations

import asyncio
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
import json
import math
from pathlib import Path
import statistics
import threading
import time
from typing import Any, Callable, Iterator


@dataclass(frozen=True, slots=True)
class _Duration:
    category: str
    name: str
    start_ns: int
    end_ns: int
    thread_name: str
    args: dict[str, Any]


class PipelineProfiler:
    """Collect Chrome/Perfetto events in memory and atomically write sidecars."""

    def __init__(self, trace_path: str | Path):
        self.trace_path = Path(trace_path)
        # A ``.gz`` trace is written gzip-compressed; Perfetto opens it
        # directly.  The summary stays plain JSON.
        trace_name = self.trace_path.name.removesuffix(".gz")
        if trace_name.endswith(".pipeline-trace.json"):
            summary_name = (
                trace_name.removesuffix(".pipeline-trace.json")
                + ".pipeline-summary.json"
            )
        else:
            summary_name = trace_name.removesuffix(".trace.json") + ".summary.json"
        self.summary_path = self.trace_path.with_name(summary_name)
        self._origin_ns = time.perf_counter_ns()
        self._durations: list[_Duration] = []
        self._counters: list[tuple[str, int, str, dict[str, Any]]] = []
        self._queue_high_water: dict[str, int] = {}
        self._lock = threading.Lock()
        self._finalized = False

    @contextmanager
    def span(
        self,
        category: str,
        name: str,
        args: dict[str, Any] | None = None,
    ) -> Iterator[None]:
        started = time.perf_counter_ns()
        try:
            yield
        finally:
            self.complete(
                category,
                name,
                started,
                time.perf_counter_ns(),
                args=args,
            )

    def complete(
        self,
        category: str,
        name: str,
        start_ns: int,
        end_ns: int,
        *,
        args: dict[str, Any] | None = None,
        thread_name: str | None = None,
    ) -> None:
        duration = _Duration(
            category=category,
            name=name,
            start_ns=start_ns,
            end_ns=max(start_ns, end_ns),
            thread_name=thread_name or threading.current_thread().name,
            args=dict(args or {}),
        )
        with self._lock:
            self._durations.append(duration)

    def complete_batch(
        self,
        items: list[
            tuple[str, str, int, int, str, dict[str, Any]]
        ],
    ) -> None:
        durations = [
            _Duration(
                category=category,
                name=name,
                start_ns=start_ns,
                end_ns=max(start_ns, end_ns),
                thread_name=thread_name,
                args=dict(args),
            )
            for category, name, start_ns, end_ns, thread_name, args in items
        ]
        with self._lock:
            self._durations.extend(durations)

    def queue_depth(self, name: str, depth: int, high_water_mark: int) -> None:
        at_ns = time.perf_counter_ns()
        with self._lock:
            self._queue_high_water[name] = max(
                self._queue_high_water.get(name, 0),
                high_water_mark,
            )
            self._counters.append(
                (
                    f"queue.{name}.depth",
                    at_ns,
                    threading.current_thread().name,
                    {"depth": depth},
                )
            )

    def counter(self, name: str, args: dict[str, Any]) -> None:
        with self._lock:
            self._counters.append(
                (
                    name,
                    time.perf_counter_ns(),
                    threading.current_thread().name,
                    dict(args),
                )
            )

    def finalize(self, *, success: bool) -> None:
        with self._lock:
            if self._finalized:
                return
            self._finalized = True
            durations = list(self._durations)
            counters = list(self._counters)
            queue_high_water = dict(self._queue_high_water)

        trace_events: list[dict[str, Any]] = []
        for item in durations:
            trace_events.append(
                {
                    "name": item.name,
                    "cat": item.category,
                    "ph": "X",
                    "ts": (item.start_ns - self._origin_ns) / 1_000.0,
                    "dur": (item.end_ns - item.start_ns) / 1_000.0,
                    "pid": 1,
                    "tid": item.thread_name,
                    "args": item.args,
                }
            )
        for name, at_ns, thread_name, args in counters:
            trace_events.append(
                {
                    "name": name,
                    "cat": "queue",
                    "ph": "C",
                    "ts": (at_ns - self._origin_ns) / 1_000.0,
                    "pid": 1,
                    "tid": thread_name,
                    "args": args,
                }
            )
        trace_events.sort(key=lambda event: (event["ts"], event["ph"], event["name"]))
        trace = {
            "displayTimeUnit": "ms",
            "traceEvents": trace_events,
            "metadata": {"success": success, "complete": success},
        }
        summary = self._build_summary(
            durations,
            queue_high_water=queue_high_water,
            success=success,
        )
        self._atomic_json(self.trace_path, trace)
        self._atomic_json(self.summary_path, summary)

    def _build_summary(
        self,
        durations: list[_Duration],
        *,
        queue_high_water: dict[str, int],
        success: bool,
    ) -> dict[str, Any]:
        grouped: dict[tuple[str, str], list[float]] = {}
        for item in durations:
            grouped.setdefault((item.category, item.name), []).append(
                (item.end_ns - item.start_ns) / 1_000_000.0
            )
        stages = {}
        for (category, name), values in sorted(grouped.items()):
            ordered = sorted(values)
            stages[f"{category}.{name}"] = {
                "count": len(values),
                "total_ms": round(sum(values), 3),
                "mean_ms": round(statistics.mean(values), 3),
                "median_ms": round(statistics.median(values), 3),
                "p95_ms": round(_percentile(ordered, 0.95), 3),
                "max_ms": round(max(values), 3),
            }
        detector = [
            item
            for item in durations
            if item.category == "service" and item.name == "ocr.detect"
        ]
        overlap_ns = _interval_overlap_ns(
            [(item.start_ns, item.end_ns) for item in detector]
        )
        detector_busy_ns = sum(item.end_ns - item.start_ns for item in detector)
        detector_union_ns = _interval_union_ns(
            [(item.start_ns, item.end_ns) for item in detector]
        )
        queue_summary: dict[str, dict[str, Any]] = {
            name: {"high_water_mark": value}
            for name, value in sorted(queue_high_water.items())
        }
        for item in durations:
            if item.category != "queue_wait" or not item.args.get("blocked"):
                continue
            queue_name, operation = item.name.rsplit(".", 1)
            entry = queue_summary.setdefault(queue_name, {"high_water_mark": 0})
            key = "full_put" if operation == "put" else "empty_get"
            duration_ms = (item.end_ns - item.start_ns) / 1_000_000.0
            entry[f"{key}_count"] = int(entry.get(f"{key}_count", 0)) + 1
            entry[f"{key}_total_ms"] = round(
                float(entry.get(f"{key}_total_ms", 0.0)) + duration_ms,
                3,
            )
            entry[f"{key}_max_ms"] = round(
                max(float(entry.get(f"{key}_max_ms", 0.0)), duration_ms),
                3,
            )
        mobile = next(
            (
                item
                for item in durations
                if item.category == "phase" and item.name == "mobile"
            ),
            None,
        )
        mobile_ns = (
            mobile.end_ns - mobile.start_ns
            if mobile is not None
            else 0
        )
        service_utilization = {}
        for name in sorted(
            {item.name for item in durations if item.category == "service"}
        ):
            intervals = [
                (
                    max(item.start_ns, mobile.start_ns),
                    min(item.end_ns, mobile.end_ns),
                )
                for item in durations
                if item.category == "service" and item.name == name
                and mobile is not None
                and item.end_ns > mobile.start_ns
                and item.start_ns < mobile.end_ns
            ]
            if not intervals:
                continue
            service_utilization[name] = round(
                100.0 * _interval_union_ns(intervals) / mobile_ns
                if mobile_ns
                else 0.0,
                3,
            )
        diagnosis = _diagnose(queue_summary, service_utilization)
        return {
            "success": success,
            "wall_ms": round(
                (time.perf_counter_ns() - self._origin_ns) / 1_000_000.0,
                3,
            ),
            "stages": stages,
            "queues": queue_summary,
            "mobile_service_utilization_percent": service_utilization,
            "detector": {
                "runs": len(detector),
                "overlap_ms": round(overlap_ns / 1_000_000.0, 3),
                "overlap_percent_of_work": round(
                    100.0 * overlap_ns / detector_busy_ns
                    if detector_busy_ns
                    else 0.0,
                    3,
                ),
                "effective_concurrency": round(
                    detector_busy_ns / detector_union_ns
                    if detector_union_ns
                    else 0.0,
                    3,
                ),
            },
            "diagnosis": diagnosis,
        }

    @staticmethod
    def _atomic_json(path: Path, value: Any) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.tmp")
        encoded = json.dumps(
            value, ensure_ascii=False, separators=(",", ":")
        ).encode("utf-8")
        if path.suffix == ".gz":
            import gzip

            encoded = gzip.compress(encoded, compresslevel=6, mtime=0)
        temporary.write_bytes(encoded)
        temporary.replace(path)


def profile_span(
    profiler: PipelineProfiler | None,
    category: str,
    name: str,
    args: dict[str, Any] | None = None,
) -> Any:
    if profiler is None:
        return nullcontext()
    return profiler.span(category, name, args)


async def run_profiled_executor(
    executor: Any,
    operation: Callable[[], Any],
    *,
    profiler: PipelineProfiler | None,
    name: str,
    args: dict[str, Any] | None = None,
) -> Any:
    loop = asyncio.get_running_loop()
    if profiler is None:
        return await loop.run_in_executor(executor, operation)
    submitted_ns = time.perf_counter_ns()

    def invoke() -> Any:
        started_ns = time.perf_counter_ns()
        if profiler is not None:
            profiler.complete(
                "executor_wait",
                name,
                submitted_ns,
                started_ns,
                args=args,
            )
        with profile_span(profiler, "service", name, args):
            return operation()

    return await loop.run_in_executor(executor, invoke)


def _percentile(ordered: list[float], percentile: float) -> float:
    if not ordered:
        return 0.0
    index = min(len(ordered) - 1, max(0, math.ceil(len(ordered) * percentile) - 1))
    return ordered[index]


def _interval_overlap_ns(intervals: list[tuple[int, int]]) -> int:
    events: list[tuple[int, int]] = []
    for start, end in intervals:
        events.append((start, 1))
        events.append((end, -1))
    events.sort(key=lambda item: (item[0], item[1]))
    active = 0
    previous: int | None = None
    overlap = 0
    for at_ns, delta in events:
        if previous is not None and active > 1:
            overlap += at_ns - previous
        active += delta
        previous = at_ns
    return overlap


def _interval_union_ns(intervals: list[tuple[int, int]]) -> int:
    if not intervals:
        return 0
    ordered = sorted(intervals)
    start, end = ordered[0]
    total = 0
    for next_start, next_end in ordered[1:]:
        if next_start > end:
            total += end - start
            start, end = next_start, next_end
        else:
            end = max(end, next_end)
    return total + end - start


def _diagnose(
    queues: dict[str, dict[str, Any]],
    utilization: dict[str, float],
) -> list[str]:
    findings: list[str] = []
    prepared = queues.get("ocr_prepared", {})
    if prepared.get("empty_get_total_ms", 0.0) > prepared.get(
        "full_put_total_ms", 0.0
    ):
        findings.append("detector_starved_by_decode_or_ocr_preparation")
    if prepared.get("full_put_total_ms", 0.0) > 0:
        findings.append("detector_or_downstream_backpressure")
    recognized = queues.get("ocr_classified", {})
    if recognized.get("full_put_total_ms", 0.0) > 0:
        findings.append("recognition_lane_backpressure")
    if utilization.get("video.decode_next", 0.0) > utilization.get(
        "ocr.detect", 0.0
    ):
        findings.append("video_decode_is_larger_mobile_service")
    if utilization.get("ocr.prepare", 0.0) > utilization.get(
        "ocr.detect", 0.0
    ):
        findings.append("ocr_preparation_is_larger_mobile_service")
    if not findings:
        findings.append("inspect_trace_for_overlapping_critical_path")
    return findings


__all__ = [
    "PipelineProfiler",
    "profile_span",
    "run_profiled_executor",
]
