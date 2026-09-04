"""Deterministic bounded-queue primitives for offline video analysis.

The runtime deliberately has no latency timer.  A batch is executed only when it
is full or when its input queue is closed.  Results carry stable keys and are
joined in key order, so task scheduling and model completion order cannot affect
the reducer.
"""

from __future__ import annotations

import asyncio
from concurrent.futures import Executor
from dataclasses import dataclass
import time
from typing import Any, Awaitable, Callable, Generic, Iterable, TypeVar


T = TypeVar("T")
U = TypeVar("U")


@dataclass(frozen=True, order=True, slots=True)
class MessageKey:
    """Globally stable identity for work derived from one sampled frame."""

    stream_id: str
    frame_index: int
    item_index: int = 0

    def __post_init__(self) -> None:
        if not self.stream_id:
            raise ValueError("message stream_id must not be empty")
        if self.frame_index < 0 or self.item_index < 0:
            raise ValueError("message indices must be nonnegative")


@dataclass(frozen=True, slots=True)
class WorkItem(Generic[T]):
    key: MessageKey
    payload: T


class QueueClosed(RuntimeError):
    """Raised when attempting to put into an explicitly closed queue."""


class BoundedCloseableQueue(Generic[T]):
    """Typed async queue with explicit, idempotent close semantics.

    Closing never needs a sentinel slot, so it cannot deadlock behind a full
    bounded queue.  Consumers drain already-enqueued work before observing EOF.
    """

    def __init__(
        self,
        maxsize: int,
        *,
        name: str | None = None,
        profiler: Any | None = None,
    ):
        if maxsize <= 0:
            raise ValueError("queue maxsize must be positive")
        self._queue: asyncio.Queue[T] = asyncio.Queue(maxsize=maxsize)
        self._closed = False
        self._condition = asyncio.Condition()
        self._high_water_mark = 0
        self._name = name
        self._profiler = profiler

    @property
    def maxsize(self) -> int:
        return self._queue.maxsize

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def high_water_mark(self) -> int:
        """Largest number of buffered items observed for this queue."""

        return self._high_water_mark

    def qsize(self) -> int:
        return self._queue.qsize()

    async def put(self, item: T) -> None:
        started_ns = time.perf_counter_ns()
        blocked = self._queue.full()
        async with self._condition:
            while self._queue.full():
                if self._closed:
                    raise QueueClosed("queue is closed")
                await self._condition.wait()
            if self._closed:
                raise QueueClosed("queue is closed")
            self._queue.put_nowait(item)
            self._high_water_mark = max(
                self._high_water_mark,
                self._queue.qsize(),
            )
            self._condition.notify_all()
        self._record_queue_operation("put", started_ns, blocked=blocked)

    async def get(self) -> T | None:
        started_ns = time.perf_counter_ns()
        blocked = self._queue.empty() and not self._closed
        async with self._condition:
            while self._queue.empty():
                if self._closed:
                    self._record_queue_operation("get", started_ns, blocked=blocked)
                    return None
                await self._condition.wait()
            item = self._queue.get_nowait()
            self._condition.notify_all()
        self._record_queue_operation("get", started_ns, blocked=blocked)
        return item

    async def close(self) -> None:
        async with self._condition:
            self._closed = True
            self._condition.notify_all()

    def _record_queue_operation(
        self,
        operation: str,
        started_ns: int,
        *,
        blocked: bool,
    ) -> None:
        if self._profiler is None or self._name is None:
            return
        self._profiler.complete(
            "queue_wait",
            f"{self._name}.{operation}",
            started_ns,
            time.perf_counter_ns(),
            args={
                "depth": self._queue.qsize(),
                "capacity": self._queue.maxsize,
                "blocked": blocked,
            },
        )
        self._profiler.queue_depth(
            self._name,
            self._queue.qsize(),
            self._high_water_mark,
        )


BatchFunction = Callable[[list[T]], list[U]]


class AsyncBatchWorker(Generic[T, U]):
    """Single-owner blocking model worker with deterministic microbatch flushes."""

    def __init__(
        self,
        *,
        input_queue: BoundedCloseableQueue[WorkItem[T]],
        output_queue: BoundedCloseableQueue[WorkItem[U]],
        batch_size: int,
        predict_batch: BatchFunction[T, U],
        execution_permit: asyncio.Semaphore,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        self.input_queue = input_queue
        self.output_queue = output_queue
        self.batch_size = batch_size
        self.predict_batch = predict_batch
        self.execution_permit = execution_permit

    async def run(self) -> None:
        batch: list[WorkItem[T]] = []
        try:
            while True:
                item = await self.input_queue.get()
                if item is None:
                    if batch:
                        await self._flush(batch)
                    return
                batch.append(item)
                if len(batch) == self.batch_size:
                    await self._flush(batch)
                    batch = []
        finally:
            await self.output_queue.close()

    async def _flush(self, batch: list[WorkItem[T]]) -> None:
        async with self.execution_permit:
            # ONNX Runtime, OpenCV, and RapidOCR are blocking APIs.  Keeping the
            # model object owned by this coroutine while running the call on a
            # worker thread preserves ownership without blocking orchestration.
            values = await asyncio.to_thread(
                self.predict_batch, [item.payload for item in batch]
            )
        if len(values) != len(batch):
            raise ValueError(
                f"batch function returned {len(values)} results for {len(batch)} inputs"
            )
        for item, value in zip(batch, values, strict=True):
            await self.output_queue.put(WorkItem(item.key, value))


async def collect_ordered(
    queue: BoundedCloseableQueue[WorkItem[T]],
    expected_keys: Iterable[MessageKey],
) -> tuple[WorkItem[T], ...]:
    """Join arbitrarily completed work and return it in caller-declared order."""

    order = tuple(expected_keys)
    if len(set(order)) != len(order):
        raise ValueError("expected message keys must be unique")
    expected = set(order)
    joined: dict[MessageKey, WorkItem[T]] = {}
    while True:
        item = await queue.get()
        if item is None:
            break
        if item.key not in expected:
            raise KeyError(f"unexpected result key: {item.key}")
        if item.key in joined:
            raise ValueError(f"duplicate result key: {item.key}")
        joined[item.key] = item
    missing = [key for key in order if key not in joined]
    if missing:
        raise RuntimeError(f"result stream closed with {len(missing)} missing keys")
    return tuple(joined[key] for key in order)


async def run_pipeline_tasks(*coroutines: Awaitable[object]) -> tuple[object, ...]:
    """Run a stage group and cancel siblings promptly after the first failure."""

    tasks = [asyncio.create_task(coroutine) for coroutine in coroutines]
    try:
        return tuple(await asyncio.gather(*tasks))
    except BaseException:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise


async def shutdown_executor(
    executor: Executor,
    *,
    cancel_futures: bool = False,
) -> None:
    """Drain a private executor without joining worker threads on the event loop.

    Cancelling an ``asyncio`` wrapper cannot stop work already running in a
    thread.  The join therefore remains necessary for deterministic ownership,
    but it must happen on another thread so sibling cancellation and signal
    handling can continue.
    """

    shutdown_task = asyncio.create_task(
        asyncio.to_thread(
            executor.shutdown,
            wait=True,
            cancel_futures=cancel_futures,
        )
    )
    try:
        await asyncio.shield(shutdown_task)
    except asyncio.CancelledError:
        # Preserve executor ownership even if cleanup itself is cancelled. The
        # join stays off-loop; await it before propagating the cancellation.
        await asyncio.shield(shutdown_task)
        raise


async def execute_batched(
    items: Iterable[WorkItem[T]],
    *,
    batch_size: int,
    queue_size: int,
    predict_batch: BatchFunction[T, U],
    execution_permit: asyncio.Semaphore | None = None,
) -> tuple[WorkItem[U], ...]:
    """Convenience runner used by synchronous CLI entry points."""

    materialized = tuple(items)
    incoming = BoundedCloseableQueue[WorkItem[T]](queue_size)
    outgoing = BoundedCloseableQueue[WorkItem[U]](queue_size)
    worker = AsyncBatchWorker(
        input_queue=incoming,
        output_queue=outgoing,
        batch_size=batch_size,
        predict_batch=predict_batch,
        execution_permit=execution_permit or asyncio.Semaphore(1),
    )

    async def produce() -> None:
        try:
            for item in materialized:
                await incoming.put(item)
        finally:
            await incoming.close()

    worker_task = asyncio.create_task(worker.run())
    producer_task = asyncio.create_task(produce())
    try:
        try:
            joined = await collect_ordered(
                outgoing, [item.key for item in materialized]
            )
        except RuntimeError:
            # A worker failure closes its output in ``finally``.  Await it
            # before reporting a generic missing-key join so the originating
            # frame/model exception is preserved.
            await worker_task
            raise
        await producer_task
        await worker_task
        return joined
    except BaseException:
        producer_task.cancel()
        worker_task.cancel()
        await asyncio.gather(producer_task, worker_task, return_exceptions=True)
        raise


__all__ = [
    "AsyncBatchWorker",
    "BoundedCloseableQueue",
    "MessageKey",
    "QueueClosed",
    "WorkItem",
    "collect_ordered",
    "execute_batched",
    "run_pipeline_tasks",
    "shutdown_executor",
]
