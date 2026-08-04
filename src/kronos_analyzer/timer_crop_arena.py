"""Compact append-only timer-crop arena with an mmap-readable index."""

from __future__ import annotations

from contextlib import closing
import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import mmap
import os
from pathlib import Path
import sqlite3
import zlib
from typing import Any, Iterator

from .offline_runtime import BoundedCloseableQueue, shutdown_executor
from .pipeline_profiler import PipelineProfiler, run_profiled_executor


TIMER_ARENA_QUEUE_SIZE = 64


@dataclass(frozen=True, slots=True)
class TimerCropRecord:
    record_id: int
    stream_id: str
    frame_index: int
    offset: int
    length: int
    raw_length: int
    shape: tuple[int, ...]
    dtype: str
    codec: str
    sha256: str
    candidate_reason: str


class TimerCropArena:
    def __init__(self, directory: str | Path):
        self.directory = Path(directory).expanduser().resolve()
        self.directory.mkdir(parents=True, exist_ok=True)
        self.data_path = self.directory / "timer_crops.arena"
        self.index_path = self.directory / "timer_crops.sqlite3"
        self._initialize_index()
        self._records = self._recover()

    @property
    def records(self) -> tuple[TimerCropRecord, ...]:
        return tuple(self._records)

    def append(
        self,
        *,
        stream_id: str,
        frame_index: int,
        crop: Any,
        candidate_reason: str,
    ) -> TimerCropRecord:
        import numpy as np

        array = np.ascontiguousarray(crop)
        if array.size == 0:
            raise ValueError("timer crop must not be empty")
        raw = memoryview(array).cast("B").tobytes()
        compressed = zlib.compress(raw, level=6)
        offset = self.data_path.stat().st_size if self.data_path.exists() else 0
        with self.data_path.open("ab") as handle:
            handle.write(compressed)
            handle.flush()
            os.fsync(handle.fileno())
        record = TimerCropRecord(
            record_id=len(self._records),
            stream_id=stream_id,
            frame_index=int(frame_index),
            offset=offset,
            length=len(compressed),
            raw_length=len(raw),
            shape=tuple(int(value) for value in array.shape),
            dtype=str(array.dtype),
            codec="zlib",
            sha256=hashlib.sha256(raw).hexdigest(),
            candidate_reason=candidate_reason,
        )
        with closing(self._connect()) as connection:
            connection.execute(
                """
                INSERT INTO timer_crops VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.record_id,
                    record.stream_id,
                    record.frame_index,
                    record.offset,
                    record.length,
                    record.raw_length,
                    ",".join(str(value) for value in record.shape),
                    record.dtype,
                    record.codec,
                    record.sha256,
                    record.candidate_reason,
                ),
            )
            connection.commit()
        self._records.append(record)
        return record

    def read(self, record_id: int) -> Any:
        import numpy as np

        record = self._records[record_id]
        with self.data_path.open("rb") as handle:
            with mmap.mmap(handle.fileno(), length=0, access=mmap.ACCESS_READ) as mapped:
                compressed = mapped[record.offset : record.offset + record.length]
        raw = zlib.decompress(compressed)
        if len(raw) != record.raw_length:
            raise ValueError(f"timer crop {record_id} has invalid decompressed length")
        if hashlib.sha256(raw).hexdigest() != record.sha256:
            raise ValueError(f"timer crop {record_id} checksum mismatch")
        return np.frombuffer(raw, dtype=np.dtype(record.dtype)).reshape(record.shape).copy()

    def iter_records(self) -> Iterator[TimerCropRecord]:
        yield from self._records

    def _recover(self) -> list[TimerCropRecord]:
        records: list[TimerCropRecord] = []
        valid_data_end = 0
        data_size = self.data_path.stat().st_size if self.data_path.exists() else 0
        invalid_from: int | None = None
        with closing(self._connect()) as connection:
            rows = connection.execute(
                """
                SELECT record_id, stream_id, frame_index, offset, length,
                       raw_length, shape, dtype, codec, sha256, candidate_reason
                FROM timer_crops ORDER BY record_id
                """
            ).fetchall()
            for row in rows:
                record = TimerCropRecord(
                    record_id=int(row[0]),
                    stream_id=str(row[1]),
                    frame_index=int(row[2]),
                    offset=int(row[3]),
                    length=int(row[4]),
                    raw_length=int(row[5]),
                    shape=tuple(int(value) for value in str(row[6]).split(",")),
                    dtype=str(row[7]),
                    codec=str(row[8]),
                    sha256=str(row[9]),
                    candidate_reason=str(row[10]),
                )
                if (
                    record.record_id != len(records)
                    or record.offset != valid_data_end
                    or record.offset + record.length > data_size
                ):
                    invalid_from = record.record_id
                    break
                records.append(record)
                valid_data_end = record.offset + record.length
            if invalid_from is not None:
                connection.execute(
                    "DELETE FROM timer_crops WHERE record_id >= ?",
                    (invalid_from,),
                )
                connection.commit()
        if self.data_path.exists() and data_size != valid_data_end:
            with self.data_path.open("r+b") as handle:
                handle.truncate(valid_data_end)
        return records

    def _initialize_index(self) -> None:
        with closing(self._connect()) as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS timer_crops (
                    record_id INTEGER PRIMARY KEY,
                    stream_id TEXT NOT NULL,
                    frame_index INTEGER NOT NULL,
                    offset INTEGER NOT NULL,
                    length INTEGER NOT NULL,
                    raw_length INTEGER NOT NULL,
                    shape TEXT NOT NULL,
                    dtype TEXT NOT NULL,
                    codec TEXT NOT NULL,
                    sha256 TEXT NOT NULL,
                    candidate_reason TEXT NOT NULL,
                    UNIQUE(stream_id, frame_index)
                )
                """
            )
            connection.commit()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.index_path, timeout=30.0)
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA synchronous=FULL")
        connection.execute("PRAGMA mmap_size=268435456")
        connection.execute("PRAGMA busy_timeout=30000")
        return connection


@dataclass(frozen=True, slots=True)
class TimerCropWrite:
    stream_id: str
    frame_index: int
    crop: Any
    candidate_reason: str


class AsyncTimerCropWriter:
    """Single-owner arena writer that keeps compression and fsync off-loop."""

    def __init__(
        self,
        arena: TimerCropArena,
        *,
        profiler: PipelineProfiler | None = None,
    ):
        self.arena = arena
        self.profiler = profiler
        self.queue = BoundedCloseableQueue[TimerCropWrite](
            TIMER_ARENA_QUEUE_SIZE,
            name="timer_arena",
            profiler=profiler,
        )
        self._executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="kronos-timer-arena",
        )

    async def run(self) -> None:
        try:
            while True:
                request = await self.queue.get()
                if request is None:
                    return
                await run_profiled_executor(
                    self._executor,
                    lambda request=request: self.arena.append(
                        stream_id=request.stream_id,
                        frame_index=request.frame_index,
                        crop=request.crop,
                        candidate_reason=request.candidate_reason,
                    ),
                    profiler=self.profiler,
                    name="timer_arena.append",
                    args={"frame_index": request.frame_index},
                )
        finally:
            await shutdown_executor(self._executor, cancel_futures=False)


__all__ = [
    "AsyncTimerCropWriter",
    "TIMER_ARENA_QUEUE_SIZE",
    "TimerCropArena",
    "TimerCropRecord",
    "TimerCropWrite",
]
