"""Restartable SQLite staging for the mobile OCR pass."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sqlite3
from typing import Any, Iterable, Iterator, Mapping

from .offline_runtime import BoundedCloseableQueue, shutdown_executor
from .pipeline_profiler import PipelineProfiler, run_profiled_executor


CHECKPOINT_SCHEMA_VERSION = 2
CHECKPOINT_COMMIT_SIZE = 64
CHECKPOINT_QUEUE_SIZE = 128


@dataclass(frozen=True, slots=True)
class CheckpointIdentity:
    stream_id: str
    source_video_path: str
    policy_fingerprint: str


class MobileEvidenceCheckpoint:
    """SQLite/WAL checkpoint with transaction-sized durability boundaries."""

    def __init__(self, directory: str | Path, identity: CheckpointIdentity):
        if not identity.stream_id:
            raise ValueError("checkpoint stream_id must not be empty")
        self.directory = Path(directory).expanduser().resolve()
        self.directory.mkdir(parents=True, exist_ok=True)
        self.database_path = self.directory / "mobile_evidence.sqlite3"
        self.identity = identity
        self._initialize()

    @property
    def count(self) -> int:
        with closing(self._connect()) as connection:
            row = connection.execute(
                "SELECT record_count FROM checkpoint_metadata WHERE singleton = 1"
            ).fetchone()
        return int(row[0])

    @property
    def last_frame_index(self) -> int | None:
        with closing(self._connect()) as connection:
            row = connection.execute(
                "SELECT last_frame_index FROM checkpoint_metadata WHERE singleton = 1"
            ).fetchone()
        return None if row[0] is None else int(row[0])

    def records(self) -> Iterator[dict[str, Any]]:
        with closing(self._connect()) as connection:
            rows = connection.execute(
                """
                SELECT frame_index, video_time_ms, image_name, dump_json,
                       scene_detection_json, provenance_json
                FROM mobile_evidence
                WHERE stream_id = ?
                ORDER BY frame_index
                """,
                (self.identity.stream_id,),
            ).fetchall()
        for row in rows:
            yield {
                "frame_index": int(row[0]),
                "video_time_ms": int(row[1]),
                "image_name": str(row[2]),
                "dump": json.loads(row[3]),
                "scene_detection": json.loads(row[4]),
                "ocr_provenance": json.loads(row[5]),
            }

    def is_mobile_complete(self) -> bool:
        with closing(self._connect()) as connection:
            row = connection.execute(
                "SELECT mobile_complete FROM checkpoint_metadata WHERE singleton = 1"
            ).fetchone()
        return bool(row[0])

    def commit(
        self,
        records: Iterable[Mapping[str, Any]],
        *,
        mobile_complete: bool = False,
    ) -> None:
        """Commit one ordered evidence group atomically.

        Frames are strictly increasing within a group. A later group may fill
        frames between earlier ones (the burst post pass adds frames between
        base frames); re-committing a frame violates the primary key.
        """

        materialized = [dict(record) for record in records]
        with closing(self._connect()) as connection:
            connection.execute("BEGIN IMMEDIATE")
            metadata = connection.execute(
                """
                SELECT record_count, last_frame_index, mobile_complete
                FROM checkpoint_metadata WHERE singleton = 1
                """
            ).fetchone()
            last = None if metadata[1] is None else int(metadata[1])
            previous: int | None = None
            for record in materialized:
                frame_index = int(record["frame_index"])
                if previous is not None and frame_index <= previous:
                    raise ValueError("checkpoint frame indices must be strictly increasing")
                connection.execute(
                    """
                    INSERT INTO mobile_evidence(
                        stream_id, frame_index, video_time_ms, image_name,
                        dump_json, scene_detection_json, provenance_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        self.identity.stream_id,
                        frame_index,
                        int(record["video_time_ms"]),
                        str(record["image_name"]),
                        _json(record["dump"]),
                        _json(record["scene_detection"]),
                        _json(record["ocr_provenance"]),
                    ),
                )
                previous = frame_index
                last = frame_index if last is None else max(last, frame_index)
            count = int(metadata[0]) + len(materialized)
            connection.execute(
                """
                UPDATE checkpoint_metadata
                SET record_count = ?, last_frame_index = ?, mobile_complete = ?
                WHERE singleton = 1
                """,
                (
                    count,
                    last,
                    int(bool(metadata[2]) or mobile_complete),
                ),
            )
            connection.commit()

    def _initialize(self) -> None:
        with closing(self._connect()) as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS checkpoint_metadata (
                    singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
                    schema_version INTEGER NOT NULL,
                    stream_id TEXT NOT NULL,
                    source_video_path TEXT NOT NULL,
                    policy_fingerprint TEXT NOT NULL,
                    record_count INTEGER NOT NULL,
                    last_frame_index INTEGER,
                    mobile_complete INTEGER NOT NULL CHECK (mobile_complete IN (0, 1))
                );
                CREATE TABLE IF NOT EXISTS mobile_evidence (
                    stream_id TEXT NOT NULL,
                    frame_index INTEGER NOT NULL,
                    video_time_ms INTEGER NOT NULL,
                    image_name TEXT NOT NULL,
                    dump_json TEXT NOT NULL,
                    scene_detection_json TEXT NOT NULL,
                    provenance_json TEXT NOT NULL,
                    PRIMARY KEY (stream_id, frame_index)
                ) WITHOUT ROWID;
                """
            )
            row = connection.execute(
                """
                SELECT schema_version, stream_id, source_video_path,
                       policy_fingerprint
                FROM checkpoint_metadata WHERE singleton = 1
                """
            ).fetchone()
            expected = (
                CHECKPOINT_SCHEMA_VERSION,
                self.identity.stream_id,
                self.identity.source_video_path,
                self.identity.policy_fingerprint,
            )
            if row is None:
                connection.execute(
                    """
                    INSERT INTO checkpoint_metadata VALUES (1, ?, ?, ?, ?, 0, NULL, 0)
                    """,
                    expected,
                )
                connection.commit()
            elif tuple(row) != expected:
                names = (
                    "schema_version",
                    "stream_id",
                    "source_video_path",
                    "policy_fingerprint",
                )
                mismatch = next(
                    name
                    for name, actual, wanted in zip(names, row, expected, strict=True)
                    if actual != wanted
                )
                raise ValueError(f"checkpoint identity mismatch for {mismatch}")

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path, timeout=30.0)
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA synchronous=FULL")
        connection.execute("PRAGMA foreign_keys=ON")
        connection.execute("PRAGMA busy_timeout=30000")
        return connection


class AsyncCheckpointWriter:
    """Supervised async consumer backed by one dedicated SQLite thread."""

    def __init__(
        self,
        checkpoint: MobileEvidenceCheckpoint,
        *,
        commit_size: int = CHECKPOINT_COMMIT_SIZE,
        profiler: PipelineProfiler | None = None,
    ):
        if commit_size <= 0:
            raise ValueError("checkpoint commit size must be positive")
        self.checkpoint = checkpoint
        self.commit_size = commit_size
        self.profiler = profiler
        self.queue = BoundedCloseableQueue[Mapping[str, Any]](
            CHECKPOINT_QUEUE_SIZE,
            name="checkpoint",
            profiler=profiler,
        )
        self._executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="kronos-checkpoint",
        )

    async def run(self) -> None:
        batch: list[Mapping[str, Any]] = []
        try:
            while True:
                record = await self.queue.get()
                if record is None:
                    await self._commit(batch, mobile_complete=True)
                    return
                batch.append(record)
                if len(batch) == self.commit_size:
                    await self._commit(batch)
                    batch = []
        finally:
            await shutdown_executor(self._executor, cancel_futures=False)

    async def _commit(
        self,
        records: list[Mapping[str, Any]],
        *,
        mobile_complete: bool = False,
    ) -> None:
        future = asyncio.create_task(run_profiled_executor(
            self._executor,
            lambda: self.checkpoint.commit(
                records,
                mobile_complete=mobile_complete,
            ),
            profiler=self.profiler,
            name="checkpoint.commit",
            args={
                "records": len(records),
                "mobile_complete": mobile_complete,
            },
        ))
        try:
            await asyncio.shield(future)
        except asyncio.CancelledError:
            await future
            raise


def policy_fingerprint(policy: Mapping[str, Any]) -> str:
    encoded = _json(policy).encode()
    return hashlib.sha256(encoded).hexdigest()


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


__all__ = [
    "AsyncCheckpointWriter",
    "CHECKPOINT_COMMIT_SIZE",
    "CHECKPOINT_QUEUE_SIZE",
    "CHECKPOINT_SCHEMA_VERSION",
    "CheckpointIdentity",
    "MobileEvidenceCheckpoint",
    "policy_fingerprint",
]
