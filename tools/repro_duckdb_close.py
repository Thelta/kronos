"""Reproduce the analysis-store DuckDB close crash without analyzing a video.

The source analysis database is opened read-only. Every writable operation is
performed on a fresh copy in the requested output directory.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import time
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any


def _phase(name: str, **details: Any) -> None:
    suffix = " ".join(f"{key}={value}" for key, value in details.items())
    print(f"REPRO_PHASE {name}{' ' if suffix else ''}{suffix}", flush=True)


def _copy_source(source: Path, output_dir: Path, mode: str) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / f"{source.stem}.{mode}.{uuid.uuid4().hex}.duckdb"
    shutil.copy2(source, target)
    return target


def _close_only(source: Path, output_dir: Path) -> Path:
    import duckdb

    target = _copy_source(source, output_dir, "close-only")
    _phase("copy_created", target=target, bytes=target.stat().st_size)
    connection = duckdb.connect(str(target))
    _phase("connection_opened")
    connection.execute("SELECT COUNT(*) FROM skill_detections").fetchone()
    _phase("connection_close_started")
    connection.close()
    _phase("connection_close_completed")
    return target


def _load_source_rows(source: Path) -> tuple[list[list[Any]], list[list[Any]], int]:
    import duckdb

    connection = duckdb.connect(str(source), read_only=True)
    try:
        embedding_dim = int(
            connection.execute("SELECT embedding_dim FROM analysis_run").fetchone()[0]
        )
        events = [
            list(row)
            for row in connection.execute(
                "SELECT * FROM frame_events ORDER BY frame_index"
            ).fetchall()
        ]
        detections = [
            list(row)
            for row in connection.execute(
                """
                SELECT *
                FROM skill_detections
                ORDER BY frame_index, detection_index
                """
            ).fetchall()
        ]
    finally:
        connection.close()
    return events, detections, embedding_dim


def _replay(source: Path, output_dir: Path, frame_batch_size: int) -> Path:
    import duckdb
    import numpy as np

    from kronos_analyzer.analysis_store import (
        _detection_arrow_table,
        _event_arrow_table,
        _selection_arrow_table,
    )

    _phase("source_load_started")
    events, stored_detections, embedding_dim = _load_source_rows(source)
    _phase(
        "source_load_completed",
        events=len(events),
        detections=len(stored_detections),
        embedding_dim=embedding_dim,
    )

    detection_rows: list[list[Any]] = []
    embeddings: list[Any] = []
    selections: list[Any] = []
    detections_by_frame: dict[int, list[int]] = {}
    for index, stored in enumerate(stored_detections):
        embedding = np.asarray(stored[14], dtype=np.float32)
        detection_rows.append([*stored[:14], *stored[15:]])
        embeddings.append(embedding)
        detections_by_frame.setdefault(int(stored[0]), []).append(index)
        selections.append(
            SimpleNamespace(
                frame_index=stored[0],
                detection_index=stored[2],
                selected=stored[22],
                x_slot=stored[23],
                rejection_reason=stored[24],
                raised_flag=stored[25],
                raised_offset_ratio=stored[26],
            )
        )

    target = _copy_source(source, output_dir, "replay")
    _phase("copy_created", target=target, bytes=target.stat().st_size)
    connection = duckdb.connect(str(target))
    connection.execute("DELETE FROM skill_detections")
    connection.execute("DELETE FROM frame_events")
    _phase("target_cleared")

    for batch_number, start in enumerate(range(0, len(events), frame_batch_size), 1):
        event_rows = events[start : start + frame_batch_size]
        detection_indexes = [
            detection_index
            for event in event_rows
            for detection_index in detections_by_frame.get(int(event[0]), ())
        ]
        batch_detection_rows = [
            detection_rows[detection_index] for detection_index in detection_indexes
        ]
        batch_embeddings = [
            embeddings[detection_index] for detection_index in detection_indexes
        ]
        event_table = _event_arrow_table(event_rows)
        detection_table = (
            _detection_arrow_table(
                batch_detection_rows,
                batch_embeddings,
                embedding_dim,
            )
            if batch_detection_rows
            else None
        )
        connection.execute("BEGIN TRANSACTION")
        try:
            connection.register("_frame_event_batch", event_table)
            connection.execute("INSERT INTO frame_events SELECT * FROM _frame_event_batch")
            if detection_table is not None:
                connection.register("_skill_detection_batch", detection_table)
                connection.execute(
                    "INSERT INTO skill_detections SELECT * FROM _skill_detection_batch"
                )
            connection.execute("COMMIT")
        except BaseException:
            connection.execute("ROLLBACK")
            raise
        finally:
            connection.unregister("_frame_event_batch")
            if detection_table is not None:
                connection.unregister("_skill_detection_batch")
        _phase(
            "flush_completed",
            batch=batch_number,
            events=len(event_rows),
            detections=len(batch_detection_rows),
        )

    selection_table = _selection_arrow_table(selections)
    connection.register("_skill_selection_batch", selection_table)
    try:
        connection.execute(
            """
            UPDATE skill_detections AS detections
            SET selected = selection.selected,
                x_slot = selection.x_slot,
                rejection_reason = selection.rejection_reason,
                raised_flag = selection.raised_flag,
                raised_offset_ratio = selection.raised_offset_ratio
            FROM _skill_selection_batch AS selection
            WHERE detections.frame_index = selection.frame_index
              AND detections.detection_index = selection.detection_index
            """
        )
    finally:
        connection.unregister("_skill_selection_batch")
    _phase("selection_completed", records=len(selections))

    counts = connection.execute(
        """
        SELECT
            (SELECT COUNT(*) FROM frame_events),
            (SELECT COUNT(*) FROM skill_detections)
        """
    ).fetchone()
    _phase("counts_verified", events=counts[0], detections=counts[1])
    _phase("connection_close_started")
    connection.close()
    _phase("connection_close_completed")
    return target


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument(
        "--mode",
        choices=("close-only", "replay"),
        default="close-only",
    )
    parser.add_argument("--frame-batch-size", type=int, default=512)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    source = args.source.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    if args.frame_batch_size <= 0:
        raise ValueError("--frame-batch-size must be positive")

    started = time.perf_counter()
    _phase(
        "started",
        mode=args.mode,
        source=source,
        source_bytes=source.stat().st_size,
    )
    if args.mode == "close-only":
        target = _close_only(source, output_dir)
    else:
        target = _replay(source, output_dir, args.frame_batch_size)
    _phase(
        "completed",
        target=target,
        elapsed_seconds=f"{time.perf_counter() - started:.3f}",
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
