from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shutil
from typing import Any, Sequence
from uuid import uuid4

from .config import RAID_SKILL_CONFIG, BurstSamplingConfig, RaidSkillConfig
from .raid_skill_postprocessing import RaidSkillSelectionSummary
from .raid_skills import RaidSkillArtifactMetadata, RaidSkillFrameDetection
from .raid_boss_catalog import resolve_raid_boss


ANALYSIS_STORE_SCHEMA_VERSION = 12


def _record_lifecycle(output_path: Path, phase: str, **details: Any) -> None:
    """Persist a small crash breadcrumb independently of the DuckDB writer."""

    path = output_path.parent / f".{output_path.name}.lifecycle.jsonl"
    payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "phase": phase,
        **details,
    }
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, sort_keys=True, default=str) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


class VideoAnalysisStore:
    """Atomic writer for the canonical per-video analysis database."""

    def __init__(
        self,
        *,
        output_path: str | Path,
        source_video_path: str | Path,
        analysis_fps: int,
        artifacts: RaidSkillArtifactMetadata,
        config: RaidSkillConfig = RAID_SKILL_CONFIG,
        battle_cost_artifact: dict[str, Any] | None = None,
        raid_boss: str = "Decagrammaton: Binah",
        flush_frame_interval: int = 512,
        burst_sampling: BurstSamplingConfig | None = None,
    ) -> None:
        if flush_frame_interval <= 0:
            raise ValueError("flush_frame_interval must be positive")
        self.output_path = Path(output_path).expanduser().resolve()
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.temp_path = self.output_path.parent / f".{self.output_path.name}.{uuid4().hex}.tmp"
        self.artifacts = artifacts
        self.raid_boss = resolve_raid_boss(raid_boss)
        self._source_video_path = Path(source_video_path).expanduser().resolve()
        self._analysis_fps = int(analysis_fps)
        self._config = config
        self._battle_cost_artifact = battle_cost_artifact
        self._frame_sampling_policy = {
            "base_fps": self._analysis_fps,
            "burst": asdict(burst_sampling) if burst_sampling is not None and burst_sampling.enabled else None,
        }
        self._connection: Any | None = None
        self._flush_frame_interval = flush_frame_interval
        self._pending_event_rows: list[list[Any]] = []
        self._pending_detection_rows: list[list[Any]] = []
        self._pending_embeddings: list[Any] = []
        self._frame_luma_rows: list[tuple[int, int, float, float | None, float | None]] = []
        self._sampled_frame_count = 0
        self._resolved_event_count = 0
        self._detection_count = 0

    def append_event(
        self,
        *,
        frame_index: int,
        video_time_ms: int,
        image_name: str,
        scene: str | None,
        scene_detection: dict[str, Any],
        combined_text: str,
        scene_payload: dict[str, Any] | None,
        ocr_lines: Sequence[Any] = (),
        scene_diagnostics: dict[str, Any] | None = None,
        detections: Sequence[RaidSkillFrameDetection] = (),
        sampling_reason: str = "base",
        frame_brightness: float | None = None,
        brightness_state: str | None = None,
        brightness_darkened_triggered: bool = False,
        brightness_recovery_triggered: bool = False,
    ) -> None:
        self._pending_event_rows.append(
            [
                int(frame_index), int(video_time_ms), image_name, scene,
                json.dumps(scene_detection, ensure_ascii=False), combined_text,
                json.dumps(
                    [
                        asdict(line)
                        if hasattr(line, "__dataclass_fields__")
                        else dict(line)
                        for line in ocr_lines
                    ],
                    ensure_ascii=False,
                ),
                json.dumps(scene_diagnostics, ensure_ascii=False)
                if scene_diagnostics is not None
                else None,
                json.dumps(scene_payload, ensure_ascii=False) if scene_payload is not None else None,
                float(frame_brightness) if frame_brightness is not None else None,
                brightness_state,
                bool(brightness_darkened_triggered), bool(brightness_recovery_triggered),
                scene_payload.get("cost_gauge_raw") if scene_payload is not None and scene == "raid" else None,
                sampling_reason,
            ]
        )
        for detection in detections:
            result = detection.result
            self._pending_embeddings.append(
                _validated_embedding(detection.embedding, self.artifacts.embedding_dim)
            )
            self._pending_detection_rows.append(
                [
                    int(frame_index), int(video_time_ms), result.detection_index,
                    *detection.roi_xyxy, *result.box_xyxy,
                    result.yolo_confidence, result.class_id, result.class_name,
                    result.empty_probability, result.empty_flag,
                    result.skill_card_id, result.character_id,
                    result.similarity, result.similarity_margin,
                    json.dumps(detection.top_matches, ensure_ascii=False),
                    result.selected, result.x_slot, result.rejection_reason,
                    result.raised_flag, result.raised_offset_ratio,
                    result.native_state, list(result.state_probabilities), result.copy_probability, result.copy_flag,
                    result.card_luma,
                ]
            )
        self._sampled_frame_count += 1
        self._resolved_event_count += scene is not None
        self._detection_count += len(detections)
        if len(self._pending_event_rows) >= self._flush_frame_interval:
            self._flush_pending_rows()

    def apply_selection(self, summary: RaidSkillSelectionSummary) -> None:
        self._flush_pending_rows()
        connection = self._ensure_open()
        _record_lifecycle(
            self.output_path,
            "selection_started",
            record_count=len(summary.records),
        )
        if summary.records:
            selection_batch = _selection_arrow_table(summary.records)
            connection.register("_skill_selection_batch", selection_batch)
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
                    """,
                )
            finally:
                connection.unregister("_skill_selection_batch")
        connection.execute(
            "UPDATE analysis_run SET selected_detection_count = ?, selected_x_centers_json = ?",
            [summary.selected_detection_count, json.dumps(summary.slot_centers)],
        )
        _record_lifecycle(
            self.output_path,
            "selection_completed",
            selected_detection_count=summary.selected_detection_count,
        )

    def record_frame_luma(
        self,
        frame_index: int,
        video_time_ms: int,
        luma: float,
        auto_goldness: float | None = None,
        hud_luma: float | None = None,
    ) -> None:
        """Buffer per-decoded-frame luma, AUTO-button goldness and pause-button
        brightness; written in one batch by finalize().

        Pure in-memory append so the decode coroutine never touches DuckDB.
        """
        self._frame_luma_rows.append(
            (
                int(frame_index),
                int(video_time_ms),
                float(luma),
                float(auto_goldness) if auto_goldness is not None else None,
                float(hud_luma) if hud_luma is not None else None,
            )
        )

    def _write_frame_luma(self, connection: Any) -> None:
        if not self._frame_luma_rows:
            return
        import pyarrow as pa

        # Sort key avoids comparing None goldness or HUD values against floats.
        rows = sorted(
            set(self._frame_luma_rows),
            key=lambda r: (r[0], r[1], r[2], r[3] is not None, r[3] or 0.0, r[4] is not None, r[4] or 0.0),
        )
        batch = pa.Table.from_arrays(
            [
                pa.array([r[0] for r in rows], type=pa.int64()),
                pa.array([r[1] for r in rows], type=pa.int64()),
                pa.array([r[2] for r in rows], type=pa.float32()),
                pa.array([r[3] for r in rows], type=pa.float32()),
                pa.array([r[4] for r in rows], type=pa.float32()),
            ],
            names=["frame_index", "video_time_ms", "luma", "auto_goldness", "hud_luma"],
        )
        connection.register("_frame_luma_batch", batch)
        try:
            connection.execute(
                """
                INSERT OR REPLACE INTO frame_luma
                    (frame_index, video_time_ms, luma, auto_goldness, hud_luma)
                SELECT frame_index, video_time_ms, luma, auto_goldness, hud_luma
                FROM _frame_luma_batch
                """
            )
        finally:
            connection.unregister("_frame_luma_batch")
        self._frame_luma_rows = []

    def finalize(self) -> Path:
        _record_lifecycle(self.output_path, "finalize_started")
        self._flush_pending_rows()
        connection = self._ensure_open()
        self._write_frame_luma(connection)
        connection.execute(
            """
            UPDATE analysis_run SET sampled_frame_count = ?, resolved_event_count = ?,
                                    detection_count = ?
            """,
            [self._sampled_frame_count, self._resolved_event_count, self._detection_count],
        )
        _record_lifecycle(
            self.output_path,
            "final_counters_written",
            sampled_frame_count=self._sampled_frame_count,
            resolved_event_count=self._resolved_event_count,
            detection_count=self._detection_count,
        )
        _record_lifecycle(self.output_path, "connection_close_started")
        connection.close()
        self._connection = None
        _record_lifecycle(self.output_path, "connection_close_completed")
        from .analysis_normalization import normalize_analysis_database

        _record_lifecycle(self.output_path, "normalization_started")
        normalize_analysis_database(self.temp_path, raid_boss=self.raid_boss.label)
        _record_lifecycle(self.output_path, "normalization_completed")
        _compact_artifact(self.temp_path, lifecycle_path=self.output_path)
        os.replace(self.temp_path, self.output_path)
        _record_lifecycle(self.output_path, "artifact_promoted")
        return self.output_path

    def abort(self) -> None:
        if hasattr(self, "output_path"):
            _record_lifecycle(self.output_path, "abort_started")
        if self._connection is not None:
            try:
                self._connection.close()
            finally:
                self._connection = None
        if hasattr(self, "temp_path") and self.temp_path.exists():
            self.temp_path.unlink()
        if hasattr(self, "output_path"):
            _record_lifecycle(self.output_path, "abort_completed")

    def _flush_pending_rows(self) -> None:
        if not self._pending_event_rows and not self._pending_detection_rows:
            return
        pending_event_count = len(self._pending_event_rows)
        pending_detection_count = len(self._pending_detection_rows)
        _record_lifecycle(
            self.output_path,
            "flush_started",
            event_count=pending_event_count,
            detection_count=pending_detection_count,
        )
        connection = self._ensure_open()
        event_batch = (
            _event_arrow_table(self._pending_event_rows)
            if self._pending_event_rows
            else None
        )
        detection_batch = (
            _detection_arrow_table(
                self._pending_detection_rows,
                self._pending_embeddings,
                self.artifacts.embedding_dim,
            )
            if self._pending_detection_rows
            else None
        )
        connection.execute("BEGIN TRANSACTION")
        try:
            if event_batch is not None:
                connection.register("_frame_event_batch", event_batch)
                connection.execute(
                    "INSERT INTO frame_events SELECT * FROM _frame_event_batch"
                )
            if detection_batch is not None:
                connection.register("_skill_detection_batch", detection_batch)
                connection.execute(
                    "INSERT INTO skill_detections SELECT * FROM _skill_detection_batch"
                )
            connection.execute("COMMIT")
        except BaseException:
            connection.execute("ROLLBACK")
            raise
        finally:
            if event_batch is not None:
                connection.unregister("_frame_event_batch")
            if detection_batch is not None:
                connection.unregister("_skill_detection_batch")
        self._pending_event_rows.clear()
        self._pending_detection_rows.clear()
        self._pending_embeddings.clear()
        _record_lifecycle(
            self.output_path,
            "flush_completed",
            event_count=pending_event_count,
            detection_count=pending_detection_count,
        )

    def _require_open(self) -> Any:
        if self._connection is None:
            raise RuntimeError("Video analysis store is closed")
        return self._connection

    def _ensure_open(self) -> Any:
        if self._connection is not None:
            return self._connection
        import duckdb

        try:
            self._connection = duckdb.connect(str(self.temp_path))
            self._create_schema()
            self._connection.execute(
                """
                INSERT INTO analysis_run VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                )
                """,
                [
                    ANALYSIS_STORE_SCHEMA_VERSION,
                    str(self._source_video_path),
                    self._analysis_fps,
                    self.artifacts.yolo_model_sha256,
                    self.artifacts.skill_model_sha256,
                    self.artifacts.canonical_source_sha256,
                    self.artifacts.canonical_cache_schema_version,
                    self.artifacts.embedding_dim,
                    self.artifacts.image_size,
                    self.artifacts.input_layout,
                    self.artifacts.input_color,
                    json.dumps(self.artifacts.input_mean),
                    json.dumps(self.artifacts.input_std),
                    json.dumps(self.artifacts.yolo_active_providers),
                    json.dumps(self.artifacts.skill_active_providers),
                    json.dumps(asdict(self._config), sort_keys=True),
                    json.dumps(self._battle_cost_artifact, sort_keys=True),
                    datetime.now(timezone.utc).isoformat(),
                    0,
                    0,
                    0,
                    0,
                    "[]",
                    self.raid_boss.label,
                    self.raid_boss.timer_max_ms,
                    "{}",
                    json.dumps(self._frame_sampling_policy, sort_keys=True),
                ],
            )
            _record_lifecycle(
                self.output_path,
                "store_created",
                temp_path=str(self.temp_path),
                source_video_path=str(self._source_video_path),
            )
            return self._connection
        except BaseException:
            self.abort()
            raise

    def _create_schema(self) -> None:
        connection = self._require_open()
        embedding_dim = self.artifacts.embedding_dim
        if embedding_dim <= 0:
            raise ValueError("Raid skill embedding dimension must be positive")
        connection.execute(
            """
            CREATE TABLE analysis_run (
                schema_version INTEGER NOT NULL, source_video_path VARCHAR NOT NULL,
                analysis_fps INTEGER NOT NULL, yolo_model_sha256 VARCHAR NOT NULL,
                skill_model_sha256 VARCHAR NOT NULL, canonical_source_sha256 VARCHAR NOT NULL,
                canonical_cache_schema_version INTEGER NOT NULL, embedding_dim INTEGER NOT NULL,
                image_size INTEGER NOT NULL, input_layout VARCHAR NOT NULL,
                input_color VARCHAR NOT NULL, input_mean_json VARCHAR NOT NULL,
                input_std_json VARCHAR NOT NULL, yolo_active_providers_json VARCHAR NOT NULL,
                skill_active_providers_json VARCHAR NOT NULL, raid_skill_config_json VARCHAR NOT NULL,
                battle_cost_artifact_json VARCHAR NOT NULL,
                created_at VARCHAR NOT NULL, sampled_frame_count BIGINT NOT NULL,
                resolved_event_count BIGINT NOT NULL, detection_count BIGINT NOT NULL,
                selected_detection_count BIGINT NOT NULL, selected_x_centers_json VARCHAR NOT NULL,
                raid_boss VARCHAR NOT NULL, raid_timer_max_ms BIGINT NOT NULL,
                raid_normalization_config_json VARCHAR NOT NULL,
                frame_sampling_policy_json VARCHAR NOT NULL
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE frame_luma (
                frame_index BIGINT PRIMARY KEY, video_time_ms BIGINT NOT NULL,
                luma FLOAT NOT NULL, auto_goldness FLOAT, hud_luma FLOAT
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE frame_events (
                frame_index BIGINT PRIMARY KEY, video_time_ms BIGINT NOT NULL,
                image_name VARCHAR NOT NULL, scene VARCHAR,
                scene_detection_json VARCHAR NOT NULL, combined_text VARCHAR NOT NULL,
                ocr_lines_json VARCHAR NOT NULL, scene_diagnostics_json VARCHAR,
                scene_payload_json VARCHAR, frame_brightness FLOAT,
                brightness_state VARCHAR, brightness_darkened_triggered BOOLEAN NOT NULL,
                brightness_recovery_triggered BOOLEAN NOT NULL,
                cost_gauge_raw DOUBLE, sampling_reason VARCHAR NOT NULL
            )
            """
        )
        connection.execute(
            f"""
            CREATE TABLE skill_detections (
                frame_index BIGINT NOT NULL REFERENCES frame_events(frame_index),
                video_time_ms BIGINT NOT NULL, detection_index INTEGER NOT NULL,
                roi_left INTEGER NOT NULL, roi_top INTEGER NOT NULL,
                roi_right INTEGER NOT NULL, roi_bottom INTEGER NOT NULL,
                box_x1 FLOAT NOT NULL, box_y1 FLOAT NOT NULL,
                box_x2 FLOAT NOT NULL, box_y2 FLOAT NOT NULL,
                yolo_confidence FLOAT NOT NULL, class_id INTEGER NOT NULL,
                class_name VARCHAR NOT NULL, embedding FLOAT[{embedding_dim}] NOT NULL,
                empty_probability FLOAT NOT NULL, empty_flag BOOLEAN NOT NULL,
                skill_card_id VARCHAR, character_id VARCHAR, similarity FLOAT,
                similarity_margin FLOAT, top_matches_json VARCHAR NOT NULL,
                selected BOOLEAN NOT NULL, x_slot INTEGER, rejection_reason VARCHAR,
                raised_flag BOOLEAN NOT NULL, raised_offset_ratio FLOAT,
                native_state VARCHAR NOT NULL, state_probabilities FLOAT[5] NOT NULL,
                copy_probability FLOAT NOT NULL, copy_flag BOOLEAN NOT NULL,
                card_luma FLOAT,
                PRIMARY KEY (frame_index, detection_index)
            )
            """
        )
        # Compatibility views keep the existing skill viewer and legacy readers
        # working while analysis_run/frame_events remain the canonical schema.
        connection.execute(
            """
            CREATE VIEW run_metadata AS
            SELECT schema_version, source_video_path, analysis_fps,
                   yolo_model_sha256, skill_model_sha256, canonical_source_sha256,
                   canonical_cache_schema_version, embedding_dim, image_size,
                   input_layout, input_color, input_mean_json, input_std_json,
                   yolo_active_providers_json, skill_active_providers_json,
                   raid_skill_config_json, created_at, detection_count,
                   selected_detection_count, selected_x_centers_json,
                   0::BIGINT AS brightness_period_count,
                   battle_cost_artifact_json
            FROM analysis_run
            """
        )
        connection.execute(
            """
            CREATE VIEW raid_frames AS
            SELECT frame_index, video_time_ms, frame_brightness,
                   brightness_state, brightness_darkened_triggered,
                   brightness_recovery_triggered
            FROM frame_events
            WHERE scene = 'raid'
            """
        )
        # Thumbnail evidence is a first-class L1 relation, but it is produced
        # after video normalization.  Its tables therefore stay independent of
        # the derived raid_team_segments roster_json.
        from .thumbnail_analysis_store import ensure_thumbnail_schema

        ensure_thumbnail_schema(connection)


def _validated_embedding(value: Any, expected_dim: int) -> Any:
    import numpy as np

    embedding = np.asarray(value, dtype=np.float32).reshape(-1)
    if embedding.shape != (expected_dim,):
        raise ValueError(f"Raid skill embedding dimension mismatch: {embedding.shape} != {(expected_dim,)}")
    if not np.isfinite(embedding).all():
        raise ValueError("Raid skill embedding contains non-finite values")
    norm = float(np.linalg.norm(embedding))
    if not math.isclose(norm, 1.0, rel_tol=1e-4, abs_tol=1e-5):
        raise ValueError(f"Raid skill embedding must be normalized, got norm={norm}")
    return embedding


def recover_completed_analysis(
    output_path: str | Path,
    *,
    source_video_path: str | Path,
    raid_boss: str,
) -> Path | None:
    """Promote a completed writer temp without re-running video analysis.

    ``sampled_frame_count`` is initialized to zero and is updated only after
    frame processing and selection have both completed.  A non-zero value is
    therefore the durable completion marker for a writer that died while
    closing its DuckDB connection.  Recovery always works on a copy, retaining
    the original temp as crash evidence and as a fallback artifact.
    """

    output = Path(output_path).expanduser().resolve()
    if output.is_file():
        return output
    expected_source = Path(source_video_path).expanduser().resolve()
    expected_boss = resolve_raid_boss(raid_boss).label
    candidates = sorted(
        output.parent.glob(f".{output.name}.*.tmp"),
        key=lambda path: path.stat().st_mtime_ns,
        reverse=True,
    )
    if not candidates:
        return None

    import duckdb

    for candidate in candidates:
        connection = None
        try:
            connection = duckdb.connect(str(candidate), read_only=True)
            rows = connection.execute(
                """
                SELECT schema_version, source_video_path, sampled_frame_count,
                       raid_boss
                FROM analysis_run
                """
            ).fetchall()
        except Exception:
            continue
        finally:
            if connection is not None:
                connection.close()
        if len(rows) != 1:
            continue
        schema_version, stored_source, sampled_frame_count, stored_boss = rows[0]
        if (
            int(schema_version) != ANALYSIS_STORE_SCHEMA_VERSION
            or int(sampled_frame_count) <= 0
            or Path(str(stored_source)).expanduser().resolve() != expected_source
            or resolve_raid_boss(str(stored_boss)).label != expected_boss
        ):
            continue

        _record_lifecycle(
            output,
            "recovery_started",
            completed_temp=str(candidate),
            sampled_frame_count=int(sampled_frame_count),
        )
        staging = output.parent / f".{output.name}.recovery.{uuid4().hex}.tmp"
        try:
            shutil.copy2(candidate, staging)
            from .analysis_normalization import normalize_analysis_database

            normalize_analysis_database(staging, raid_boss=expected_boss)
            _compact_artifact(staging, lifecycle_path=output)
            os.replace(staging, output)
        finally:
            staging.unlink(missing_ok=True)
        _record_lifecycle(
            output,
            "recovery_promoted",
            completed_temp=str(candidate),
        )
        return output
    return None


def _compact_artifact(path: Path, *, lifecycle_path: Path) -> None:
    """Reclaim space left by incremental flushes; keep the original on failure."""

    from .duckdb_compaction import compact_in_place

    _record_lifecycle(lifecycle_path, "compaction_started")
    try:
        before, after = compact_in_place(path)
    except Exception as error:
        _record_lifecycle(lifecycle_path, "compaction_failed", error=repr(error))
        return
    _record_lifecycle(
        lifecycle_path,
        "compaction_completed",
        bytes_before=before,
        bytes_after=after,
    )


def _event_arrow_table(rows: list[list[Any]]) -> Any:
    import pyarrow as pa

    columns = list(zip(*rows, strict=True))
    return pa.Table.from_arrays(
        [
            pa.array(columns[0], type=pa.int64()),
            pa.array(columns[1], type=pa.int64()),
            pa.array(columns[2], type=pa.string()),
            pa.array(columns[3], type=pa.string()),
            pa.array(columns[4], type=pa.string()),
            pa.array(columns[5], type=pa.string()),
            pa.array(columns[6], type=pa.string()),
            pa.array(columns[7], type=pa.string()),
            pa.array(columns[8], type=pa.string()),
            pa.array(columns[9], type=pa.float32()),
            pa.array(columns[10], type=pa.string()),
            pa.array(columns[11], type=pa.bool_()),
            pa.array(columns[12], type=pa.bool_()),
            pa.array(columns[13], type=pa.float64()),
            pa.array(columns[14], type=pa.string()),
        ],
        names=[
            "frame_index", "video_time_ms", "image_name", "scene",
            "scene_detection_json", "combined_text", "ocr_lines_json",
            "scene_diagnostics_json", "scene_payload_json",
            "frame_brightness", "brightness_state",
            "brightness_darkened_triggered", "brightness_recovery_triggered", "cost_gauge_raw",
            "sampling_reason",
        ],
    )


def _detection_arrow_table(
    rows: list[list[Any]],
    embeddings: list[Any],
    embedding_dim: int,
) -> Any:
    import numpy as np
    import pyarrow as pa

    if len(rows) != len(embeddings):
        raise ValueError("Detection rows and embeddings are out of sync")
    columns = list(zip(*rows, strict=True))
    embedding_matrix = np.ascontiguousarray(np.stack(embeddings), dtype=np.float32)
    embedding_values = pa.array(embedding_matrix.reshape(-1), type=pa.float32())
    embedding_array = pa.FixedSizeListArray.from_arrays(
        embedding_values,
        embedding_dim,
    )
    arrays = [
        pa.array(columns[0], type=pa.int64()),
        pa.array(columns[1], type=pa.int64()),
        pa.array(columns[2], type=pa.int32()),
        *(pa.array(columns[index], type=pa.int32()) for index in range(3, 7)),
        *(pa.array(columns[index], type=pa.float32()) for index in range(7, 12)),
        pa.array(columns[12], type=pa.int32()),
        pa.array(columns[13], type=pa.string()),
        embedding_array,
        pa.array(columns[14], type=pa.float32()),
        pa.array(columns[15], type=pa.bool_()),
        pa.array(columns[16], type=pa.string()),
        pa.array(columns[17], type=pa.string()),
        pa.array(columns[18], type=pa.float32()),
        pa.array(columns[19], type=pa.float32()),
        pa.array(columns[20], type=pa.string()),
        pa.array(columns[21], type=pa.bool_()),
        pa.array(columns[22], type=pa.int32()),
        pa.array(columns[23], type=pa.string()),
        pa.array(columns[24], type=pa.bool_()),
        pa.array(columns[25], type=pa.float32()),
        pa.array(columns[26], type=pa.string()),
        pa.array(columns[27], type=pa.list_(pa.float32(), 5)),
        pa.array(columns[28], type=pa.float32()),
        pa.array(columns[29], type=pa.bool_()),
        pa.array(columns[30], type=pa.float32()),
    ]
    return pa.Table.from_arrays(
        arrays,
        names=[
            "frame_index", "video_time_ms", "detection_index",
            "roi_left", "roi_top", "roi_right", "roi_bottom",
            "box_x1", "box_y1", "box_x2", "box_y2", "yolo_confidence",
            "class_id", "class_name", "embedding", "empty_probability",
            "empty_flag", "skill_card_id", "character_id", "similarity",
            "similarity_margin", "top_matches_json", "selected", "x_slot",
            "rejection_reason", "raised_flag", "raised_offset_ratio",
            "native_state", "state_probabilities", "copy_probability", "copy_flag",
            "card_luma",
        ],
    )


def _selection_arrow_table(records: Sequence[Any]) -> Any:
    import pyarrow as pa

    return pa.Table.from_pydict(
        {
            "frame_index": pa.array(
                [record.frame_index for record in records], type=pa.int64()
            ),
            "detection_index": pa.array(
                [record.detection_index for record in records], type=pa.int32()
            ),
            "selected": pa.array(
                [record.selected for record in records], type=pa.bool_()
            ),
            "x_slot": pa.array(
                [record.x_slot for record in records], type=pa.int32()
            ),
            "rejection_reason": pa.array(
                [record.rejection_reason for record in records], type=pa.string()
            ),
            "raised_flag": pa.array(
                [record.raised_flag for record in records], type=pa.bool_()
            ),
            "raised_offset_ratio": pa.array(
                [record.raised_offset_ratio for record in records], type=pa.float32()
            ),
        }
    )


__all__ = [
    "ANALYSIS_STORE_SCHEMA_VERSION",
    "VideoAnalysisStore",
    "recover_completed_analysis",
]
