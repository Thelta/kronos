from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence
from uuid import uuid4

from .config import RAID_SKILL_CONFIG, RaidSkillConfig
from .raid_skills import RaidSkillArtifactMetadata, RaidSkillFrameDetection

if TYPE_CHECKING:
    from .raid_skill_postprocessing import RaidSkillSelectionSummary
    from .session_aggregator import SessionSummary


RAID_SKILL_STORE_SCHEMA_VERSION = 4


class RaidSkillEmbeddingStore:
    """Incremental per-video embedding writer with atomic finalization."""

    def __init__(
        self,
        *,
        output_path: str | Path,
        source_video_path: str | Path,
        analysis_fps: int,
        artifacts: RaidSkillArtifactMetadata,
        config: RaidSkillConfig = RAID_SKILL_CONFIG,
        flush_frame_interval: int = 512,
    ) -> None:
        import duckdb

        if flush_frame_interval <= 0:
            raise ValueError("flush_frame_interval must be positive")
        self.output_path = Path(output_path).expanduser().resolve()
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.temp_path = self.output_path.parent / (
            f".{self.output_path.name}.{uuid4().hex}.tmp"
        )
        self.artifacts = artifacts
        self._connection: Any | None = None
        self._detection_count = 0
        self._brightness_period_count = 0
        self._flush_frame_interval = flush_frame_interval
        self._pending_frame_rows: list[list[Any]] = []
        self._pending_detection_rows: list[list[Any]] = []
        try:
            self._connection = duckdb.connect(str(self.temp_path))
            self._create_schema()
            self._connection.execute(
                """
                INSERT INTO run_metadata VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                )
                """,
                [
                    RAID_SKILL_STORE_SCHEMA_VERSION,
                    str(Path(source_video_path).expanduser().resolve()),
                    int(analysis_fps),
                    artifacts.yolo_model_sha256,
                    artifacts.skill_model_sha256,
                    artifacts.canonical_source_sha256,
                    artifacts.canonical_cache_schema_version,
                    artifacts.embedding_dim,
                    artifacts.image_size,
                    artifacts.input_layout,
                    artifacts.input_color,
                    json.dumps(artifacts.input_mean),
                    json.dumps(artifacts.input_std),
                    json.dumps(artifacts.yolo_active_providers),
                    json.dumps(artifacts.skill_active_providers),
                    json.dumps(asdict(config), sort_keys=True),
                    datetime.now(timezone.utc).isoformat(),
                    0,
                    0,
                    "[]",
                    0,
                ],
            )
        except BaseException:
            self.abort()
            raise

    def append_frame(
        self,
        *,
        frame_index: int,
        video_time_ms: int,
        detections: Sequence[RaidSkillFrameDetection],
        frame_brightness: float = 0.0,
        brightness_state: str = "normal",
        brightness_darkened_triggered: bool = False,
        brightness_recovery_triggered: bool = False,
    ) -> None:
        self._require_open()
        self._pending_frame_rows.append(
            [
                int(frame_index),
                int(video_time_ms),
                float(frame_brightness),
                brightness_state,
                bool(brightness_darkened_triggered),
                bool(brightness_recovery_triggered),
            ]
        )
        for detection in detections:
            embedding = _validated_embedding(
                detection.embedding,
                self.artifacts.embedding_dim,
            )
            result = detection.result
            self._pending_detection_rows.append(
                [
                    int(frame_index),
                    int(video_time_ms),
                    result.detection_index,
                    *detection.roi_xyxy,
                    *result.box_xyxy,
                    result.yolo_confidence,
                    result.class_id,
                    result.class_name,
                    embedding,
                    result.empty_probability,
                    result.empty_flag,
                    result.skill_card_id,
                    result.character_id,
                    result.similarity,
                    result.similarity_margin,
                    json.dumps(detection.top_matches, ensure_ascii=False),
                    result.selected,
                    result.x_slot,
                    result.rejection_reason,
                    result.raised_flag,
                    result.raised_offset_ratio,
                    result.native_state, list(result.state_probabilities), result.copy_probability, result.copy_flag,
                ]
            )
        self._detection_count += len(detections)
        if len(self._pending_frame_rows) >= self._flush_frame_interval:
            self._flush_pending_rows()

    def _flush_pending_rows(self) -> None:
        """Write buffered frame/detection rows in a single transaction."""
        if not self._pending_frame_rows and not self._pending_detection_rows:
            return
        connection = self._require_open()
        connection.execute("BEGIN TRANSACTION")
        try:
            if self._pending_frame_rows:
                connection.executemany(
                    "INSERT INTO raid_frames VALUES (?, ?, ?, ?, ?, ?)",
                    self._pending_frame_rows,
                )
            if self._pending_detection_rows:
                connection.executemany(
                    """
                    INSERT INTO skill_detections VALUES (
                        ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                    )
                    """,
                    self._pending_detection_rows,
                )
            connection.execute("COMMIT")
        except BaseException:
            connection.execute("ROLLBACK")
            raise
        self._pending_frame_rows.clear()
        self._pending_detection_rows.clear()

    def apply_selection(self, summary: RaidSkillSelectionSummary) -> None:
        self._flush_pending_rows()
        connection = self._require_open()
        if summary.records:
            connection.executemany(
                """
                UPDATE skill_detections
                SET selected = ?, x_slot = ?, rejection_reason = ?,
                    raised_flag = ?, raised_offset_ratio = ?
                WHERE frame_index = ? AND detection_index = ?
                """,
                [
                    [
                        record.selected,
                        record.x_slot,
                        record.rejection_reason,
                        record.raised_flag,
                        record.raised_offset_ratio,
                        record.frame_index,
                        record.detection_index,
                    ]
                    for record in summary.records
                ],
            )
        connection.execute(
            """
            UPDATE run_metadata
            SET selected_detection_count = ?, selected_x_centers_json = ?
            """,
            [
                summary.selected_detection_count,
                json.dumps(summary.slot_centers),
            ],
        )

    def apply_brightness_periods(self, session: SessionSummary | None) -> None:
        self._flush_pending_rows()
        if session is None:
            return
        rows = []
        for segment in session.team_segments:
            for period in segment.brightness_periods or []:
                rows.append(
                    [
                        segment.segment_index,
                        period.period_index,
                        period.started_at_frame_index,
                        period.started_at_video_time_ms,
                        period.ended_at_frame_index,
                        period.ended_at_video_time_ms,
                        period.dark_started_at_frame_index,
                        period.dark_started_at_video_time_ms,
                        period.recovered_at_frame_index,
                        period.recovered_at_video_time_ms,
                        period.completed,
                        period.raised_x_slot,
                        period.raised_skill_card_id,
                        json.dumps(
                            [asdict(run) for run in period.identity_runs],
                            ensure_ascii=False,
                        ),
                    ]
                )
        if rows:
            self._require_open().executemany(
                """
                INSERT INTO brightness_periods VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                )
                """,
                rows,
            )
        self._brightness_period_count = len(rows)
        self._require_open().execute(
            "UPDATE run_metadata SET brightness_period_count = ?",
            [self._brightness_period_count],
        )

    def finalize(self) -> Path:
        self._flush_pending_rows()
        connection = self._require_open()
        connection.execute(
            "UPDATE run_metadata SET detection_count = ?",
            [self._detection_count],
        )
        connection.close()
        self._connection = None
        os.replace(self.temp_path, self.output_path)
        return self.output_path

    def abort(self) -> None:
        if self._connection is not None:
            try:
                self._connection.close()
            finally:
                self._connection = None
        if hasattr(self, "temp_path") and self.temp_path.exists():
            self.temp_path.unlink()

    def _require_open(self) -> Any:
        if self._connection is None:
            raise RuntimeError("Raid skill embedding store is closed")
        return self._connection

    def _create_schema(self) -> None:
        connection = self._require_open()
        embedding_dim = self.artifacts.embedding_dim
        if embedding_dim <= 0:
            raise ValueError("Raid skill embedding dimension must be positive")
        connection.execute(
            """
            CREATE TABLE run_metadata (
                schema_version INTEGER NOT NULL,
                source_video_path VARCHAR NOT NULL,
                analysis_fps INTEGER NOT NULL,
                yolo_model_sha256 VARCHAR NOT NULL,
                skill_model_sha256 VARCHAR NOT NULL,
                canonical_source_sha256 VARCHAR NOT NULL,
                canonical_cache_schema_version INTEGER NOT NULL,
                embedding_dim INTEGER NOT NULL,
                image_size INTEGER NOT NULL,
                input_layout VARCHAR NOT NULL,
                input_color VARCHAR NOT NULL,
                input_mean_json VARCHAR NOT NULL,
                input_std_json VARCHAR NOT NULL,
                yolo_active_providers_json VARCHAR NOT NULL,
                skill_active_providers_json VARCHAR NOT NULL,
                raid_skill_config_json VARCHAR NOT NULL,
                created_at VARCHAR NOT NULL,
                detection_count BIGINT NOT NULL,
                selected_detection_count BIGINT NOT NULL,
                selected_x_centers_json VARCHAR NOT NULL,
                brightness_period_count BIGINT NOT NULL
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE raid_frames (
                frame_index BIGINT PRIMARY KEY,
                video_time_ms BIGINT NOT NULL,
                frame_brightness FLOAT NOT NULL,
                brightness_state VARCHAR NOT NULL,
                brightness_darkened_triggered BOOLEAN NOT NULL,
                brightness_recovery_triggered BOOLEAN NOT NULL
            )
            """
        )
        connection.execute(
            f"""
            CREATE TABLE skill_detections (
                frame_index BIGINT NOT NULL,
                video_time_ms BIGINT NOT NULL,
                detection_index INTEGER NOT NULL,
                roi_left INTEGER NOT NULL,
                roi_top INTEGER NOT NULL,
                roi_right INTEGER NOT NULL,
                roi_bottom INTEGER NOT NULL,
                box_x1 FLOAT NOT NULL,
                box_y1 FLOAT NOT NULL,
                box_x2 FLOAT NOT NULL,
                box_y2 FLOAT NOT NULL,
                yolo_confidence FLOAT NOT NULL,
                class_id INTEGER NOT NULL,
                class_name VARCHAR NOT NULL,
                embedding FLOAT[{embedding_dim}] NOT NULL,
                empty_probability FLOAT NOT NULL,
                empty_flag BOOLEAN NOT NULL,
                skill_card_id VARCHAR,
                character_id VARCHAR,
                similarity FLOAT,
                similarity_margin FLOAT,
                top_matches_json VARCHAR NOT NULL,
                selected BOOLEAN NOT NULL,
                x_slot INTEGER,
                rejection_reason VARCHAR,
                raised_flag BOOLEAN NOT NULL,
                raised_offset_ratio FLOAT,
                native_state VARCHAR NOT NULL, state_probabilities FLOAT[5] NOT NULL,
                copy_probability FLOAT NOT NULL, copy_flag BOOLEAN NOT NULL,
                PRIMARY KEY (frame_index, detection_index)
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE brightness_periods (
                segment_index INTEGER NOT NULL,
                period_index INTEGER NOT NULL,
                started_at_frame_index BIGINT NOT NULL,
                started_at_video_time_ms BIGINT NOT NULL,
                ended_at_frame_index BIGINT NOT NULL,
                ended_at_video_time_ms BIGINT NOT NULL,
                dark_started_at_frame_index BIGINT,
                dark_started_at_video_time_ms BIGINT,
                recovered_at_frame_index BIGINT,
                recovered_at_video_time_ms BIGINT,
                completed BOOLEAN NOT NULL,
                raised_x_slot INTEGER,
                raised_skill_card_id VARCHAR,
                identity_runs_json VARCHAR NOT NULL,
                PRIMARY KEY (segment_index, period_index)
            )
            """
        )


def _validated_embedding(value: Any, expected_dim: int) -> list[float]:
    import numpy as np

    embedding = np.asarray(value, dtype=np.float32).reshape(-1)
    if embedding.shape != (expected_dim,):
        raise ValueError(
            f"Raid skill embedding dimension mismatch: {embedding.shape} != {(expected_dim,)}"
        )
    if not np.isfinite(embedding).all():
        raise ValueError("Raid skill embedding contains non-finite values")
    norm = float(np.linalg.norm(embedding))
    if not math.isclose(norm, 1.0, rel_tol=1e-4, abs_tol=1e-5):
        raise ValueError(f"Raid skill embedding must be normalized, got norm={norm}")
    return [float(item) for item in embedding]


__all__ = [
    "RAID_SKILL_STORE_SCHEMA_VERSION",
    "RaidSkillEmbeddingStore",
]
