from __future__ import annotations

from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import shutil
from uuid import uuid4

from .analysis_reader import load_video_analysis
from .phase_normalization import RaidNormalizationConfig, aggregate_observations
from .raid_boss_catalog import resolve_raid_boss
from .raid_timer_normalization import TimerResolutionRecord, resolve_raid_timers


NORMALIZED_ANALYSIS_SCHEMA_VERSION = 9


def normalize_analysis_database(path: str | Path, *, raid_boss: str) -> Path:
    artifact = Path(path).expanduser().resolve()
    boss = resolve_raid_boss(raid_boss)
    import duckdb

    connection = duckdb.connect(str(artifact))
    try:
        version = int(connection.execute("SELECT schema_version FROM analysis_run").fetchone()[0])
        if version not in {8, NORMALIZED_ANALYSIS_SCHEMA_VERSION}:
            raise ValueError(
                f"Analysis normalization requires schema 8 or 9, found {version}"
            )
        _ensure_v9_schema(connection, from_version=version)
        connection.execute(
            """
            UPDATE analysis_run
            SET schema_version = ?, raid_boss = ?, raid_timer_max_ms = ?,
                raid_normalization_config_json = ?
            """,
            [
                NORMALIZED_ANALYSIS_SCHEMA_VERSION,
                boss.label,
                boss.timer_max_ms,
                json.dumps(asdict(RaidNormalizationConfig(timer_max_ms=boss.timer_max_ms)), sort_keys=True),
            ],
        )
        connection.close()
        connection = None

        loaded = load_video_analysis(artifact, use_normalized=False)
        config = RaidNormalizationConfig(timer_max_ms=boss.timer_max_ms)
        timer_result = resolve_raid_timers(
            loaded.observations,
            timer_max_ms=config.timer_max_ms,
            reset_min_increase_ms=config.team_timer_reset_ms,
            reset_confirmation_ticks=config.timer_reset_confirmation_ticks,
            reset_start_tolerance_ms=config.timer_reset_start_tolerance_ms,
            countdown_jitter_ms=config.timer_countdown_jitter_ms,
            max_countdown_rate=config.timer_max_countdown_rate,
            repair_max_edits=config.timer_repair_max_edits,
        )
        summaries = aggregate_observations(
            timer_result.observations, normalization_config=config
        )
        assignments: dict[int, tuple[int, int, str]] = {}
        for summary in summaries:
            for team in summary.teams:
                for tick in team.raid_timeline:
                    assignments[tick.frame_index] = (
                        summary.attempt_index,
                        team.segment_index,
                        team.transition_from_previous,
                    )
        records = tuple(
            replace(
                record,
                attempt_index=assignments.get(record.frame_index, (None, None, ""))[0],
                team_index=assignments.get(record.frame_index, (None, None, ""))[1],
            )
            for record in timer_result.records
        )

        connection = duckdb.connect(str(artifact))
        connection.execute("BEGIN")
        try:
            connection.execute("DELETE FROM raid_timer_resolutions")
            connection.execute("DELETE FROM raid_team_segments")
            _insert_timer_records(connection, records)
            _insert_team_segments(connection, summaries)
            # Thumbnail evidence is immutable and lives in independent tables.
            # Its ordinal link is derived from the normalized segment set, so
            # recreate it whenever normalization recreates segment rows.
            tables = {row[0] for row in connection.execute("SHOW TABLES").fetchall()}
            if "thumbnail_analysis" in tables:
                from .thumbnail_analysis_store import refresh_thumbnail_team_assignments

                refresh_thumbnail_team_assignments(connection)
            connection.execute("COMMIT")
        except BaseException:
            connection.execute("ROLLBACK")
            raise
    finally:
        if connection is not None:
            connection.close()
    return artifact


def upgrade_analysis_artifact(
    input_path: str | Path,
    output_path: str | Path,
    *,
    raid_boss: str,
) -> Path:
    source = Path(input_path).expanduser().resolve()
    output = Path(output_path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"Analysis artifact was not found: {source}")
    if output.exists():
        raise FileExistsError(f"Output analysis artifact already exists: {output}")
    if source == output:
        raise ValueError("Analysis upgrade input and output paths must differ")
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.parent / f".{output.name}.{uuid4().hex}.tmp"
    try:
        shutil.copy2(source, temp)
        normalize_analysis_database(temp, raid_boss=raid_boss)
        os.replace(temp, output)
    finally:
        temp.unlink(missing_ok=True)
    return output


def _ensure_v9_schema(connection, *, from_version: int) -> None:
    columns = {row[0] for row in connection.execute("DESCRIBE analysis_run").fetchall()}
    for name, data_type in (
        ("raid_boss", "VARCHAR"),
        ("raid_timer_max_ms", "BIGINT"),
        ("raid_normalization_config_json", "VARCHAR"),
    ):
        if name not in columns:
            connection.execute(f"ALTER TABLE analysis_run ADD COLUMN {name} {data_type}")
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS raid_timer_resolutions (
            frame_index BIGINT PRIMARY KEY REFERENCES frame_events(frame_index),
            video_time_ms BIGINT NOT NULL,
            attempt_index INTEGER,
            team_index INTEGER,
            raw_ocr_text VARCHAR,
            raw_ocr_confidence DOUBLE,
            raw_token_text VARCHAR,
            raw_timer_ms BIGINT,
            candidate_source VARCHAR NOT NULL,
            validation_status VARCHAR NOT NULL,
            resolved_timer_text VARCHAR,
            resolved_timer_ms BIGINT,
            resolution_method VARCHAR NOT NULL,
            anchor_before_frame_index BIGINT,
            anchor_after_frame_index BIGINT,
            reset_status VARCHAR NOT NULL
        )
        """
    )
    timer_columns = {
        row[0] for row in connection.execute("DESCRIBE raid_timer_resolutions").fetchall()
    }
    if "raw_ocr_confidence" not in timer_columns:
        connection.execute(
            "ALTER TABLE raid_timer_resolutions ADD COLUMN raw_ocr_confidence DOUBLE"
        )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS raid_team_segments (
            attempt_index INTEGER NOT NULL,
            team_index INTEGER NOT NULL,
            started_frame_index BIGINT NOT NULL,
            ended_frame_index BIGINT NOT NULL,
            started_video_time_ms BIGINT NOT NULL,
            ended_video_time_ms BIGINT NOT NULL,
            result_frame_index BIGINT,
            result_video_time_ms BIGINT,
            result_outcome VARCHAR,
            result_battle_time_ms BIGINT,
            transition_kind VARCHAR NOT NULL,
            boundary_evidence_json VARCHAR NOT NULL,
            roster_json VARCHAR NOT NULL,
            warnings_json VARCHAR NOT NULL,
            PRIMARY KEY(attempt_index, team_index)
        )
        """
    )


def _insert_timer_records(connection, records: tuple[TimerResolutionRecord, ...]) -> None:
    if not records:
        return
    connection.executemany(
        """INSERT INTO raid_timer_resolutions (
            frame_index, video_time_ms, attempt_index, team_index,
            raw_ocr_text, raw_ocr_confidence, raw_token_text, raw_timer_ms,
            candidate_source, validation_status, resolved_timer_text,
            resolved_timer_ms, resolution_method, anchor_before_frame_index,
            anchor_after_frame_index, reset_status
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        [
            [
                record.frame_index,
                record.video_time_ms,
                record.attempt_index,
                record.team_index,
                record.raw_ocr_text,
                record.raw_ocr_confidence,
                record.raw_token_text,
                record.raw_timer_ms,
                record.candidate_source,
                record.validation_status,
                record.resolved_timer_text,
                record.resolved_timer_ms,
                record.resolution_method,
                record.anchor_before_frame_index,
                record.anchor_after_frame_index,
                record.reset_status,
            ]
            for record in records
        ],
    )


def _insert_team_segments(connection, summaries) -> None:
    rows = []
    for summary in summaries:
        for team in summary.teams:
            students = [asdict(student) for student in (team.students or [])]
            rows.append(
                [
                    summary.attempt_index,
                    team.segment_index,
                    team.started_at_frame_index,
                    team.ended_at_frame_index,
                    team.started_at_video_time_ms,
                    team.ended_at_video_time_ms,
                    team.result_frame_index,
                    team.result_video_time_ms,
                    team.result_outcome,
                    team.result_battle_time_ms,
                    team.transition_from_previous,
                    json.dumps(
                        {"kind": team.transition_from_previous}, sort_keys=True
                    ),
                    json.dumps(students, ensure_ascii=False, sort_keys=True),
                    json.dumps(team.warnings or [], ensure_ascii=False),
                ]
            )
    if rows:
        connection.executemany(
            "INSERT INTO raid_team_segments VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            rows,
        )


__all__ = [
    "NORMALIZED_ANALYSIS_SCHEMA_VERSION",
    "normalize_analysis_database",
    "upgrade_analysis_artifact",
]
