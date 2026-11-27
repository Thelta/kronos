"""Stable Plana-stats season DuckDB builder."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Iterable

from .analysis_reader import aggregate_video_attempts, load_video_analysis
from .session_aggregator import SessionSummary
from .skill_card_use_inference import (
    SkillCardUse,
    SkillCardUseInferenceConfig,
    infer_video_skill_card_uses,
)


SEASON_DATABASE_SCHEMA_VERSION = 2


@dataclass(frozen=True)
class SeasonVideoInput:
    youtube_video_id: str
    analysis_path: Path | str
    # Where the video is hosted (`videos.source` and the per-source release
    # folders). `--youtube-analysis` is the only input flag, so "youtube".
    source: str = "youtube"


@dataclass(frozen=True)
class SeasonBuildResult:
    output_path: Path
    imported_video_ids: tuple[str, ...]
    skipped_video_ids: tuple[str, ...]
    attempt_count: int
    skill_card_use_count: int


def build_season_database(
    season: str,
    videos: Iterable[SeasonVideoInput],
    *,
    output_path: Path | str | None = None,
    skill_use_config: SkillCardUseInferenceConfig | None = None,
    review_store: Path | str | None = None,
    student_join=None,
    progress=None,
    discovery_path: Path | str | None = None,
    calendar_season=None,
) -> SeasonBuildResult:
    """Import new analysis artifacts atomically (for a new database).

    A reviewed export (``review_store``) needs ``calendar_season``, the plana
    calendar entry for ``season`` (``season_calendar.lookup_season``). Its
    default output is ``outputs/plana-stats/<REGION>/<DATE>/season.duckdb``.
    """
    normalized_season = _validate_season(season)
    if review_store is not None:
        if calendar_season is None:
            raise ValueError("a reviewed season export needs the season's plana calendar entry")
        if normalized_season not in (calendar_season.label, calendar_season.key):
            raise ValueError(f"season {season!r} is not {calendar_season.label} ({calendar_season.key})")
    default_output = (
        Path("outputs") / "plana-stats" / calendar_season.region / calendar_season.date / "season.duckdb"
        if review_store is not None else
        Path("outputs") / "plana-stats" / f"{normalized_season}.duckdb"
    )
    output = Path(output_path or default_output).expanduser().resolve()
    inputs = tuple(videos)
    effective_skill_use_config = skill_use_config or SkillCardUseInferenceConfig()
    video_ids = [item.youtube_video_id for item in inputs]
    if len(set(video_ids)) != len(video_ids):
        raise ValueError("Each supplied season video must have a unique YouTube video ID")

    if review_store is not None:
        if student_join is None:
            raise ValueError("student_join is required for a reviewed season export")
        protected = [Path(review_store), *(Path(item.analysis_path) for item in inputs)]
        conflict = next((path for path in protected if _same_path(output, path)), None)
        if conflict is not None:
            raise ValueError(
                f"reviewed season output must not overwrite an input database: {conflict}"
            )
        available_inputs = []
        missing_inputs: dict[str, str] = {}
        for item in sorted(inputs, key=lambda item: item.youtube_video_id):  # team ids are numbered in this order
            path = Path(item.analysis_path).expanduser().resolve()
            if path.is_file():
                available_inputs.append(item)
            else:
                missing_inputs[item.youtube_video_id] = str(path)
        prepared = _iter_prepared_inputs(available_inputs, effective_skill_use_config, infer_uses=False, progress=progress)
        from .reviewed_export import build_reviewed_season_database
        imported, attempts, uses = build_reviewed_season_database(
            calendar_season, prepared, output_path=output,
            review_store=review_store, student_join=student_join,
            skill_use_config=effective_skill_use_config,
            missing_inputs=missing_inputs, progress=progress, total_inputs=len(available_inputs), discovery_path=discovery_path,
        )
        return SeasonBuildResult(
            output_path=output, imported_video_ids=imported, skipped_video_ids=(),
            attempt_count=attempts, skill_card_use_count=uses,
        )

    import duckdb

    existing = output.exists()
    if existing:
        connection = duckdb.connect(str(output))
        try:
            _validate_existing_database(connection, normalized_season, effective_skill_use_config)
            existing_ids = {row[0] for row in connection.execute("SELECT youtube_video_id FROM videos").fetchall()}
            new_inputs = [item for item in inputs if item.youtube_video_id not in existing_ids]
            skipped = tuple(item.youtube_video_id for item in inputs if item.youtube_video_id in existing_ids)
            prepared = _prepare_inputs(new_inputs, effective_skill_use_config)
            if prepared:
                _validate_prepared_bosses(prepared)
                _validate_existing_boss(connection, prepared[0][1])
            connection.execute("BEGIN")
            try:
                for item, loaded, summaries, uses, digest in prepared:
                    _insert_video(connection, normalized_season, item, loaded, summaries, uses, digest)
                connection.execute("COMMIT")
            except Exception:
                connection.execute("ROLLBACK")
                raise
        finally:
            connection.close()
    else:
        output.parent.mkdir(parents=True, exist_ok=True)
        prepared = _prepare_inputs(inputs, effective_skill_use_config)
        boss, timer_max_ms = _validate_prepared_bosses(prepared)
        temp_name: str | None = None
        try:
            with tempfile.NamedTemporaryFile(dir=output.parent, suffix=".duckdb", delete=False) as handle:
                temp_name = handle.name
            # DuckDB creates its database itself; an existing zero-byte file is
            # deliberately rejected as corrupt.
            Path(temp_name).unlink()
            connection = duckdb.connect(temp_name)
            try:
                _create_schema(
                    connection, normalized_season, effective_skill_use_config,
                    raid_boss=boss, raid_timer_max_ms=timer_max_ms,
                )
                connection.execute("BEGIN")
                for item, loaded, summaries, uses, digest in prepared:
                    _insert_video(connection, normalized_season, item, loaded, summaries, uses, digest)
                connection.execute("COMMIT")
            finally:
                connection.close()
            os.replace(temp_name, output)
            temp_name = None
            skipped = ()
        finally:
            if temp_name is not None:
                Path(temp_name).unlink(missing_ok=True)
    return SeasonBuildResult(
        output_path=output,
        imported_video_ids=tuple(item.youtube_video_id for item, *_ in prepared),
        skipped_video_ids=skipped,
        attempt_count=sum(len(summaries) for _, _, summaries, _, _ in prepared),
        skill_card_use_count=sum(len(uses) for _, _, _, uses, _ in prepared),
    )


def _prepare_inputs(
    inputs: Iterable[SeasonVideoInput], config: SkillCardUseInferenceConfig,
    *, infer_uses: bool = True, progress=None,
):
    return list(_iter_prepared_inputs(inputs, config, infer_uses=infer_uses, progress=progress))


def _iter_prepared_inputs(inputs, config, *, infer_uses=True, progress=None):
    inputs = tuple(inputs)
    for index, item in enumerate(inputs, 1):
        if progress:
            progress(f"Reading and normalizing video {index}/{len(inputs)}: {item.youtube_video_id}")
        if not item.youtube_video_id.strip():
            raise ValueError("YouTube video ID must not be empty")
        path = Path(item.analysis_path).expanduser().resolve()
        loaded = load_video_analysis(path)  # validates schema before any write
        if loaded.schema_version != 12 or loaded.raid_boss is None or loaded.raid_timer_max_ms is None:
            raise ValueError(
                f"Season schema v2 requires native-state normalized analysis schema v12 with raid-boss metadata; regenerate old analysis: {path}"
            )
        summaries = aggregate_video_attempts(path, loaded=loaded)
        uses = (
            infer_video_skill_card_uses(path, config=config, cost_policy="legacy_badge")
            if infer_uses else ()
        )
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        yield item, loaded, summaries, uses, digest


def _validate_prepared_bosses(prepared) -> tuple[str, int]:
    if not prepared:
        raise ValueError("A new season database requires at least one normalized analysis artifact")
    identities = {(item[1].raid_boss, item[1].raid_timer_max_ms) for item in prepared}
    if len(identities) != 1:
        raise ValueError("All analysis artifacts in one season database must use the same raid boss and timer limit")
    boss, timer_max_ms = next(iter(identities))
    return str(boss), int(timer_max_ms)


def _validate_season(season: str) -> str:
    normalized = season.strip().upper()
    if not normalized:
        raise ValueError("Season must not be empty")
    return normalized


def _create_schema(
    connection, season: str, config: SkillCardUseInferenceConfig,
    *, raid_boss: str, raid_timer_max_ms: int,
) -> None:
    connection.execute("""
        CREATE TABLE season_metadata (
          season VARCHAR PRIMARY KEY, schema_version INTEGER NOT NULL,
          created_at TIMESTAMP NOT NULL,
          updated_at TIMESTAMP NOT NULL,
          raid_boss VARCHAR NOT NULL,
          raid_timer_max_ms BIGINT NOT NULL,
          skill_use_inference_config_json VARCHAR NOT NULL
        );
        CREATE TABLE videos (
          youtube_video_id VARCHAR PRIMARY KEY,
          source_video_path VARCHAR NOT NULL, analysis_path VARCHAR NOT NULL,
          analysis_sha256 VARCHAR NOT NULL, analysis_schema_version INTEGER NOT NULL,
          analysis_fps INTEGER NOT NULL, imported_at TIMESTAMP NOT NULL
        );
        CREATE TABLE attempts (
          youtube_video_id VARCHAR NOT NULL, attempt_index INTEGER NOT NULL,
          status VARCHAR NOT NULL, outcome VARCHAR, started_frame_index BIGINT, ended_frame_index BIGINT,
          started_video_time_ms BIGINT, ended_video_time_ms BIGINT, ranking_point BIGINT,
          result_frame_index BIGINT, result_video_time_ms BIGINT,
          final_result_battle_time_ms BIGINT, total_known_team_battle_time_ms BIGINT,
          entry_hp BIGINT, exit_hp BIGINT, total_damage BIGINT, completion_inferred BOOLEAN NOT NULL,
          warnings_json VARCHAR NOT NULL, PRIMARY KEY(youtube_video_id, attempt_index)
        );
        CREATE TABLE teams (
          youtube_video_id VARCHAR NOT NULL, attempt_index INTEGER NOT NULL, team_index INTEGER NOT NULL,
          started_frame_index BIGINT, ended_frame_index BIGINT, started_video_time_ms BIGINT, ended_video_time_ms BIGINT,
          result_frame_index BIGINT, result_video_time_ms BIGINT,
          result_outcome VARCHAR, result_battle_time_ms BIGINT, entry_hp BIGINT, exit_hp BIGINT,
          total_hp BIGINT, damage BIGINT, transition_kind VARCHAR NOT NULL, warnings_json VARCHAR NOT NULL,
          PRIMARY KEY(youtube_video_id, attempt_index, team_index)
        );
        CREATE TABLE team_members (
          youtube_video_id VARCHAR NOT NULL, attempt_index INTEGER NOT NULL, team_index INTEGER NOT NULL,
          slot_index INTEGER NOT NULL, raw_name VARCHAR, canonical_name VARCHAR, level VARCHAR,
          star_yellow VARCHAR, star_blue VARCHAR,
          PRIMARY KEY(youtube_video_id, attempt_index, team_index, slot_index)
        );
        CREATE TABLE raid_phases (
          youtube_video_id VARCHAR NOT NULL, attempt_index INTEGER NOT NULL, phase_index INTEGER NOT NULL,
          canonical_total_hp BIGINT, started_frame_index BIGINT, ended_frame_index BIGINT,
          started_video_time_ms BIGINT, ended_video_time_ms BIGINT,
          entry_hp BIGINT, exit_hp BIGINT, damage BIGINT, completion_inferred BOOLEAN NOT NULL,
          evidence_status VARCHAR, PRIMARY KEY(youtube_video_id, attempt_index, phase_index)
        );
        CREATE TABLE timeline_ticks (
          youtube_video_id VARCHAR NOT NULL, attempt_index INTEGER NOT NULL,
          team_index INTEGER NOT NULL, phase_index INTEGER, frame_index BIGINT NOT NULL, video_time_ms BIGINT,
          timer_text VARCHAR, timer_ms BIGINT, raw_remaining_hp BIGINT, raw_total_hp BIGINT,
          normalized_remaining_hp BIGINT, canonical_total_hp BIGINT, cost INTEGER,
          team_damage BIGINT, attempt_damage BIGINT, hp_evidence_status VARCHAR,
          PRIMARY KEY(youtube_video_id, attempt_index, team_index, frame_index)
        );
        CREATE TABLE skill_card_uses (
          youtube_video_id VARCHAR NOT NULL, attempt_index INTEGER NOT NULL,
          team_index INTEGER NOT NULL, frame_index BIGINT NOT NULL, video_time_ms BIGINT NOT NULL,
          raid_timer_text VARCHAR, raid_timer_ms BIGINT,
          x_slot INTEGER, skill_card_id VARCHAR, character_id VARCHAR,
          cost_before INTEGER, cost_after INTEGER, inferred_use_cost INTEGER,
          evidence_start_frame_index BIGINT, evidence_start_video_time_ms BIGINT,
          evidence_end_frame_index BIGINT, evidence_end_video_time_ms BIGINT,
          raised_evidence BOOLEAN NOT NULL, brightness_evidence BOOLEAN NOT NULL,
          cost_evidence BOOLEAN NOT NULL, evidence_status VARCHAR NOT NULL,
          PRIMARY KEY(youtube_video_id, attempt_index, team_index, frame_index, x_slot)
        );
    """)
    now = _now()
    connection.execute(
        "INSERT INTO season_metadata VALUES (?, ?, ?, ?, ?, ?, ?)",
        [season, SEASON_DATABASE_SCHEMA_VERSION, now, now, raid_boss,
         raid_timer_max_ms, _config_json(config)],
    )


def _validate_existing_database(
    connection, season: str, config: SkillCardUseInferenceConfig,
) -> None:
    try:
        row = connection.execute(
            "SELECT season, schema_version, skill_use_inference_config_json FROM season_metadata"
        ).fetchone()
    except Exception as exc:
        raise ValueError("Existing season database does not have the v2 season schema") from exc
    if row is None or row[0] != season:
        raise ValueError(f"Existing season database is for {row[0] if row else None!r}, not {season!r}")
    if row[1] != SEASON_DATABASE_SCHEMA_VERSION:
        raise ValueError(f"Existing season database uses unsupported schema version {row[1]!r}")
    if row[2] != _config_json(config):
        raise ValueError("Existing season database uses a different skill-use inference config")
    columns = connection.execute(
        "SELECT table_name, column_name FROM information_schema.columns WHERE table_schema = 'main'"
    ).fetchall()
    actual = {(str(table), str(column)) for table, column in columns}
    missing = [
        f"{table}.{column}"
        for table, expected in _REQUIRED_V2_COLUMNS.items()
        for column in expected
        if (table, column) not in actual
    ]
    if missing:
        raise ValueError(
            "Existing season database declares schema v2 but is missing required v2 columns: "
            + ", ".join(missing)
        )


def _validate_existing_boss(connection, loaded) -> None:
    row = connection.execute(
        "SELECT raid_boss, raid_timer_max_ms FROM season_metadata"
    ).fetchone()
    if row != (loaded.raid_boss, loaded.raid_timer_max_ms):
        raise ValueError(
            "Analysis artifact raid boss/timer limit does not match the existing season database"
        )


def _insert_video(
    connection, season: str, item: SeasonVideoInput, loaded,
    summaries: list[SessionSummary], uses: tuple[SkillCardUse, ...], digest: str,
) -> None:
    now = _now()
    connection.execute(
        "INSERT INTO videos VALUES (?, ?, ?, ?, ?, ?, ?)",
        [item.youtube_video_id, loaded.source_video_path, str(loaded.path), digest,
         loaded.schema_version, loaded.analysis_fps, now],
    )
    for summary in summaries:
        teams = summary.team_segments
        entry_hp = next((team.entry_hp for team in teams if team.entry_hp is not None), None)
        exit_hp = teams[-1].exit_hp if teams else None
        connection.execute(
            "INSERT INTO attempts VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [item.youtube_video_id, summary.attempt_index, summary.attempt_status,
             summary.result_outcome, summary.started_at_frame_index, summary.ended_at_frame_index,
             _validate_event_time(summary.started_at_video_time_ms), _validate_event_time(summary.ended_at_video_time_ms), summary.ranking_point,
             summary.result_frame_index, _validate_event_time(summary.result_video_time_ms),
             summary.result_battle_time_ms, summary.total_known_team_battle_time_ms,
             entry_hp, exit_hp, summary.session_final_damage, summary.completion_inferred,
             json.dumps(summary.warnings)],
        )
        for team in teams:
            connection.execute(
                "INSERT INTO teams VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [item.youtube_video_id, summary.attempt_index, team.segment_index,
                 team.started_at_frame_index, team.ended_at_frame_index, _validate_event_time(team.started_at_video_time_ms),
                 _validate_event_time(team.ended_at_video_time_ms), team.result_frame_index,
                 _validate_event_time(team.result_video_time_ms), team.result_outcome, team.result_battle_time_ms,
                 team.entry_hp, team.exit_hp, team.total_hp, team.damage,
                 team.transition_from_previous, json.dumps(team.warnings or [])],
            )
            for student in team.students or []:
                connection.execute(
                    "INSERT INTO team_members VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    [item.youtube_video_id, summary.attempt_index, team.segment_index,
                     student.slot_index, student.raw_name or student.name, student.name, student.level, student.star_yellow, student.star_blue],
                )
            for tick in team.raid_timeline:
                connection.execute(
                    "INSERT INTO timeline_ticks VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    [item.youtube_video_id, summary.attempt_index, team.segment_index,
                     tick.phase_index, tick.frame_index, _validate_event_time(tick.video_time_ms), tick.raid_timer_text,
                     tick.raid_timer_ms, tick.raw_boss_remaining_hp, tick.raw_boss_total_hp,
                     tick.boss_remaining_hp, tick.boss_total_hp_canonical, tick.cost,
                     tick.team_damage, tick.attempt_damage, tick.hp_evidence_status],
                )
        for phase in summary.raid_phases or []:
            connection.execute(
                "INSERT INTO raid_phases VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [item.youtube_video_id, summary.attempt_index, phase.phase_index,
                 phase.canonical_total_hp, phase.started_at_frame_index, phase.ended_at_frame_index,
                 _validate_event_time(phase.started_at_video_time_ms), _validate_event_time(phase.ended_at_video_time_ms),
                 phase.entry_hp, phase.exit_hp, phase.damage, phase.completion_inferred, phase.evidence_status],
            )
    for use in uses:
        connection.execute(
            """INSERT INTO skill_card_uses VALUES (
                ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
            )""",
            [
                item.youtube_video_id, use.attempt_index, use.team_index,
                use.frame_index, _validate_event_time(use.video_time_ms),
                use.raid_timer_text, use.raid_timer_ms, use.x_slot,
                use.skill_card_id, use.character_id, use.cost_before,
                use.cost_after, use.inferred_use_cost,
                use.evidence_start_frame_index,
                _validate_event_time(use.evidence_start_video_time_ms),
                use.evidence_end_frame_index,
                _validate_event_time(use.evidence_end_video_time_ms),
                use.raised_evidence, use.brightness_evidence, use.cost_evidence,
                use.evidence_status,
            ],
        )
    connection.execute(
        "UPDATE season_metadata SET updated_at = ? WHERE season = ?", [now, season]
    )


def _validate_event_time(time_ms: int | None) -> int | None:
    """Validate a direct full-YouTube-video timestamp for persistence."""
    if time_ms is None:
        return None
    if isinstance(time_ms, bool) or not isinstance(time_ms, int):
        raise ValueError("Persisted video_time_ms must be an integer")
    if time_ms < 0:
        raise ValueError("Persisted video_time_ms must not be negative")
    return time_ms


def _same_path(left: Path | str, right: Path | str) -> bool:
    """Resolve symlink/case aliases, and hardlinks when both paths exist."""
    left_path = Path(left).expanduser().resolve()
    right_path = Path(right).expanduser().resolve()
    if os.path.normcase(str(left_path)) == os.path.normcase(str(right_path)):
        return True
    if left_path.exists() and right_path.exists():
        try:
            return os.path.samefile(left_path, right_path)
        except OSError:
            return False
    return False


_REQUIRED_V2_COLUMNS: dict[str, frozenset[str]] = {
    "season_metadata": frozenset({"season", "schema_version", "created_at", "updated_at", "raid_boss", "raid_timer_max_ms", "skill_use_inference_config_json"}),
    "videos": frozenset({"youtube_video_id", "source_video_path", "analysis_path", "analysis_sha256", "analysis_schema_version", "analysis_fps", "imported_at"}),
    "attempts": frozenset({"youtube_video_id", "started_frame_index", "ended_frame_index", "started_video_time_ms", "ended_video_time_ms", "result_frame_index", "result_video_time_ms"}),
    "teams": frozenset({"youtube_video_id", "started_frame_index", "ended_frame_index", "started_video_time_ms", "ended_video_time_ms", "result_frame_index", "result_video_time_ms", "transition_kind"}),
    "team_members": frozenset({"youtube_video_id", "attempt_index", "team_index", "slot_index"}),
    "raid_phases": frozenset({"youtube_video_id", "started_frame_index", "ended_frame_index", "started_video_time_ms", "ended_video_time_ms"}),
    "timeline_ticks": frozenset({"youtube_video_id", "frame_index", "video_time_ms", "hp_evidence_status"}),
    "skill_card_uses": frozenset({"youtube_video_id", "attempt_index", "team_index", "frame_index", "video_time_ms", "raid_timer_text", "raid_timer_ms", "x_slot", "skill_card_id", "character_id", "cost_before", "cost_after", "inferred_use_cost", "evidence_start_frame_index", "evidence_start_video_time_ms", "evidence_end_frame_index", "evidence_end_video_time_ms", "raised_evidence", "brightness_evidence", "cost_evidence", "evidence_status"}),
}


def _config_json(config: SkillCardUseInferenceConfig) -> str:
    return json.dumps(config.to_dict(), sort_keys=True, separators=(",", ":"))


def _now() -> datetime:
    return datetime.now(timezone.utc)


__all__ = ["SEASON_DATABASE_SCHEMA_VERSION", "SeasonBuildResult", "SeasonVideoInput", "build_season_database"]
