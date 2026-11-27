"""Fresh, review-aware release snapshot builder.

This module is intentionally separate from the incremental schema-v2 builder:
human decisions can change, so a reviewed export is rebuilt atomically rather
than silently retaining rows imported before the latest verdict.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import replace
from datetime import datetime, timezone
import json
import itertools
import os
from functools import lru_cache
from pathlib import Path
import re
import tempfile
from typing import Any, Iterable

from .downstream import apply_cost_corrections
from .hp_continuity import assess_team_continuity
from .skill_card_use_inference import infer_video_skill_card_uses_detailed
from .stateful_cards import StatefulCardCatalog
from .roster_review.join import PORTRAIT_PREFIX, StudentJoin, load_join
from .roster_review.slots import SlotAssignment, assign_role_slots
from .roster_review.stars import STAR_STATES, decode as decode_star
from .roster_skill_recognition import reconcile_roster_skills

REVIEWED_SEASON_SCHEMA_VERSION = 6
# v5: one season_metadata row, videos without a season. Frozen baselines still use it.
V5_SCHEMA_VERSION = 5
# Same ENUM as the plana raid databases (shittim app/generatedb.py).
STUDENT_BUILD_VALUES = ("one", "two", "three", "four", "five", "UE30", "UE40", "UE50", "UE60")
STUDENT_BUILD_DDL = "CREATE TYPE student_build AS ENUM (" + ", ".join(f"'{v}'" for v in STUDENT_BUILD_VALUES) + ")"
# Yellow 1-5 are the base stars; blue 1-4 are the unique-weapon stars (UE30..UE60).
_BUILD_BY_STAR = {("yellow", count): name for count, name in enumerate(STUDENT_BUILD_VALUES[:5], 1)} | {
    ("blue", count): name for count, name in enumerate(STUDENT_BUILD_VALUES[5:], 1)}
STAR_CODE_BUILD = {state.code: _BUILD_BY_STAR[(state.color, state.count)] for state in STAR_STATES}
# Where a video is hosted. Every input is a YouTube analysis today; extending the
# ENUM (e.g. 'bilibili') needs a rebuild of `videos`, since DuckDB cannot ALTER a type.
VIDEO_SOURCE_YOUTUBE = "youtube"
VIDEO_SOURCE_VALUES = (VIDEO_SOURCE_YOUTUBE,)
VIDEO_SOURCE_DDL = "CREATE TYPE video_source AS ENUM (" + ", ".join(f"'{v}'" for v in VIDEO_SOURCE_VALUES) + ")"
# One row per season in the database; videos point at it by the small
# `season_id`, so the season's strings are stored once. `season` is
# `<REGION>/<DATE>` from plana's raid calendar (e.g. JP/20260902), `label` the
# calendar's season (S91). season_id is assigned when a season is published
# (a build holds one season, id 1).
SEASONS_DDL = """
      CREATE TABLE seasons (
        season_id USMALLINT PRIMARY KEY, season VARCHAR NOT NULL UNIQUE,
        label VARCHAR NOT NULL, boss VARCHAR NOT NULL, schema_version INTEGER NOT NULL,
        created_at TIMESTAMP NOT NULL, exported_at TIMESTAMP NOT NULL,
        battle_timer_max_ms BIGINT NOT NULL, review_schema_version INTEGER NOT NULL
      )"""
SEASONS_COLUMNS = ("season_id", "season", "label", "boss", "schema_version", "created_at", "exported_at",
                   "battle_timer_max_ms", "review_schema_version")
VIDEOS_DDL = """
      CREATE TABLE videos (
        video_id VARCHAR PRIMARY KEY, source video_source NOT NULL,
        season_id USMALLINT NOT NULL REFERENCES seasons (season_id),
        channel_id VARCHAR, channel_name VARCHAR,
        description VARCHAR, score BIGINT, title VARCHAR
      )"""
# The v5 tables, which migrate_release_to_v5 still produces.
V5_SEASON_METADATA_DDL = """
      CREATE TABLE season_metadata (
        season VARCHAR PRIMARY KEY, boss VARCHAR NOT NULL, schema_version INTEGER NOT NULL,
        created_at TIMESTAMP NOT NULL, exported_at TIMESTAMP NOT NULL,
        battle_timer_max_ms BIGINT NOT NULL,
        review_schema_version INTEGER NOT NULL, correction_policy_version VARCHAR NOT NULL,
        skill_use_inference_config_json VARCHAR NOT NULL
      )"""
V5_VIDEOS_DDL = """
      CREATE TABLE videos (
        video_id VARCHAR PRIMARY KEY, source video_source NOT NULL,
        channel_id VARCHAR, channel_name VARCHAR,
        description VARCHAR, score BIGINT, title VARCHAR
      )"""
TEAMS_DDL = """
      CREATE TABLE teams (
        team_id UINTEGER PRIMARY KEY, video_id VARCHAR NOT NULL,
        start_frame BIGINT NOT NULL, end_frame BIGINT NOT NULL,
        start_video_time_ms BIGINT, end_video_time_ms BIGINT,
        sequence_id VARCHAR NOT NULL, sequence_order INTEGER NOT NULL,
        attempt_type VARCHAR NOT NULL, outcome VARCHAR, battle_time_ms BIGINT,
        entry_hp BIGINT, exit_hp BIGINT, total_hp BIGINT, damage BIGINT
      )"""
# Exactly the plana `students` columns (sid, level, slot, build, assist,
# mulligan), with team_id in place of runid. Role is implied by the slot (0-3
# strikers, 4-5 specials); slot provenance stays in the review store
# (`truth_member.slot_source`). `assist` and `mulligan` have no source yet and
# are NULL (unknown) -- never false/0, which would claim "not an assist" / "not
# mulliganed". When known, `mulligan` follows plana: 0 = kept, n = n-th mulligan.
TEAM_MEMBERS_DDL = """
      CREATE TABLE team_members (
        team_id UINTEGER NOT NULL, slot UTINYINT NOT NULL, sid INTEGER NOT NULL,
        level UTINYINT, build student_build, assist BOOLEAN, mulligan UTINYINT,
        PRIMARY KEY (team_id, slot)
      )"""

# Skill-card uses are not a table: one Parquet file per video,
# `skill_card_uses/<source>/<video_id>.parquet` beside season.duckdb (like
# `timelines/` and `skill-inference/`). Video ids are only unique per source.
SKILL_CARD_USES_DIR = "skill_card_uses"
TIMELINES_DIR = "timelines"
SKILL_INFERENCE_DIR = "skill-inference"
_SAFE_PATH_PART = re.compile(r"[A-Za-z0-9_-]+")


def release_video_path(folder: Path | str, source: str, video_id: str, suffix: str) -> Path:
    """``<folder>/<source>/<video_id><suffix>`` for one per-video release file.

    The source must be a ``video_source`` value and the id path-safe, so a
    file name can never escape its folder or collide across hosts.
    """
    if source not in VIDEO_SOURCE_VALUES:
        raise ValueError(f"Unknown video source {source!r}; expected one of {VIDEO_SOURCE_VALUES}")
    if _SAFE_PATH_PART.fullmatch(video_id) is None:
        raise ValueError(f"Video ID is unsafe for a release filename: {video_id!r}")
    return Path(folder) / source / f"{video_id}{suffix}"


def release_files(folder: Path | str, suffix: str) -> list[Path]:
    """Per-video files in ``folder``: ``<source>/<id><suffix>``, plus flat ``<id><suffix>`` from earlier v5 releases."""
    folder = Path(folder)
    return sorted([*folder.glob(f"*{suffix}"), *folder.glob(f"*/*{suffix}")])
SKILL_CARD_USES_COLUMNS = (
    "team_id", "frame_index", "video_time_ms", "sid", "skill_card", "rio_copy", "auto",
    "dim_start_video_time_ms", "dim_end_video_time_ms", "cost_reduction",
)

RELEASE_TABLES = (
    "seasons", "videos", "teams", "team_members",
)


def build_reviewed_season_database(
    season: Any,
    prepared: Iterable[tuple[Any, Any, list[Any], tuple[Any, ...], str]],
    *,
    output_path: Path,
    review_store: Path | str,
    student_join: StudentJoin,
    skill_use_config: Any,
    missing_inputs: dict[str, str] | None = None,
    progress=None,
    total_inputs: int | None = None,
    discovery_path: Path | str | None = None,
) -> tuple[tuple[str, ...], int, int]:
    """Build and atomically replace one reviewed snapshot.

    ``season`` is the plana calendar entry (``season_calendar.CalendarSeason``);
    the analysis boss must be its boss. Returns imported video ids, exported
    logical-attempt count and skill-use count. ``prepared`` is the validated
    result of season_database._prepare_inputs.
    """
    import duckdb

    from .export_metadata import load_discovery_metadata
    metadata = load_discovery_metadata(discovery_path)
    iterator = iter(prepared)
    first = next(iterator, None)
    if first is None:
        raise ValueError("A reviewed season database requires at least one analysis artifact")
    boss, timer_max_ms = _prepared_boss((first,))
    season.check_boss(boss)
    prepared = itertools.chain((first,), iterator)
    del first
    supplied_ids = set()
    previous_video = ""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    review_path = Path(review_store).expanduser().resolve()
    review = duckdb.connect(str(review_path), read_only=True)
    temp_name: str | None = None
    timeline_target = output_path.parent / "timelines"
    validation_target = output_path.parent / "validation.json"
    skill_target = output_path.parent / "skill-inference"
    uses_target = output_path.parent / SKILL_CARD_USES_DIR
    if not output_path.exists() and (timeline_target.exists() or validation_target.exists()
                                     or skill_target.exists() or uses_target.exists()):
        raise FileExistsError(
            "release sidecars already exist without the target database; choose an empty output directory"
        )
    timeline_stage = Path(tempfile.mkdtemp(prefix=".timelines-", dir=output_path.parent))
    skill_stage = Path(tempfile.mkdtemp(prefix=".skill-inference-", dir=output_path.parent))
    uses_stage = Path(tempfile.mkdtemp(prefix=".skill_card_uses-", dir=output_path.parent))
    validation_stage: Path | None = None
    timeline_backup: Path | None = None
    validation_backup: Path | None = None
    skill_backup: Path | None = None
    uses_backup: Path | None = None
    diagnostics: list[dict[str, Any]] = []
    score_evidence: list[dict[str, Any]] = []
    use_rows: list[list[Any]] = []
    try:
        _validate_review_store(review)
        with tempfile.NamedTemporaryFile(dir=output_path.parent, suffix=".duckdb", delete=False) as handle:
            temp_name = handle.name
        Path(temp_name).unlink()
        target = duckdb.connect(temp_name)
        try:
            _create_schema(
                target, season.key, season.label, boss=boss, timer_max_ms=timer_max_ms,
                review_schema_version=int(review.execute(
                    "SELECT max(schema_version) FROM review_meta").fetchone()[0]),
            )
            target.execute("BEGIN")
            try:
                for index, (item, loaded, summaries, _uses, _digest) in enumerate(prepared, 1):
                    if progress:
                        progress(f"Correcting and exporting video {index}/{total_inputs if total_inputs is not None else '?'}: {item.youtube_video_id}")
                    if (loaded.raid_boss, loaded.raid_timer_max_ms) != (boss, timer_max_ms):
                        raise ValueError("All analysis artifacts in one reviewed season must use the same raid boss and timer limit")
                    if item.youtube_video_id <= previous_video:
                        raise ValueError("Reviewed inputs must be supplied sorted by video id so team ids are deterministic")
                    previous_video = item.youtube_video_id
                    supplied_ids.add(item.youtube_video_id)
                    _export_video(target, review, student_join, item, loaded, summaries,
                                  skill_use_config, metadata, timeline_stage, skill_stage,
                                  uses_stage, diagnostics, score_evidence, use_rows)
                _export_missing_inputs(
                    target, review,
                    supplied_ids,
                    missing_inputs or {}, diagnostics,
                )
                target.execute("COMMIT")
            except Exception:
                target.execute("ROLLBACK")
                raise
        finally:
            target.close()
        validation_stage = output_path.parent / f".{output_path.name}.validation.tmp"
        validation_stage.write_text(json.dumps({
            "schema_version": REVIEWED_SEASON_SCHEMA_VERSION,
            "warnings": diagnostics,
            "score_evidence": score_evidence,
        }, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
        # The database is the publication marker and moves last. Existing
        # sidecars are renamed aside first so any failure can restore the
        # previously coherent release.
        timeline_backup = output_path.parent / f".{output_path.name}.timelines.backup"
        validation_backup = output_path.parent / f".{output_path.name}.validation.backup"
        skill_backup = output_path.parent / f".{output_path.name}.skill-inference.backup"
        uses_backup = output_path.parent / f".{output_path.name}.skill_card_uses.backup"
        if (timeline_backup.exists() or validation_backup.exists() or skill_backup.exists()
                or uses_backup.exists()):
            raise FileExistsError("stale release backup blocks atomic publication")
        skill_moved = False
        skill_published = False
        timeline_moved = False
        validation_moved = False
        uses_moved = False
        timeline_published = False
        validation_published = False
        uses_published = False
        try:
            if timeline_target.exists():
                os.replace(timeline_target, timeline_backup)
                timeline_moved = True
            if validation_target.exists():
                os.replace(validation_target, validation_backup)
                validation_moved = True
            if skill_target.exists():
                os.replace(skill_target, skill_backup)
                skill_moved = True
            if uses_target.exists():
                os.replace(uses_target, uses_backup)
                uses_moved = True
            os.replace(skill_stage, skill_target)
            skill_published = True
            os.replace(timeline_stage, timeline_target)
            timeline_published = True
            os.replace(validation_stage, validation_target)
            validation_published = True
            os.replace(uses_stage, uses_target)
            uses_published = True
            os.replace(temp_name, output_path)
        except Exception:
            import shutil
            if uses_published and uses_target.exists():
                shutil.rmtree(uses_target)
            if uses_moved and uses_backup.exists():
                os.replace(uses_backup, uses_target)
            if skill_published and skill_target.exists():
                shutil.rmtree(skill_target)
            if skill_moved and skill_backup.exists():
                os.replace(skill_backup, skill_target)
            if timeline_published and timeline_target.exists():
                shutil.rmtree(timeline_target)
            if timeline_moved and timeline_backup.exists():
                os.replace(timeline_backup, timeline_target)
            if validation_published:
                validation_target.unlink(missing_ok=True)
            if validation_moved and validation_backup.exists():
                os.replace(validation_backup, validation_target)
            raise
        temp_name = None
        validation_stage = None
        import shutil
        if timeline_backup.exists():
            shutil.rmtree(timeline_backup)
        validation_backup.unlink(missing_ok=True)
        if uses_backup.exists():
            shutil.rmtree(uses_backup)
        if skill_backup.exists():
            shutil.rmtree(skill_backup)
    finally:
        review.close()
        if temp_name is not None:
            Path(temp_name).unlink(missing_ok=True)
        if uses_stage.exists():
            import shutil
            shutil.rmtree(uses_stage)
        if skill_stage.exists():
            import shutil
            shutil.rmtree(skill_stage)
        if timeline_stage.exists():
            import shutil
            shutil.rmtree(timeline_stage)
        if validation_stage is not None:
            validation_stage.unlink(missing_ok=True)

    check = duckdb.connect(str(output_path), read_only=True)
    try:
        imported_ids = tuple(str(row[0]) for row in check.execute(
            "SELECT video_id FROM videos ORDER BY video_id"
        ).fetchall())
        attempts = int(check.execute("SELECT count(DISTINCT (video_id, sequence_id)) FROM teams").fetchone()[0])
    finally:
        check.close()
    return imported_ids, attempts, len(use_rows)


def _skill_card_uses_schema():
    import pyarrow as pa
    return pa.schema([
        ("team_id", pa.uint32()), ("frame_index", pa.int64()), ("video_time_ms", pa.int64()),
        ("sid", pa.int32()), ("skill_card", pa.string()), ("rio_copy", pa.bool_()),
        ("auto", pa.bool_()), ("dim_start_video_time_ms", pa.int64()),
        ("dim_end_video_time_ms", pa.int64()), ("cost_reduction", pa.float64()),
    ])


def write_skill_card_uses(path: Path | str, rows: Iterable[Iterable[Any]]) -> None:
    """Write release skill-card uses (``SKILL_CARD_USES_COLUMNS`` order) as one zstd Parquet file.

    Rows are sorted by (team_id, video_time_ms, frame_index, skill_card) so the
    file is byte-stable for identical inputs.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq
    schema = _skill_card_uses_schema()
    ordered = sorted((list(row) for row in rows),
                     key=lambda row: (row[0], row[2], row[1], row[4] or ""))
    columns = list(zip(*ordered)) if ordered else [[] for _ in schema]
    table = pa.Table.from_arrays(
        [pa.array(values, type=field.type) for field, values in zip(schema, columns)], schema=schema)
    pq.write_table(table, str(path), compression="zstd")


_EMPTY_SKILL_CARD_USES = (
    "(SELECT NULL::UINTEGER AS team_id, NULL::BIGINT AS frame_index, NULL::BIGINT AS video_time_ms, "
    "NULL::INTEGER AS sid, NULL::VARCHAR AS skill_card, NULL::BOOLEAN AS rio_copy, NULL::BOOLEAN AS auto, "
    "NULL::BIGINT AS dim_start_video_time_ms, NULL::BIGINT AS dim_end_video_time_ms, "
    "NULL::DOUBLE AS cost_reduction LIMIT 0)"
)


def skill_card_uses_source(connection: Any, database_path: Path | str) -> str:
    """SQL relation holding a release's skill-card uses, for either layout.

    v4 releases keep a ``skill_card_uses`` table inside the database; current
    ones keep one ``skill_card_uses/<source>/<video_id>.parquet`` per video
    beside it, and earlier v5 ones a flat ``skill_card_uses/<video_id>.parquet``.
    """
    tables = {str(row[0]) for row in connection.execute("SHOW TABLES").fetchall()}
    if "skill_card_uses" in tables:
        return "skill_card_uses"
    folder = Path(database_path).resolve().parent / SKILL_CARD_USES_DIR
    if not folder.is_dir():
        raise FileNotFoundError(f"release has neither a skill_card_uses table nor {folder}")
    files = release_files(folder, ".parquet")
    if not files:
        return _EMPTY_SKILL_CARD_USES
    return "read_parquet([" + ", ".join(
        "'" + path.as_posix().replace("'", "''") + "'" for path in files) + "])"


def _validate_review_store(review: Any) -> None:
    tables = {str(row[0]) for row in review.execute("SHOW TABLES").fetchall()}
    required = {"review_meta", "video", "segment", "truth_current", "truth_member", "video_status_current"}
    missing = sorted(required - tables)
    if missing:
        raise ValueError("review store is missing required tables/views: " + ", ".join(missing))


def _prepared_boss(prepared: tuple[Any, ...]) -> tuple[str, int]:
    if not prepared:
        raise ValueError("A reviewed season database requires at least one analysis artifact")
    values = {(row[1].raid_boss, row[1].raid_timer_max_ms) for row in prepared}
    if len(values) != 1:
        raise ValueError("All analysis artifacts in one reviewed season must use the same raid boss and timer limit")
    boss, timer = next(iter(values))
    return str(boss), int(timer)


def create_release_tables(db: Any) -> None:
    """The schema-v6 release tables and types, empty."""
    for ddl in (SEASONS_DDL, VIDEO_SOURCE_DDL, VIDEOS_DDL, STUDENT_BUILD_DDL, TEAMS_DDL, TEAM_MEMBERS_DDL):
        db.execute(ddl)


def _create_schema(
    db: Any, season: str, label: str, *, boss: str, timer_max_ms: int,
    review_schema_version: int,
) -> None:
    create_release_tables(db)
    now = datetime.now(timezone.utc)
    db.execute(
        "INSERT INTO seasons VALUES (1,?,?,?,?,?,?,?,?)",
        [season, label, boss, REVIEWED_SEASON_SCHEMA_VERSION, now, now, timer_max_ms, review_schema_version],
    )


def _review_rows(review: Any, video_id: str) -> dict[tuple[int, int], dict[str, Any]]:
    has_sequences = "sequence_override_current" in {
        str(row[0]) for row in review.execute("SHOW TABLES").fetchall()
    }
    sequence_select = (
        "coalesce(od.sequence_id, oi.sequence_id), coalesce(od.sequence_kind, oi.sequence_kind)"
        if has_sequences else "NULL, NULL"
    )
    sequence_join = (
        "LEFT JOIN sequence_override_current od ON od.video_id=s.video_id "
        "AND od.start_frame=s.start_frame AND od.end_frame=s.end_frame "
        "LEFT JOIN sequence_override_current oi ON oi.video_id=s.video_id "
        "AND s.reattach_decision='reattached' "
        "AND oi.start_frame=s.reattach_from_start AND oi.end_frame=s.reattach_from_end"
        if has_sequences else ""
    )
    rows = review.execute(f"""
      SELECT s.start_frame,s.end_frame,s.attempt_seen,s.team_seen,s.start_ms,s.end_ms,
             s.needs_rereview,s.last_seen_run=v.last_seen_run AS is_current,
             coalesce(td.seq,ti.seq),coalesce(td.status,ti.status),
             coalesce(td.reviewed_at,ti.reviewed_at),coalesce(td.reviewer,ti.reviewer),
             coalesce(td.note,ti.note),{sequence_select}
      FROM segment s JOIN video v USING(video_id)
      LEFT JOIN truth_current td ON td.video_id=s.video_id
       AND td.start_frame=s.start_frame AND td.end_frame=s.end_frame
      LEFT JOIN truth_current ti ON ti.video_id=s.video_id
       AND s.reattach_decision='reattached'
       AND ti.start_frame=s.reattach_from_start AND ti.end_frame=s.reattach_from_end
      {sequence_join}
      WHERE s.video_id=?
    """, [video_id]).fetchall()
    return {
        (int(row[0]), int(row[1])): {
            "attempt": row[2], "team": row[3], "start_ms": row[4], "end_ms": row[5],
            "needs_rereview": bool(row[6]), "is_current": bool(row[7]), "seq": row[8],
            "status": row[9], "reviewed_at": row[10], "reviewer": row[11] or "",
            "note": row[12] or "", "sequence_id": row[13], "sequence_kind": row[14],
        }
        for row in rows
    }


def _export_video(db: Any, review: Any, join: StudentJoin, item: Any, loaded: Any,
                  summaries: list[Any], skill_use_config: Any, metadata: dict,
                  timeline_dir: Path, skill_dir: Path, uses_dir: Path,
                  diagnostics: list[dict[str, Any]],
                  score_evidence: list[dict[str, Any]], use_rows: list[list[Any]]) -> None:
    status = review.execute(
        "SELECT status,reason,note FROM video_status_current WHERE video_id=?",
        [item.youtube_video_id],
    ).fetchone()
    rows = _review_rows(review, item.youtube_video_id)
    team_by_bounds = {
        (int(team.started_at_frame_index), int(team.ended_at_frame_index)): (summary, team)
        for summary in summaries for team in summary.team_segments
    }
    if not rows:
        _diagnostic(diagnostics, item.youtube_video_id, "review_video_missing",
                    "video has no segments in the review store")
        return
    if status is not None and status[0] == "disabled":
        _diagnostic(diagnostics, item.youtube_video_id, "video_disabled",
                    str(status[1] or ""), note=str(status[2] or ""))
        return

    eligible: list[tuple[dict[str, Any], Any, Any, tuple[Any, ...]]] = []
    for bounds, review_row in rows.items():
        reason = None
        detail = ""
        if not review_row["is_current"]:
            reason = "retired_segment"
        elif review_row["needs_rereview"]:
            reason = "needs_rereview"
        elif review_row["status"] not in {"confirmed", "corrected"}:
            reason = review_row["status"] or "unreviewed"
        elif bounds not in team_by_bounds:
            reason = "analysis_segment_missing"
        members: tuple[Any, ...] = ()
        if reason is None:
            members = tuple(review.execute(
                "SELECT sid,slot_index,level,star,slot_source FROM truth_member WHERE seq=? ORDER BY slot_index,sid",
                [review_row["seq"]],
            ).fetchall())
            if not members:
                reason = "empty_roster"
            base = [
                SlotAssignment(
                    str(sid), int(slot) if slot is not None else ordinal,
                    str(source) if slot is not None and source else "form",
                )
                for ordinal, (sid, slot, _level, _star, source)
                in enumerate(members, start=1)
            ]
            role_result = assign_role_slots(base, {str(row[0]): join.role(str(row[0])) for row in members})
            if reason is None and role_result.issues:
                reason = "invalid_roster_roles"
                detail = ";".join(role_result.issues)
            elif reason is None:
                member_by_sid = {str(row[0]): row for row in members}
                members = tuple((item2, member_by_sid[item2.sid]) for item2 in role_result.assignments)
        if reason is not None:
            _diagnostic(diagnostics, item.youtube_video_id, reason, detail,
                        start_frame=bounds[0], end_frame=bounds[1],
                        review_status=review_row["status"], note=review_row["note"])
            continue
        summary, team = team_by_bounds[bounds]
        eligible.append((review_row, summary, team, members))

    for bounds, (summary, team) in team_by_bounds.items():
        if bounds in rows:
            continue
        _diagnostic(diagnostics, item.youtube_video_id, "segment_not_ingested",
                    "analysis team has no stable segment in the review store",
                    start_frame=bounds[0], end_frame=bounds[1])

    if not eligible:
        return

    grouped: dict[str, list[tuple[dict[str, Any], Any, Any, tuple[Any, ...]]]] = defaultdict(list)
    for row in eligible:
        review_row, summary, _team, _members = row
        sequence_id = str(review_row["sequence_id"] or f"attempt:{summary.attempt_index}")
        review_row["resolved_sequence_id"] = sequence_id
        review_row["resolved_sequence_kind"] = str(review_row["sequence_kind"] or "main")
        grouped[sequence_id].append(row)

    reviewed_rosters = {
        (int(team.started_at_frame_index), int(team.ended_at_frame_index)):
        tuple(str(raw[0]) for _assignment, raw in members)
        for _review_row, _summary, team, members in eligible
    }
    points = apply_cost_corrections(
        loaded.observations, summaries, reviewed_rosters=reviewed_rosters,
        raid_boss=loaded.raid_boss,
    )
    resolved_by_team = {
        (summary.attempt_index, team.segment_index): tuple(
            point for frame, point in sorted(points.items())
            if team.started_at_frame_index <= frame <= team.ended_at_frame_index
        )
        for summary in summaries for team in summary.team_segments
    }
    roster_observations, unresolved_cards = reconcile_roster_skills(
        loaded.path, loaded.observations, reviewed_rosters, join,
    )
    if unresolved_cards:
        _diagnostic(diagnostics, item.youtube_video_id, "roster_skill_unresolved",
                    f"{len(unresolved_cards)} card detections lack a unique supported roster match")
    inference = infer_video_skill_card_uses_detailed(
        loaded.path, config=replace(skill_use_config, skill_recognition_fps=loaded.analysis_fps),
        resolved_costs_by_team=resolved_by_team,
        observations=roster_observations, summaries=summaries, rosters=reviewed_rosters,
    )
    uses = inference.uses
    timeline_rows: list[list[Any]] = []
    video_use_rows: list[list[Any]] = []

    all_counts = Counter(
        str(row["sequence_id"] or f"attempt:{row['attempt']}")
        for row in rows.values()
        if row["is_current"] and row["status"] != "not_a_team"
    )
    # Numbered 1..N across the release in (video_id, start_frame) order; groups skipped for a kind conflict take no id.
    first_id = int(db.execute("SELECT coalesce(max(team_id), 0) + 1 FROM teams").fetchone()[0])
    team_ids = {bounds: first_id + ordinal for ordinal, bounds in enumerate(sorted(
        (int(team.started_at_frame_index), int(team.ended_at_frame_index))
        for group in grouped.values()
        if len({value[0]["resolved_sequence_kind"] for value in group}) == 1
        for _row, _summary, team, _members in group))}
    for sequence_id, group in grouped.items():
        group.sort(key=lambda value: (value[2].started_at_frame_index, value[2].segment_index))
        kinds = {value[0]["resolved_sequence_kind"] for value in group}
        if len(kinds) != 1:
            for review_row, summary, team, _members in group:
                _diagnostic(diagnostics, item.youtube_video_id, "sequence_kind_conflict",
                            ",".join(sorted(kinds)),
                            start_frame=team.started_at_frame_index,
                            end_frame=team.ended_at_frame_index,
                            review_status=review_row["status"], note=review_row["note"])
            continue
        omitted = max(0, all_counts[sequence_id] - len(group))
        complete = omitted == 0
        kind = group[0][0]["resolved_sequence_kind"]
        continuity_warnings: dict[tuple[int, int], list[str]] = defaultdict(list)
        for previous, following in zip(group, group[1:]):
            assessment = assess_team_continuity(previous[2], following[2])
            if assessment.warning:
                following_team = following[2]
                continuity_warnings[(following_team.started_at_frame_index,
                                     following_team.ended_at_frame_index)].append(
                                         assessment.warning)
        attempt_warnings = [warning for warnings in continuity_warnings.values()
                            for warning in warnings]
        if not complete:
            attempt_warnings.append("partial_reviewed_sequence")
        if attempt_warnings:
            _diagnostic(diagnostics, item.youtube_video_id, "sequence_warning",
                        "; ".join(attempt_warnings), sequence_id=sequence_id)
        for ordinal, (review_row, summary, team, members) in enumerate(group, start=1):
            _insert_team(db, join, item.youtube_video_id, sequence_id, kind, ordinal,
                         review_row, summary, team, members, uses,
                         extra_warnings=continuity_warnings.get(
                             (team.started_at_frame_index, team.ended_at_frame_index), ()),
                         timeline_rows=timeline_rows, use_rows=video_use_rows, diagnostics=diagnostics,
                         team_id=team_ids[(int(team.started_at_frame_index), int(team.ended_at_frame_index))],
                         )
    if db.execute("SELECT count(*) FROM teams WHERE video_id=?", [item.youtube_video_id]).fetchone()[0]:
        source = getattr(item, "source", VIDEO_SOURCE_YOUTUBE)
        timeline_path = release_video_path(timeline_dir, source, item.youtube_video_id, ".parquet")
        uses_path = release_video_path(uses_dir, source, item.youtube_video_id, ".parquet")
        evidence_path = release_video_path(skill_dir, source, item.youtube_video_id, ".json")
        from .roster_review.score_decision import current_score_decisions
        _insert_release_video(db, item.youtube_video_id, source, metadata, loaded, grouped,
                              diagnostics, score_evidence,
                              current_score_decisions(review, item.youtube_video_id)
                              .get(item.youtube_video_id))
        for path in (timeline_path, uses_path, evidence_path):
            path.parent.mkdir(exist_ok=True)
        _write_video_timeline(timeline_path, timeline_rows)
        # Every published video gets a uses file, empty when it has no uses.
        write_skill_card_uses(uses_path, video_use_rows)
        use_rows.extend(video_use_rows)
        evidence = inference.to_dict()
        exported_bounds = {(int(row[0]), int(row[1])) for row in db.execute(
            "SELECT start_frame, end_frame FROM teams WHERE video_id=?", [item.youtube_video_id]
        ).fetchall()}
        evidence["teams"] = [team for team in evidence["teams"]
                             if (team["start_frame"], team["end_frame"]) in exported_bounds]
        eligible_keys = {(team["attempt_index"], team["team_index"]) for team in evidence["teams"]}
        evidence["uses"] = [use for use in evidence["uses"]
                            if (use["attempt_index"], use["team_index"]) in eligible_keys]
        for team in evidence["teams"]:
            team["team_id"] = team_ids[(team["start_frame"], team["end_frame"])]
        evidence["video_id"] = item.youtube_video_id
        evidence_path.write_text(
            json.dumps(evidence, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8",
        )


def _insert_team(db: Any, join: StudentJoin, video_id: str, sequence_id: str,
                 sequence_kind: str, ordinal: int, review_row: dict[str, Any],
                 summary: Any, team: Any, members: tuple[Any, ...],
                 uses: tuple[Any, ...], *,
                 extra_warnings: Iterable[str] = (), timeline_rows: list[list[Any]],
                 use_rows: list[list[Any]],
                 diagnostics: list[dict[str, Any]], team_id: int) -> None:
    bounds = (int(team.started_at_frame_index), int(team.ended_at_frame_index))
    db.execute("INSERT INTO teams VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", [
        team_id, video_id, *bounds, review_row["start_ms"], review_row["end_ms"],
        sequence_id, ordinal, sequence_kind, team.result_outcome,
        team.result_battle_time_ms, team.entry_hp, team.exit_hp, team.total_hp, team.damage,
    ])
    roster_sids = []
    for assignment, raw in members:
        sid, _old_slot, level, star, _old_source = raw
        sid = str(sid)
        roster_sids.append(sid)
        # assist and mulligan have no source yet: NULL is "unknown".
        db.execute("INSERT INTO team_members VALUES (?,?,?,?,?,NULL,NULL)", [
            team_id, assignment.slot_index - 1, int(sid),
            level if level is None or 0 <= int(level) <= 255 else None,
            build_for_star(star),
        ])

    for tick in team.raid_timeline:
        timeline_rows.append([
            team_id, tick.frame_index, tick.video_time_ms, tick.raid_timer_ms,
            tick.boss_remaining_hp, tick.cost_resolved,
            tick.hp_evidence_status, None, None,
        ])
    outside = Counter()
    for use in uses:
        if use.attempt_index != summary.attempt_index or use.team_index != team.segment_index:
            continue
        sid = use_sid(join, use.skill_card_id, roster_sids)
        if use.skill_card_id and sid is None:
            _diagnostic(diagnostics, video_id, "skill_use_sid_unresolved", use.skill_card_id,
                        team_id=team_id, frame_index=use.frame_index)
        elif sid is not None and str(sid) not in roster_sids:
            outside[use.skill_card_id] += 1
        use_rows.append([
            team_id, use.frame_index, use.video_time_ms, sid, strip_portrait_prefix(use.skill_card_id),
            bool(use.copy), bool(use.auto), use.dim_start_video_time_ms, use.dim_end_video_time_ms,
            use.cost_reduction,
        ])
    if outside:
        _diagnostic(diagnostics, video_id, "skill_use_sid_not_in_team",
                    f"{sum(outside.values())} uses name a student outside the reviewed roster: "
                    + ", ".join(sorted(outside)), team_id=team_id)


def build_for_star(code: Any) -> str | None:
    """``student_build`` value for a stored star code (yellow 1-5, blue 1-4); NULL when unknown."""
    state = decode_star(code)
    return _BUILD_BY_STAR[(state.color, state.count)] if state else None


def strip_portrait_prefix(card_id: str | None) -> str | None:
    return card_id[len(PORTRAIT_PREFIX):] if card_id and card_id.startswith(PORTRAIT_PREFIX) else card_id


_VARIANT_SUFFIX = re.compile(r"(_\d+|Mod)$")


@lru_cache(maxsize=1)
def _stateful_catalog() -> StatefulCardCatalog:
    return StatefulCardCatalog.load()


def use_sid(join: StudentJoin, card_id: str | None, roster_sids: Iterable[str]) -> int | None:
    """Student whose card this is (the copied ally for a Rio copy); None when unresolvable.

    Portrait join first, then the stateful family, then the base card of a
    variant and a unique roster student whose dev name starts the card name.
    """
    if not card_id:
        return None
    resolution = join.sid_for_portrait(card_id)
    if resolution is None and (family := _stateful_catalog().lookup(card_id)) is not None:
        return int(family[0].student_id)
    base = _VARIANT_SUFFIX.sub("", card_id)
    if resolution is None and base != card_id:
        resolution = join.sid_for_portrait(base)
    if resolution is not None:
        return int(resolution.sid)
    name = strip_portrait_prefix(card_id).casefold()
    matches = [sid for sid in roster_sids
               if (student := join.students.get(str(sid))) is not None and student.dev_name
               and name.startswith(student.dev_name.casefold())]
    return int(matches[0]) if len(matches) == 1 else None


def _columns(connection: Any, table: str) -> dict[str, str]:
    return {str(row[0]): str(row[1]) for row in connection.execute(f"DESCRIBE {table}").fetchall()}


def _has_type(connection: Any, name: str) -> bool:
    return connection.execute("SELECT 1 FROM duckdb_types() WHERE type_name=?", [name]).fetchone() is not None


def _database_file(connection: Any) -> Path:
    row = connection.execute(
        "SELECT path FROM duckdb_databases() WHERE database_name = current_database()").fetchone()
    if row is None or not row[0]:
        raise ValueError("an in-memory release needs an explicit uses_dir")
    return Path(row[0])


def migrate_release_to_v5(connection: Any, join: StudentJoin | None = None, *,
                          uses_dir: Path | str | None = None) -> dict[str, int]:
    """Convert an opened v4 or earlier-v5 release to the current v5 layout in place.

    String team ids are renumbered 1..N by (video_id, start_frame, end_frame);
    members follow. Student names, `role` and `slot_source` leave `team_members`,
    `assist`/`mulligan` are added as NULL, `videos` gains `source` ('youtube'), and an in-database
    `skill_card_uses` table moves to one Parquet file per video,
    ``<uses_dir>/<source>/<video_id>.parquet`` (default ``uses_dir``:
    ``skill_card_uses/`` beside the database file). Facts a v4
    source never recorded become rio_copy=false, auto=false and NULL.

    Returns old team id -> new team id; {} when the ids did not change (including
    an already current release). External files keep the old ids until
    ``migrate_release_sidecars`` rewrites them.
    """
    tables = {str(row[0]) for row in connection.execute("SHOW TABLES").fetchall()}
    team_columns = _columns(connection, "teams")
    member_columns = _columns(connection, "team_members")
    video_columns = _columns(connection, "videos")
    string_ids = team_columns.get("team_id") != "UINTEGER"
    has_uses_table = "skill_card_uses" in tables
    if (not string_ids and not has_uses_table and "source" in video_columns
            and list(member_columns) == ["team_id", "slot", "sid", "level", "build", "assist", "mulligan"]):
        return {}
    join = join or load_join()
    uses_target = Path(uses_dir) if uses_dir is not None else _database_file(connection).parent / SKILL_CARD_USES_DIR
    if has_uses_table and uses_target.exists():
        raise FileExistsError(f"{uses_target} already exists; refusing to overwrite it while migrating")
    order = "ORDER BY video_id, start_frame, end_frame, team_id"
    mapping = ({str(row[0]): ordinal for ordinal, row in enumerate(
                    connection.execute(f"SELECT team_id FROM teams {order}").fetchall(), 1)}
               if string_ids else
               {str(row[0]): int(row[0]) for row in connection.execute("SELECT team_id FROM teams").fetchall()})
    legacy_members = "student_id" in member_columns  # v4: 1-based slots, star codes
    star_build = " ".join(f"WHEN {code} THEN '{name}'" for code, name in STAR_CODE_BUILD.items())
    member_select = ", ".join([
        "m.new_id",
        "CAST(t.slot - 1 AS UTINYINT)" if legacy_members else "CAST(t.slot AS UTINYINT)",
        "CAST(t.student_id AS INTEGER)" if legacy_members else "CAST(t.sid AS INTEGER)",
        "CAST(t.level AS UTINYINT)",
        (f"CAST(CASE t.star {star_build} END AS student_build)" if legacy_members
         else "CAST(CAST(t.build AS VARCHAR) AS student_build)"),
        "CAST(t.assist AS BOOLEAN)" if "assist" in member_columns else "NULL",
        "CAST(t.mulligan AS UTINYINT)" if "mulligan" in member_columns else "NULL",
    ])
    uses_stage: Path | None = None
    unresolved = 0
    connection.execute("BEGIN")
    try:
        connection.execute("CREATE TEMP TABLE _team_map (old_id VARCHAR, new_id UINTEGER)")
        connection.executemany("INSERT INTO _team_map VALUES (?,?)", list(mapping.items()))
        for table in ("videos", "teams", "team_members"):
            connection.execute(f"ALTER TABLE {table} RENAME TO {table}_old")
        if not _has_type(connection, "student_build"):
            connection.execute(STUDENT_BUILD_DDL)
        if not _has_type(connection, "video_source"):
            connection.execute(VIDEO_SOURCE_DDL)
        connection.execute(V5_VIDEOS_DDL)
        connection.execute(TEAMS_DDL)
        connection.execute(TEAM_MEMBERS_DDL)
        source = "" if "source" in video_columns else f", '{VIDEO_SOURCE_YOUTUBE}' AS source"
        connection.execute(f"INSERT INTO videos BY NAME SELECT *{source} FROM videos_old")
        connection.execute("""
          INSERT INTO teams BY NAME
          SELECT m.new_id AS team_id, t.* EXCLUDE (team_id)
          FROM teams_old t JOIN _team_map m ON m.old_id = CAST(t.team_id AS VARCHAR) ORDER BY m.new_id""")
        connection.execute(f"""
          INSERT INTO team_members
          SELECT {member_select}
          FROM team_members_old t JOIN _team_map m ON m.old_id = CAST(t.team_id AS VARCHAR)""")
        if has_uses_table:
            uses_columns = set(_columns(connection, "skill_card_uses"))
            optional = lambda name, default: f"u.{name}" if name in uses_columns else default
            card_column = "skill_card" if "skill_card" in uses_columns else "skill_card_id"
            roster: dict[int, list[str]] = defaultdict(list)
            for team_id, sid in connection.execute("SELECT team_id, sid FROM team_members").fetchall():
                roster[int(team_id)].append(str(sid))
            team_video = {int(team_id): str(video_id) for team_id, video_id in
                          connection.execute("SELECT team_id, video_id FROM teams").fetchall()}
            rows_by_video: dict[str, list[list[Any]]] = {video: [] for video in team_video.values()}
            for (team_id, frame, time, card, stored_sid, rio, auto, dim_start, dim_end,
                 reduction) in connection.execute(f"""
              SELECT m.new_id, u.frame_index, u.video_time_ms, u.{card_column}, {optional('sid', 'NULL')},
                     {optional('rio_copy', 'false')}, {optional('auto', 'false')},
                     {optional('dim_start_video_time_ms', 'NULL')}, {optional('dim_end_video_time_ms', 'NULL')},
                     {optional('cost_reduction', 'NULL')}
              FROM skill_card_uses u JOIN _team_map m ON m.old_id = CAST(u.team_id AS VARCHAR)""").fetchall():
                sid = stored_sid if "sid" in uses_columns else use_sid(join, card, roster[team_id])
                unresolved += bool(card) and sid is None
                rows_by_video[team_video[int(team_id)]].append(
                    [team_id, frame, time, sid, strip_portrait_prefix(card), bool(rio), bool(auto),
                     dim_start, dim_end, reduction])
            uses_target.parent.mkdir(parents=True, exist_ok=True)
            uses_stage = uses_target.with_name(f".{uses_target.name}.migrating")
            uses_stage.mkdir()
            sources = _video_sources(connection)
            for video, video_rows in rows_by_video.items():
                path = release_video_path(uses_stage, sources[video], video, ".parquet")
                path.parent.mkdir(exist_ok=True)
                write_skill_card_uses(path, video_rows)
            connection.execute("DROP TABLE skill_card_uses")
        for table in ("videos", "teams", "team_members"):
            connection.execute(f"DROP TABLE {table}_old")
        connection.execute("DROP TABLE _team_map")
        connection.execute("UPDATE season_metadata SET schema_version = ?", [V5_SCHEMA_VERSION])
        connection.execute("COMMIT")
    except Exception:
        connection.execute("ROLLBACK")
        if uses_stage is not None and uses_stage.exists():
            import shutil
            shutil.rmtree(uses_stage)
        raise
    if uses_stage is not None:
        os.replace(uses_stage, uses_target)
    if unresolved:
        from logging import getLogger
        getLogger(__name__).warning("Release migration left %d skill uses without a student id", unresolved)
    return mapping if string_ids else {}


def migrate_release_to_v6(connection: Any, season: Any) -> bool:
    """Convert an opened v5 release to v6 in place; False when it already is v6.

    ``season_metadata`` becomes ``seasons`` row ``season_id`` 1, keyed by
    ``season.key`` (``<REGION>/<DATE>``) with the old season as ``label``,
    and every video gets ``season_id`` 1. ``season`` is the ``CalendarSeason``
    for the release; its label and boss must match ``season_metadata``.
    Its correction-policy and inference-config columns are dropped.
    """
    tables = {str(row[0]) for row in connection.execute("SHOW TABLES").fetchall()}
    if "seasons" in tables and "season_metadata" not in tables:
        return False
    rows = connection.execute("SELECT season, boss, schema_version FROM season_metadata").fetchall()
    if len(rows) != 1:
        raise ValueError("a v5 release must hold exactly one season_metadata row")
    label, boss, version = rows[0]
    if int(version) != V5_SCHEMA_VERSION:
        raise ValueError(f"release is schema {version}; run migrate_release_to_v5 first")
    if str(label) != season.label:
        raise ValueError(f"release season {label!r} is not {season.label} ({season.key})")
    season.check_boss(str(boss))
    connection.execute("BEGIN")
    try:
        connection.execute(SEASONS_DDL)
        connection.execute(
            "INSERT INTO seasons BY NAME SELECT 1 AS season_id, ? AS season, season AS label, boss, "
            "? AS schema_version, created_at, exported_at, battle_timer_max_ms, review_schema_version "
            "FROM season_metadata",
            [season.key, REVIEWED_SEASON_SCHEMA_VERSION])
        connection.execute("ALTER TABLE videos RENAME TO videos_v5")
        connection.execute(VIDEOS_DDL)
        connection.execute("INSERT INTO videos BY NAME SELECT *, 1 AS season_id FROM videos_v5")
        connection.execute("DROP TABLE videos_v5")
        connection.execute("DROP TABLE season_metadata")
        connection.execute("COMMIT")
    except Exception:
        connection.execute("ROLLBACK")
        raise
    return True


def _video_sources(connection: Any) -> dict[str, str]:
    return {str(video): str(source) for video, source in
            connection.execute("SELECT video_id, CAST(source AS VARCHAR) FROM videos").fetchall()}


def migrate_release_sidecars(release_dir: Path | str, mapping: dict[str, int],
                             sources: dict[str, str] | None = None) -> None:
    """Bring a release's per-video files up to the current layout after ``migrate_release_to_v5``.

    Rewrites team ids in timelines and skill-inference evidence. With
    ``sources`` (video_id -> ``videos.source``), flat files from an earlier
    layout -- ``timelines/<id>.parquet``, ``skill-inference/<id>.json`` and
    ``skill_card_uses/<id>.parquet`` -- also move into their ``<source>/``
    folder. A flat file whose video is not in ``sources`` is an error.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq
    release_dir = Path(release_dir)
    if sources is not None:
        for folder, suffix in ((TIMELINES_DIR, ".parquet"), (SKILL_INFERENCE_DIR, ".json"),
                               (SKILL_CARD_USES_DIR, ".parquet")):
            flat = sorted((release_dir / folder).glob(f"*{suffix}"))
            unknown = [path.name for path in flat if path.stem not in sources]
            if unknown:
                raise ValueError(f"{folder}/ files have no video in the release: {', '.join(unknown)}")
            for path in flat:
                target = release_video_path(path.parent, sources[path.stem], path.stem, suffix)
                if target.exists():
                    raise FileExistsError(f"{target} already exists; refusing to overwrite it")
                target.parent.mkdir(exist_ok=True)
                os.replace(path, target)
    for path in release_files(release_dir / TIMELINES_DIR, ".parquet"):
        table = pq.read_table(path)
        column = table.schema.get_field_index("team_id")
        if table.schema.field(column).type == pa.uint32():
            continue
        ids = pa.array([mapping[value] for value in table.column(column).to_pylist()], pa.uint32())
        pq.write_table(table.set_column(column, pa.field("team_id", pa.uint32()), ids), path, compression="zstd")
    for path in release_files(release_dir / SKILL_INFERENCE_DIR, ".json"):
        payload = json.loads(path.read_text(encoding="utf-8"))
        for team in payload.get("teams", ()):
            team["team_id"] = mapping.get(team.get("team_id"), team.get("team_id"))
        path.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")


def _write_video_timeline(path: Path, rows: list[list[Any]]) -> None:
    """Write one bounded per-video Arrow table directly to Parquet."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    schema = pa.schema([
        ("team_id", pa.uint32()), ("frame_index", pa.int64()),
        ("video_time_ms", pa.int64()), ("battle_timer_ms", pa.int64()),
        ("normalized_hp", pa.int64()), ("resolved_cost", pa.float64()),
        ("hp_evidence", pa.string()), ("groggy", pa.float64()),
        ("extras", pa.string()),
    ])
    columns = list(zip(*rows)) if rows else [[] for _ in schema]
    table = pa.Table.from_arrays(
        [pa.array(values, type=field.type) for field, values in zip(schema, columns)],
        schema=schema,
    )
    pq.write_table(table, path, compression="zstd")


def _diagnostic(diagnostics: list[dict[str, Any]], video_id: str, code: str,
                message: str, **context: Any) -> None:
    from logging import getLogger
    row = {"video_id": video_id, "code": code, "message": message}
    row.update({key: value for key, value in context.items() if value not in (None, "")})
    diagnostics.append(row)
    getLogger(__name__).warning("Release export %s [%s]: %s", video_id, code, message)


def _insert_release_video(db: Any, video_id: str, source: str, metadata: dict, loaded: Any,
                          groups: dict[str, list[Any]],
                          diagnostics: list[dict[str, Any]],
                          score_evidence: list[dict[str, Any]],
                          decision: Any = None) -> None:
    """Resolve public video fields without guessing through score conflicts.

    A reviewer's score decision (``roster_review.score_decision``) replaces the
    title-versus-result rule outright; the comparison is still recorded beside it.
    """
    from .video_discovery import extract_title_points

    title, description, channel_id, channel_name = metadata.get(video_id, ("", "", "", ""))
    fields = {
        "title": title.strip(), "description": description.strip(),
        "channel_id": channel_id.strip(), "channel_name": channel_name.strip(),
    }
    for field, value in fields.items():
        if not value:
            _diagnostic(diagnostics, video_id, f"missing_{field}",
                        f"{field.replace('_', ' ').title()} missing from discovery metadata")

    title_text = extract_title_points(title)
    title_score = int(title_text) if title_text is not None else None
    if title_score is None:
        _diagnostic(diagnostics, video_id, "missing_title_score",
                    "No full numeric score found in the title")

    main_scores: list[int] = []
    observed_detail: list[dict[str, Any]] = []
    main_sequence_count = 0
    for sequence_id, group in groups.items():
        kinds = {row[0]["resolved_sequence_kind"] for row in group}
        if len(kinds) != 1:
            continue
        sequence_kind = next(iter(kinds))
        if sequence_kind == "main":
            main_sequence_count += 1
        for row in group:
            team = row[2]
            # The team carries the value voted across the whole result episode;
            # the episode's last raw frame is often a fade-out with a partial read.
            ranking_point = getattr(team, "ranking_point", None)
            if team.result_frame_index is None or ranking_point is None:
                continue
            score = int(ranking_point)
            if sequence_kind == "main":
                main_scores.append(score)
            observed_detail.append({"sequence_id": sequence_id,
                                    "attempt_type": sequence_kind,
                                    "frame_index": team.result_frame_index,
                                    "video_time_ms": team.result_video_time_ms,
                                    "score": score})
        if (sequence_kind == "main"
                and not any(row["sequence_id"] == sequence_id for row in observed_detail)):
            _diagnostic(diagnostics, video_id, "missing_observed_score",
                        f"No observed result score for main sequence {sequence_id}",
                        sequence_id=sequence_id)
    if main_sequence_count == 0:
        _diagnostic(diagnostics, video_id, "missing_observed_score",
                    "No main sequence is available for score comparison")

    published_score = title_score
    distinct_main = sorted(set(main_scores))
    if title_score is not None and distinct_main and distinct_main != [title_score]:
        published_score = None
        _diagnostic(diagnostics, video_id, "score_conflict",
                    f"Title score {title_score:,} conflicts with observed main scores: "
                    + ", ".join(f"{score:,}" for score in distinct_main),
                    title_score=title_score, observed_main_scores=distinct_main,
                    observed_evidence=[row for row in observed_detail
                                       if row["attempt_type"] == "main"])

    if decision is not None and decision.overrides:
        published_score = decision.score
        _diagnostic(diagnostics, video_id, "score_decided",
                    f"Reviewer chose the {decision.source} score: "
                    + (f"{decision.score:,}" if decision.score is not None else "no score"),
                    source=decision.source, score=decision.score, note=decision.note)

    score_evidence.append({
        "video_id": video_id,
        "title": fields["title"] or None,
        "title_score": title_score,
        "observed_results": observed_detail,
        "published_score": published_score,
        "decision": ({"source": decision.source, "score": decision.score, "note": decision.note}
                     if decision is not None and decision.overrides else None),
        "comparison_policy": "full title score must agree with every observed main result; showcase results excluded; a reviewer score decision overrides",
    })

    # A build holds exactly one season.
    db.execute("INSERT INTO videos VALUES (?,?,(SELECT season_id FROM seasons),?,?,?,?,?)", [
        video_id, source, fields["channel_id"] or None, fields["channel_name"] or None,
        fields["description"] or None, published_score, fields["title"] or None,
    ])


def _export_missing_inputs(db: Any, review: Any, imported: set[str],
                           missing_inputs: dict[str, str],
                           diagnostics: list[dict[str, Any]]) -> None:
    """Keep omitted source artifacts visible in the report rather than failing."""
    rows = review.execute("""
      SELECT v.video_id, s.status, s.reason, s.note
      FROM video v LEFT JOIN video_status_current s USING(video_id)
      ORDER BY v.video_id
    """).fetchall()
    known = {str(row[0]) for row in rows}
    for video_id, status, disable_reason, note in rows:
        video_id = str(video_id)
        if video_id in imported:
            continue
        if status == "disabled":
            reason = "video_disabled"
            detail = str(disable_reason or "")
        else:
            reason = "source_analysis_missing"
            detail = missing_inputs.get(video_id, "analysis input was not supplied")
        _diagnostic(diagnostics, video_id, reason, detail, note=str(note or ""))
    for video_id, path in sorted(missing_inputs.items()):
        if video_id in known:
            continue
        _diagnostic(diagnostics, video_id, "source_analysis_missing", path)


__all__ = [
    "REVIEWED_SEASON_SCHEMA_VERSION", "SEASONS_COLUMNS", "SEASONS_DDL", "SKILL_CARD_USES_COLUMNS",
    "SKILL_CARD_USES_DIR", "SKILL_INFERENCE_DIR", "STAR_CODE_BUILD", "STUDENT_BUILD_DDL", "TIMELINES_DIR",
    "V5_SCHEMA_VERSION", "VIDEO_SOURCE_DDL", "VIDEO_SOURCE_VALUES",
    "build_for_star", "build_reviewed_season_database", "create_release_tables", "migrate_release_sidecars",
    "migrate_release_to_v5", "migrate_release_to_v6", "release_files", "release_video_path", "skill_card_uses_source", "strip_portrait_prefix",
    "use_sid", "write_skill_card_uses",
]
