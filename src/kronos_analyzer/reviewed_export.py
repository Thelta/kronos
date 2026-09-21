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
import hashlib
import os
from pathlib import Path
import re
import tempfile
from typing import Any, Iterable

from .cost_correction import DEFAULT_COST_CORRECTION_RULES
from .downstream import CORRECTION_POLICY_VERSION, apply_cost_corrections
from .hp_continuity import assess_team_continuity
from .skill_card_use_inference import infer_video_skill_card_uses_detailed
from .roster_review.join import StudentJoin
from .roster_review.slots import SlotAssignment, assign_role_slots
from .roster_review.stars import decode as decode_star
from .roster_skill_recognition import reconcile_roster_skills

REVIEWED_SEASON_SCHEMA_VERSION = 4

RELEASE_TABLES = (
    "season_metadata", "videos", "teams", "team_members", "skill_card_uses",
)


def build_reviewed_season_database(
    season: str,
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

    Returns imported video ids, exported logical-attempt count and skill-use
    count. ``prepared`` is the validated result of season_database._prepare_inputs.
    """
    import duckdb

    from .export_metadata import load_discovery_metadata
    metadata = load_discovery_metadata(discovery_path)
    iterator = iter(prepared)
    first = next(iterator, None)
    if first is None:
        raise ValueError("A reviewed season database requires at least one analysis artifact")
    boss, timer_max_ms = _prepared_boss((first,))
    prepared = itertools.chain((first,), iterator)
    del first
    supplied_ids = set()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    review_path = Path(review_store).expanduser().resolve()
    review = duckdb.connect(str(review_path), read_only=True)
    temp_name: str | None = None
    timeline_target = output_path.parent / "timelines"
    validation_target = output_path.parent / "validation.json"
    skill_target = output_path.parent / "skill-inference"
    if not output_path.exists() and (timeline_target.exists() or validation_target.exists() or skill_target.exists()):
        raise FileExistsError(
            "release sidecars already exist without the target database; choose an empty output directory"
        )
    timeline_stage = Path(tempfile.mkdtemp(prefix=".timelines-", dir=output_path.parent))
    skill_stage = Path(tempfile.mkdtemp(prefix=".skill-inference-", dir=output_path.parent))
    validation_stage: Path | None = None
    timeline_backup: Path | None = None
    validation_backup: Path | None = None
    skill_backup: Path | None = None
    diagnostics: list[dict[str, Any]] = []
    score_evidence: list[dict[str, Any]] = []
    try:
        _validate_review_store(review)
        with tempfile.NamedTemporaryFile(dir=output_path.parent, suffix=".duckdb", delete=False) as handle:
            temp_name = handle.name
        Path(temp_name).unlink()
        target = duckdb.connect(temp_name)
        try:
            _create_schema(
                target, season, boss=boss, timer_max_ms=timer_max_ms,
                review_schema_version=int(review.execute(
                    "SELECT max(schema_version) FROM review_meta").fetchone()[0]),
                skill_use_config_json=json.dumps(
                    skill_use_config.to_dict(), sort_keys=True, separators=(",", ":")
                ),
            )
            target.execute("BEGIN")
            try:
                for index, (item, loaded, summaries, _uses, _digest) in enumerate(prepared, 1):
                    if progress:
                        progress(f"Correcting and exporting video {index}/{total_inputs if total_inputs is not None else '?'}: {item.youtube_video_id}")
                    if (loaded.raid_boss, loaded.raid_timer_max_ms) != (boss, timer_max_ms):
                        raise ValueError("All analysis artifacts in one reviewed season must use the same raid boss and timer limit")
                    supplied_ids.add(item.youtube_video_id)
                    _export_video(target, review, student_join, item, loaded, summaries,
                                  skill_use_config, metadata, timeline_stage, skill_stage,
                                  diagnostics, score_evidence)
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
        if timeline_backup.exists() or validation_backup.exists() or skill_backup.exists():
            raise FileExistsError("stale release backup blocks atomic publication")
        skill_moved = False
        skill_published = False
        timeline_moved = False
        validation_moved = False
        timeline_published = False
        validation_published = False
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
            os.replace(skill_stage, skill_target)
            skill_published = True
            os.replace(timeline_stage, timeline_target)
            timeline_published = True
            os.replace(validation_stage, validation_target)
            validation_published = True
            os.replace(temp_name, output_path)
        except Exception:
            import shutil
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
        if skill_backup.exists():
            shutil.rmtree(skill_backup)
    finally:
        review.close()
        if temp_name is not None:
            Path(temp_name).unlink(missing_ok=True)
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
        uses = int(check.execute("SELECT count(*) FROM skill_card_uses").fetchone()[0])
    finally:
        check.close()
    return imported_ids, attempts, uses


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


def _create_schema(
    db: Any, season: str, *, boss: str, timer_max_ms: int,
    review_schema_version: int, skill_use_config_json: str,
) -> None:
    db.execute("""
      CREATE TABLE season_metadata (
        season VARCHAR PRIMARY KEY, boss VARCHAR NOT NULL, schema_version INTEGER NOT NULL,
        created_at TIMESTAMP NOT NULL, exported_at TIMESTAMP NOT NULL,
        battle_timer_max_ms BIGINT NOT NULL,
        review_schema_version INTEGER NOT NULL, correction_policy_version VARCHAR NOT NULL,
        skill_use_inference_config_json VARCHAR NOT NULL
      );
      CREATE TABLE videos (
        video_id VARCHAR PRIMARY KEY, channel_id VARCHAR, channel_name VARCHAR,
        description VARCHAR, score BIGINT, title VARCHAR
      );
      CREATE TABLE teams (
        team_id VARCHAR PRIMARY KEY, video_id VARCHAR NOT NULL,
        start_frame BIGINT NOT NULL, end_frame BIGINT NOT NULL,
        start_video_time_ms BIGINT, end_video_time_ms BIGINT,
        sequence_id VARCHAR NOT NULL, sequence_order INTEGER NOT NULL,
        attempt_type VARCHAR NOT NULL, outcome VARCHAR, battle_time_ms BIGINT,
        entry_hp BIGINT, exit_hp BIGINT, total_hp BIGINT, damage BIGINT
      );
      CREATE TABLE team_members (
        team_id VARCHAR NOT NULL, slot INTEGER NOT NULL, student_id VARCHAR NOT NULL,
        canonical_name VARCHAR NOT NULL, display_name VARCHAR NOT NULL, role VARCHAR NOT NULL,
        level INTEGER, star INTEGER, star_color VARCHAR, star_count INTEGER,
        slot_source VARCHAR NOT NULL,
        PRIMARY KEY (team_id, slot)
      );
      CREATE TABLE skill_card_uses (
        team_id VARCHAR NOT NULL, frame_index BIGINT NOT NULL,
        video_time_ms BIGINT NOT NULL, skill_card_id VARCHAR, character_id VARCHAR
      );
    """)
    now = datetime.now(timezone.utc)
    db.execute(
        "INSERT INTO season_metadata VALUES (?,?,?,?,?,?,?,?,?)",
        [season, boss, REVIEWED_SEASON_SCHEMA_VERSION, now, now, timer_max_ms, review_schema_version,
         f"{CORRECTION_POLICY_VERSION}/{DEFAULT_COST_CORRECTION_RULES.policy_version}",
         skill_use_config_json],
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
                  timeline_dir: Path, skill_dir: Path, diagnostics: list[dict[str, Any]],
                  score_evidence: list[dict[str, Any]]) -> None:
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
        observations=roster_observations, summaries=summaries,
    )
    uses = inference.uses
    timeline_rows: list[list[Any]] = []

    all_counts = Counter(
        str(row["sequence_id"] or f"attempt:{row['attempt']}")
        for row in rows.values()
        if row["is_current"] and row["status"] != "not_a_team"
    )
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
                         timeline_rows=timeline_rows,
                         )
    if db.execute("SELECT count(*) FROM teams WHERE video_id=?", [item.youtube_video_id]).fetchone()[0]:
        _insert_release_video(db, item.youtube_video_id, metadata, loaded, grouped,
                              diagnostics, score_evidence)
        if re.fullmatch(r"[A-Za-z0-9_-]+", item.youtube_video_id) is None:
            raise ValueError(f"Video ID is unsafe for a timeline filename: {item.youtube_video_id!r}")
        _write_video_timeline(timeline_dir / f"{item.youtube_video_id}.parquet", timeline_rows)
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
            team["team_id"] = _team_id(item.youtube_video_id, team["start_frame"], team["end_frame"])
        evidence["video_id"] = item.youtube_video_id
        (skill_dir / f"{item.youtube_video_id}.json").write_text(
            json.dumps(evidence, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8",
        )


def _insert_team(db: Any, join: StudentJoin, video_id: str, sequence_id: str,
                 sequence_kind: str, ordinal: int, review_row: dict[str, Any],
                 summary: Any, team: Any, members: tuple[Any, ...],
                 uses: tuple[Any, ...], *,
                 extra_warnings: Iterable[str] = (), timeline_rows: list[list[Any]]) -> None:
    bounds = (int(team.started_at_frame_index), int(team.ended_at_frame_index))
    team_id = _team_id(video_id, *bounds)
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
        student = join.students[sid]
        star_state = decode_star(star)
        db.execute("INSERT INTO team_members VALUES (?,?,?,?,?,?,?,?,?,?,?)", [
            team_id, assignment.slot_index, sid,
            student.name_en or student.name, student.name, student.role,
            level, star, star_state.color if star_state else None,
            star_state.count if star_state else None, assignment.slot_source,
        ])

    for tick in team.raid_timeline:
        timeline_rows.append([
            team_id, tick.frame_index, tick.video_time_ms, tick.raid_timer_ms,
            tick.boss_remaining_hp, tick.cost_resolved,
            tick.hp_evidence_status, None, None,
        ])
    for use in uses:
        if use.attempt_index != summary.attempt_index or use.team_index != team.segment_index:
            continue
        db.execute("INSERT INTO skill_card_uses VALUES (?,?,?,?,?)", [
            team_id, use.frame_index, use.video_time_ms,
            use.skill_card_id, use.character_id,
        ])


def _team_id(video_id: str, start_frame: int, end_frame: int) -> str:
    payload = f"{video_id}\0{start_frame}\0{end_frame}".encode("utf-8")
    return "team_" + hashlib.sha256(payload).hexdigest()[:24]


def _write_video_timeline(path: Path, rows: list[list[Any]]) -> None:
    """Write one bounded per-video Arrow table directly to Parquet."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    schema = pa.schema([
        ("team_id", pa.string()), ("frame_index", pa.int64()),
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


def _insert_release_video(db: Any, video_id: str, metadata: dict, loaded: Any,
                          groups: dict[str, list[Any]],
                          diagnostics: list[dict[str, Any]],
                          score_evidence: list[dict[str, Any]]) -> None:
    """Resolve public video fields without guessing through score conflicts."""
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
        result_frames = {row[2].result_frame_index for row in group
                         if row[2].result_frame_index is not None}
        for observation in loaded.observations:
            result = observation.result
            if (observation.frame_index in result_frames and result is not None
                    and result.ranking_point is not None):
                score = int(result.ranking_point)
                if sequence_kind == "main":
                    main_scores.append(score)
                observed_detail.append({"sequence_id": sequence_id,
                                        "attempt_type": sequence_kind,
                                        "frame_index": observation.frame_index,
                                        "video_time_ms": observation.video_time_ms,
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

    score_evidence.append({
        "video_id": video_id,
        "title": fields["title"] or None,
        "title_score": title_score,
        "observed_results": observed_detail,
        "published_score": published_score,
        "comparison_policy": "full title score must agree with every observed main result; showcase results excluded",
    })

    db.execute("INSERT INTO videos VALUES (?,?,?,?,?,?)", [
        video_id, fields["channel_id"] or None, fields["channel_name"] or None,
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


__all__ = ["REVIEWED_SEASON_SCHEMA_VERSION", "build_reviewed_season_database"]
