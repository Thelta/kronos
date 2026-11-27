"""Persistence and segment association for thumbnail analysis evidence."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import shutil
from typing import Any
from uuid import uuid4

from .thumbnail_analysis import (
    ThumbnailAnalysisArtifact,
    ThumbnailAnalysisSlot,
    ThumbnailAnalysisTeam,
    validate_thumbnail_analysis_artifact,
)

REQUIRED_TABLES = frozenset({
    "thumbnail_analysis", "thumbnail_teams", "thumbnail_team_slots",
    "thumbnail_team_segment_assignment",
})


@dataclass(frozen=True, slots=True)
class ThumbnailAnalysisSummary:
    """The current thumbnail analysis of one L1 artifact, assignment aside.

    ``association_status`` is the same vocabulary
    :func:`refresh_thumbnail_team_assignments` writes --
    ``roster_overlap_complete`` when every segment got a team and every team
    was used,
    ``roster_overlap_partial`` when some were, ``roster_overlap_none`` or
    ``no_reconstructable_team`` when none was. ``teams`` is populated in every
    case, which is the point: a consumer that only wants to know *which
    students appear somewhere in this video* must not lose the whole thumbnail
    just because some of its teams could not be tied to a segment.
    """

    analysis_id: str
    association_status: str
    teams: tuple[ThumbnailAnalysisTeam, ...]
    # Parsed ``association_json``: per-segment overlap, margin, reason and
    # order flag, plus which segments each team covers.
    association: dict[str, Any] = field(default_factory=dict)


def attach_thumbnail_analysis(path: str | Path, artifact: ThumbnailAnalysisArtifact) -> dict[str, Any]:
    """Atomically attach immutable thumbnail evidence to one L1 artifact.

    The canonical video artifact is copied and replaced only after all raw
    evidence and its re-derived assignments have been committed.
    """

    validate_thumbnail_analysis_artifact(artifact)
    target = Path(path).expanduser().resolve()
    if not target.is_file():
        raise FileNotFoundError(f"Analysis artifact was not found: {target}")
    staging = target.with_name(f".{target.name}.{uuid4().hex}.thumbnail.tmp")
    shutil.copy2(target, staging)
    try:
        import duckdb

        connection = duckdb.connect(str(staging))
        try:
            connection.execute("BEGIN")
            _ensure_schema(connection)
            connection.execute("UPDATE thumbnail_analysis SET is_current = FALSE WHERE is_current")
            connection.execute(
                """INSERT INTO thumbnail_analysis VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                [artifact.analysis_id, artifact.artifact_version, artifact.video_id,
                 artifact.source_image_path, artifact.source_image_sha256, artifact.image_width,
                 artifact.image_height, artifact.created_at, artifact.analysis_status,
                 json.dumps(artifact.analyzer_config, ensure_ascii=False),
                 json.dumps(artifact.model_provenance, ensure_ascii=False), "pending", "{}", True],
            )
            _insert_teams(connection, artifact)
            outcome = refresh_thumbnail_team_assignments(connection, artifact.analysis_id)
            connection.execute("COMMIT")
        except BaseException:
            connection.execute("ROLLBACK")
            raise
        finally:
            connection.close()
        os.replace(staging, target)
    finally:
        staging.unlink(missing_ok=True)
    return outcome


def ensure_thumbnail_schema(connection: Any) -> None:
    """Create the independent thumbnail evidence tables on a canonical L1 DB."""

    _ensure_schema(connection)


def refresh_thumbnail_team_assignments(
    connection: Any, analysis_id: str | None = None, *, config: Any = None, join: Any = None,
) -> dict[str, Any]:
    """Re-derive thumbnail team -> segment links by roster overlap.

    Each segment takes the thumbnail team whose students overlap most with
    the roster L1 observed for it (see :mod:`.roster_matching`), so one
    team may cover several segments. Layout and reading order play no part in
    the choice; a segment whose played order disagrees with the thumbnail's
    reading order is flagged. A segment with no roster evidence, or whose best
    team is weak or tied, stays unassigned. ``association_json`` records why,
    per segment and per team.
    """

    from .roster_matching import METHOD, match_teams_to_segments, read_segment_rosters

    _ensure_schema(connection)
    if analysis_id is None:
        row = connection.execute(
            "SELECT analysis_id FROM thumbnail_analysis WHERE is_current ORDER BY created_at DESC LIMIT 1"
        ).fetchone()
        if row is None:
            return {"status": "unavailable", "assigned_team_count": 0, "assigned_segment_count": 0}
        analysis_id = str(row[0])
    connection.execute("DELETE FROM thumbnail_team_segment_assignment WHERE analysis_id = ?", [analysis_id])
    team_rows = connection.execute(
        """SELECT t.team_index,
                  list(s.student_id) FILTER (WHERE s.state = 'recognized' AND s.student_id IS NOT NULL)
           FROM thumbnail_teams t
           LEFT JOIN thumbnail_team_slots s ON s.analysis_id = t.analysis_id AND s.team_index = t.team_index
           WHERE t.analysis_id = ?
           GROUP BY t.team_index, t.row_index, t.column_index
           ORDER BY t.row_index, t.column_index, t.team_index""", [analysis_id]).fetchall()
    team_students = {int(row[0]): frozenset(str(sid) for sid in (row[1] or ()) if sid is not None)
                     for row in team_rows}
    reading_order = [int(row[0]) for row in team_rows]
    kwargs = {"config": config} if config is not None else {}
    rosters = read_segment_rosters(connection, join=join, **kwargs)
    detail: dict[str, Any] = {
        "method": METHOD, "thumbnail_team_count": len(team_students), "segment_count": len(rosters),
        "order_mismatch": False,
    }
    assigned: dict[int, int] = {}
    if not team_students:
        status = "no_reconstructable_team"
    else:
        result = match_teams_to_segments(team_students, [roster.students for roster in rosters], **kwargs,
                                       reading_order=reading_order)
        assigned = result.assigned
        if not assigned:
            status = "roster_overlap_none"
        elif len(assigned) == len(rosters) and set(assigned.values()) == set(team_students):
            status = "roster_overlap_complete"
        else:
            status = "roster_overlap_partial"
        if assigned:
            connection.executemany(
                "INSERT INTO thumbnail_team_segment_assignment VALUES (?, ?, ?, ?, ?)",
                [[analysis_id, team, rosters[column].attempt_index, rosters[column].team_index, METHOD]
                 for column, team in sorted(assigned.items())],
            )
        detail["order_mismatch"] = result.order_mismatch
        detail["segments"] = [
            {"attempt_index": rosters[d.segment].attempt_index,
             "team_index_in_attempt": rosters[d.segment].team_index,
             "card_students": len(rosters[d.segment].card_students),
             "select_students": len(rosters[d.segment].select_students),
             "thumbnail_team_index": d.team, "reason": d.reason, "overlap": d.overlap, "margin": d.margin,
             "candidates": [list(candidate) for candidate in d.candidates],
             "reading_rank": d.reading_rank, "play_rank": d.play_rank, "order_mismatch": d.order_mismatch}
            for d in result.segments
        ]
        segments_by_team: dict[int, list[list[int]]] = defaultdict(list)
        for column, team in sorted(assigned.items()):
            segments_by_team[team].append([rosters[column].attempt_index, rosters[column].team_index])
        detail["teams"] = [
            {"team_index": team, "recognized_students": len(team_students[team]),
             "reading_position": reading_order.index(team), "segments": segments_by_team.get(team, []),
             "reason": ("assigned" if team in segments_by_team
                        else "no_recognized_students" if not team_students[team] else "unmatched")}
            for team in sorted(team_students)
        ]
    detail["assigned_segment_count"] = len(assigned)
    detail["assigned_team_count"] = len(set(assigned.values()))
    connection.execute(
        "UPDATE thumbnail_analysis SET association_status = ?, association_json = ? WHERE analysis_id = ?",
        [status, json.dumps(detail, sort_keys=True), analysis_id],
    )
    return {"status": status, "assigned_team_count": detail["assigned_team_count"],
            "assigned_segment_count": len(assigned), "order_mismatch": detail["order_mismatch"],
            "thumbnail_team_count": len(team_students), "segment_count": len(rosters)}


def load_thumbnail_team_assignments(path: str | Path) -> dict[tuple[int, int], ThumbnailAnalysisTeam]:
    """Read current thumbnail evidence keyed by normalized segment identity."""

    import duckdb

    connection = duckdb.connect(str(Path(path).expanduser().resolve()), read_only=True)
    try:
        if not REQUIRED_TABLES <= _table_names(connection):
            return {}
        rows = connection.execute(
            """SELECT a.attempt_index, a.team_index_in_attempt, t.analysis_id, t.team_index,
                      t.row_index, t.column_index, t.bounds_left, t.bounds_top, t.bounds_right,
                      t.bounds_bottom, t.status
               FROM thumbnail_team_segment_assignment a
               JOIN thumbnail_teams t ON t.analysis_id = a.analysis_id AND t.team_index = a.team_index
               JOIN thumbnail_analysis h ON h.analysis_id = a.analysis_id
               WHERE h.is_current
               ORDER BY a.attempt_index, a.team_index_in_attempt"""
        ).fetchall()
        slots_by_team = _load_current_slots(connection)
        return {
            (int(row[0]), int(row[1])): ThumbnailAnalysisTeam(
                team_index=int(row[3]), row_index=int(row[4]), column_index=int(row[5]),
                bounds=(float(row[6]), float(row[7]), float(row[8]), float(row[9])),
                status=str(row[10]), slots=tuple(slots_by_team[(str(row[2]), int(row[3]))]),
            )
            for row in rows
        }
    finally:
        connection.close()


def load_thumbnail_analysis(path: str | Path) -> ThumbnailAnalysisSummary | None:
    """Every team the current analysis reconstructed, ignoring segment assignment.

    Companion to :func:`load_thumbnail_team_assignments`, which returns only
    the teams L1 could confidently tie to a segment. Unassigned teams still
    carry real recognitions, so a caller building a video-wide candidate pool
    reads them from here and takes the per-segment attachment from the
    assignment reader.

    Returns ``None`` -- distinct from a summary with no teams -- when the
    artifact predates the thumbnail schema, so "never analysed" cannot be
    mistaken for "analysed, found nothing".
    """

    import duckdb

    connection = duckdb.connect(str(Path(path).expanduser().resolve()), read_only=True)
    try:
        if not REQUIRED_TABLES <= _table_names(connection):
            return None
        header = connection.execute(
            "SELECT analysis_id, association_status, association_json FROM thumbnail_analysis WHERE is_current"
        ).fetchone()
        if header is None:
            return None
        analysis_id = str(header[0])
        slots_by_team = _load_current_slots(connection)
        # Display order only. Position here says nothing about which segment a
        # team belongs to -- thumbnail layouts vary -- so consumers take that
        # from `load_thumbnail_team_assignments`, never from this order.
        teams = tuple(
            ThumbnailAnalysisTeam(
                team_index=int(row[0]), row_index=int(row[1]), column_index=int(row[2]),
                bounds=(float(row[3]), float(row[4]), float(row[5]), float(row[6])),
                status=str(row[7]), slots=tuple(slots_by_team[(analysis_id, int(row[0]))]),
            )
            for row in connection.execute(
                """SELECT team_index, row_index, column_index, bounds_left, bounds_top,
                          bounds_right, bounds_bottom, status
                   FROM thumbnail_teams WHERE analysis_id = ?
                   ORDER BY row_index, column_index, team_index""", [analysis_id]).fetchall()
        )
        return ThumbnailAnalysisSummary(
            analysis_id=analysis_id,
            association_status=str(header[1]),
            teams=teams,
            association=json.loads(header[2] or "{}"),
        )
    finally:
        connection.close()


def _table_names(connection: Any) -> set[str]:
    return {row[0] for row in connection.execute("SHOW TABLES").fetchall()}


def _load_current_slots(connection: Any) -> dict[tuple[str, int], list[ThumbnailAnalysisSlot]]:
    """Slots of every team on the current analysis, keyed ``(analysis_id, team_index)``."""
    slots_by_team: dict[tuple[str, int], list[ThumbnailAnalysisSlot]] = defaultdict(list)
    for row in connection.execute(
        """SELECT s.analysis_id, s.team_index, s.slot_index, s.state, s.character_id, s.student_id,
                  s.identity_resolution_status, s.identity_resolution_method, s.box_x1, s.box_y1,
                  s.box_x2, s.box_y2, s.detection_index, s.detection_strength, s.yolo_confidence,
                  s.empty_probability, s.similarity, s.similarity_margin, s.accepted, s.rejection_reason,
                  s.star_state, s.star_color, s.star_value, s.star_confidence, s.star_margin,
                  s.top_matches_json, s.star_predictions_json
           FROM thumbnail_team_slots s
           JOIN thumbnail_analysis h ON h.analysis_id = s.analysis_id
           WHERE h.is_current ORDER BY s.team_index, s.slot_index"""
    ).fetchall():
        box = tuple(int(value) for value in row[8:12]) if row[8] is not None else None
        slots_by_team[(str(row[0]), int(row[1]))].append(ThumbnailAnalysisSlot(
            slot_index=int(row[2]), state=str(row[3]), character_id=row[4], student_id=row[5],
            identity_resolution_status=str(row[6]), identity_resolution_method=row[7], box=box,
            detection_index=row[12], detection_strength=row[13], yolo_confidence=row[14],
            empty_probability=row[15], similarity=row[16], similarity_margin=row[17], accepted=bool(row[18]),
            rejection_reason=row[19], star_state=row[20], star_color=row[21], star_value=row[22],
            star_confidence=row[23], star_margin=row[24], top_matches=tuple(json.loads(row[25])),
            star_predictions=tuple(json.loads(row[26])),
        ))
    return slots_by_team


def _ensure_schema(connection: Any) -> None:
    connection.execute("""
        CREATE TABLE IF NOT EXISTS thumbnail_analysis (
          analysis_id VARCHAR PRIMARY KEY, artifact_version INTEGER NOT NULL, video_id VARCHAR NOT NULL,
          source_image_path VARCHAR NOT NULL, source_image_sha256 VARCHAR NOT NULL,
          image_width INTEGER NOT NULL, image_height INTEGER NOT NULL, created_at VARCHAR NOT NULL,
          analysis_status VARCHAR NOT NULL, analyzer_config_json VARCHAR NOT NULL,
          model_provenance_json VARCHAR NOT NULL, association_status VARCHAR NOT NULL,
          association_json VARCHAR NOT NULL, is_current BOOLEAN NOT NULL
        );
        CREATE TABLE IF NOT EXISTS thumbnail_teams (
          analysis_id VARCHAR NOT NULL, team_index INTEGER NOT NULL, row_index INTEGER NOT NULL,
          column_index INTEGER NOT NULL, bounds_left DOUBLE NOT NULL, bounds_top DOUBLE NOT NULL,
          bounds_right DOUBLE NOT NULL, bounds_bottom DOUBLE NOT NULL, status VARCHAR NOT NULL,
          PRIMARY KEY (analysis_id, team_index)
        );
        CREATE TABLE IF NOT EXISTS thumbnail_team_slots (
          analysis_id VARCHAR NOT NULL, team_index INTEGER NOT NULL, slot_index INTEGER NOT NULL,
          state VARCHAR NOT NULL, character_id VARCHAR, student_id VARCHAR,
          identity_resolution_status VARCHAR NOT NULL, identity_resolution_method VARCHAR,
          box_x1 INTEGER, box_y1 INTEGER, box_x2 INTEGER, box_y2 INTEGER, detection_index INTEGER,
          detection_strength VARCHAR, yolo_confidence DOUBLE, empty_probability DOUBLE, similarity DOUBLE,
          similarity_margin DOUBLE, accepted BOOLEAN NOT NULL, rejection_reason VARCHAR, star_state VARCHAR,
          star_color VARCHAR, star_value INTEGER, star_confidence DOUBLE, star_margin DOUBLE,
          top_matches_json VARCHAR NOT NULL, star_predictions_json VARCHAR NOT NULL,
          PRIMARY KEY (analysis_id, team_index, slot_index),
          CHECK (slot_index BETWEEN 0 AND 5),
          CHECK (state IN ('recognized', 'empty', 'unresolved', 'missing'))
        );
        CREATE TABLE IF NOT EXISTS thumbnail_team_segment_assignment (
          analysis_id VARCHAR NOT NULL, team_index INTEGER NOT NULL, attempt_index INTEGER NOT NULL,
          team_index_in_attempt INTEGER NOT NULL, method VARCHAR NOT NULL,
          PRIMARY KEY (analysis_id, attempt_index, team_index_in_attempt)
        );
    """)
    _migrate_assignment_key(connection)


def _migrate_assignment_key(connection: Any) -> None:
    """Re-key assignments on the segment so one team may cover several segments.

    Artifacts written before roster-overlap matching keyed this table on the
    thumbnail team. Every old row is still unique per segment (the old rule
    was one-to-one), so rows are carried over rather than dropped.
    """
    row = connection.execute(
        """SELECT constraint_column_names FROM duckdb_constraints()
           WHERE table_name = 'thumbnail_team_segment_assignment' AND constraint_type = 'PRIMARY KEY'"""
    ).fetchone()
    if row is None or list(row[0]) != ["analysis_id", "team_index"]:
        return
    connection.execute("ALTER TABLE thumbnail_team_segment_assignment RENAME TO thumbnail_team_segment_assignment_v1")
    connection.execute("""
        CREATE TABLE thumbnail_team_segment_assignment (
          analysis_id VARCHAR NOT NULL, team_index INTEGER NOT NULL, attempt_index INTEGER NOT NULL,
          team_index_in_attempt INTEGER NOT NULL, method VARCHAR NOT NULL,
          PRIMARY KEY (analysis_id, attempt_index, team_index_in_attempt)
        )""")
    connection.execute("INSERT INTO thumbnail_team_segment_assignment SELECT * FROM thumbnail_team_segment_assignment_v1")
    connection.execute("DROP TABLE thumbnail_team_segment_assignment_v1")


def _insert_teams(connection: Any, artifact: ThumbnailAnalysisArtifact) -> None:
    team_rows = [
        [artifact.analysis_id, team.team_index, team.row_index, team.column_index, *team.bounds, team.status]
        for team in artifact.teams
    ]
    if team_rows:
        connection.executemany(
            "INSERT INTO thumbnail_teams VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", team_rows,
        )
    rows = []
    for team in artifact.teams:
        for slot in team.slots:
            box = list(slot.box) if slot.box is not None else [None, None, None, None]
            rows.append([artifact.analysis_id, team.team_index, slot.slot_index, slot.state, slot.character_id,
                         slot.student_id, slot.identity_resolution_status, slot.identity_resolution_method, *box,
                         slot.detection_index, slot.detection_strength, slot.yolo_confidence, slot.empty_probability,
                         slot.similarity, slot.similarity_margin, slot.accepted, slot.rejection_reason, slot.star_state,
                         slot.star_color, slot.star_value, slot.star_confidence, slot.star_margin,
                         json.dumps(slot.top_matches), json.dumps(slot.star_predictions)])
    if rows:
        connection.executemany(
            """INSERT INTO thumbnail_team_slots VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""", rows)


__all__ = ["ThumbnailAnalysisSummary", "attach_thumbnail_analysis", "ensure_thumbnail_schema",
           "load_thumbnail_analysis", "load_thumbnail_team_assignments",
           "refresh_thumbnail_team_assignments"]
