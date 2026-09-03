"""Persistence and segment association for thumbnail analysis evidence."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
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
    :func:`refresh_thumbnail_team_assignments` writes -- ``ordinal_exact_team_count``
    when every team was attached to a segment, ``count_mismatch`` or
    ``no_reconstructable_team`` when none was. ``teams`` is populated in the
    latter cases too, which is the point: a consumer that only wants to know
    *which students appear somewhere in this video* must not lose the whole
    thumbnail just because its team count disagreed with segmentation.
    """

    analysis_id: str
    association_status: str
    teams: tuple[ThumbnailAnalysisTeam, ...]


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


def refresh_thumbnail_team_assignments(connection: Any, analysis_id: str | None = None) -> dict[str, Any]:
    """Re-derive ordinal assignments; differing counts deliberately abstain."""

    _ensure_schema(connection)
    if analysis_id is None:
        row = connection.execute(
            "SELECT analysis_id FROM thumbnail_analysis WHERE is_current ORDER BY created_at DESC LIMIT 1"
        ).fetchone()
        if row is None:
            return {"status": "unavailable", "assigned_team_count": 0}
        analysis_id = str(row[0])
    connection.execute("DELETE FROM thumbnail_team_segment_assignment WHERE analysis_id = ?", [analysis_id])
    team_rows = connection.execute(
        "SELECT team_index FROM thumbnail_teams WHERE analysis_id = ? ORDER BY row_index, column_index, team_index",
        [analysis_id],
    ).fetchall()
    segment_rows = connection.execute(
        "SELECT attempt_index, team_index FROM raid_team_segments ORDER BY started_frame_index, ended_frame_index"
    ).fetchall()
    if not team_rows:
        status = "no_reconstructable_team"
    elif len(team_rows) != len(segment_rows):
        status = "count_mismatch"
    else:
        connection.executemany(
            "INSERT INTO thumbnail_team_segment_assignment VALUES (?, ?, ?, ?, ?)",
            [[analysis_id, int(team[0]), int(segment[0]), int(segment[1]), "ordinal_exact_team_count"]
             for team, segment in zip(team_rows, segment_rows, strict=True)],
        )
        status = "ordinal_exact_team_count"
    detail = json.dumps({"thumbnail_team_count": len(team_rows), "segment_count": len(segment_rows)}, sort_keys=True)
    connection.execute(
        "UPDATE thumbnail_analysis SET association_status = ?, association_json = ? WHERE analysis_id = ?",
        [status, detail, analysis_id],
    )
    return {"status": status, "assigned_team_count": len(team_rows) if status == "ordinal_exact_team_count" else 0,
            "thumbnail_team_count": len(team_rows), "segment_count": len(segment_rows)}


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

    Companion to :func:`load_thumbnail_team_assignments`, which by construction
    returns nothing for the ~half of the corpus whose team count did not match
    the segment count. Those videos still carry real recognitions, so a caller
    building a video-wide candidate pool reads them from here and takes the
    per-segment attachment from the assignment reader.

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
            "SELECT analysis_id, association_status FROM thumbnail_analysis WHERE is_current"
        ).fetchone()
        if header is None:
            return None
        analysis_id = str(header[0])
        slots_by_team = _load_current_slots(connection)
        # Reading order, matching the order `refresh_thumbnail_team_assignments`
        # zips against segments, so team k here is the team L1 would attach to
        # segment k. Consumers must not re-derive that order themselves.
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
          PRIMARY KEY (analysis_id, team_index)
        );
    """)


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
