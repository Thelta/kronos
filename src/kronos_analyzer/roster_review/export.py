"""Snapshot the open review connection, then build a portable reviewed export."""
from __future__ import annotations

from pathlib import Path
import tempfile
from types import SimpleNamespace
from typing import Any


def reviewed_graph_context(connection: Any, video_id: str, join: Any):
    """Use the exporter's same current/reattached review interpretation."""
    from ..reviewed_export import _review_rows
    from .slots import SlotAssignment, assign_role_slots
    rosters, sequences = {}, {}
    for bounds, row in _review_rows(connection, video_id).items():
        if not row["is_current"] or row["needs_rereview"]:
            continue
        if row["sequence_id"]:
            sequences[bounds] = SimpleNamespace(sequence_id=row["sequence_id"],
                                                sequence_kind=row["sequence_kind"])
        if row["status"] not in {"confirmed", "corrected"}:
            continue
        members = connection.execute(
            "SELECT sid,slot_index,slot_source FROM truth_member WHERE seq=? ORDER BY slot_index,sid",
            [row["seq"]]).fetchall()
        if not members:
            continue
        assignments = [SlotAssignment(str(sid), int(slot or index), source or "form")
                       for index, (sid, slot, source) in enumerate(members, start=1)]
        if assign_role_slots(assignments, {str(sid): join.role(str(sid)) for sid, _, _ in members}).issues:
            continue
        rosters[bounds] = tuple(str(sid) for sid, _, _ in members)
    return rosters, sequences


def snapshot_review(connection: Any, output: Path) -> None:
    """Caller holds its connection lock; the original database is never changed."""
    if output.exists():
        raise ValueError("Review snapshot destination must not exist")
    database = connection.execute("SELECT current_database()").fetchone()[0]
    source = '"' + database.replace('"', '""') + '"'
    destination = str(output).replace("'", "''")
    connection.execute(f"ATTACH '{destination}' AS review_export_snapshot (READ_WRITE)")
    try:
        connection.execute(f"COPY FROM DATABASE {source} TO review_export_snapshot")
    finally:
        connection.execute("DETACH review_export_snapshot")


def create_review_bundle(data: Any, season: str, output: Path, *, progress=None) -> None:
    from ..season_database import SeasonVideoInput, build_season_database
    from ..season_export_bundle import write_export_bundle

    season = season.strip()
    if not season or len(season) > 80:
        raise ValueError("Enter a season name of 1–80 characters")
    with tempfile.TemporaryDirectory(prefix="kronos-review-export-") as directory:
        root = Path(directory)
        snapshot = root / "review.duckdb"
        if progress:
            progress("Snapshotting review decisions")
        with data.lock:
            snapshot_review(data.connection, snapshot)
            sources = data.connection.execute(
                "SELECT video_id, source_path FROM video ORDER BY video_id").fetchall()
        result = build_season_database(
            season,
            [SeasonVideoInput(video, path) for video, path in sources if path],
            output_path=root / "season.duckdb", review_store=snapshot,
            student_join=data.join, progress=progress,
            discovery_path=getattr(data, "discovery_db", None),
        )
        if progress:
            progress("Packaging database, JSON, CSV, and HTML")
        write_export_bundle(result.output_path, output)
