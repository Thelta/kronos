"""Generate an interactive HP/cost graph from a Plana-stats DuckDB database.

Usage:
    uv run python tools/generate_raid_graph.py outputs/plana-stats/RAID_01.duckdb
    uv run python tools/generate_raid_graph.py season.duckdb --video-id raid_01 --output raid_01.html
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Sequence

import duckdb


REQUIRED_COLUMNS = {
    "youtube_video_id",
    "timer_ms",
    "frame_index",
    "attempt_index",
    "team_index",
    "normalized_remaining_hp",
    "cost",
    "hp_evidence_status",
    "timer_text",
}


class GraphGenerationError(RuntimeError):
    """Raised when a database cannot produce the requested graph."""


def _nice_hp_ceiling(maximum: int) -> int:
    if maximum <= 0:
        return 1
    magnitude = 10 ** max(0, math.floor(math.log10(maximum)) - 1)
    return int(math.ceil(maximum / magnitude) * magnitude)


def _script_json(value: Any) -> str:
    # Prevent database text from ending the script element.
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")


def _validate_schema(connection: duckdb.DuckDBPyConnection, database_path: Path) -> int:
    tables = {row[0] for row in connection.execute("SHOW TABLES").fetchall()}
    # v6 releases keep one `seasons` row per season; earlier databases one `season_metadata` row.
    metadata_table = "seasons" if "seasons" in tables else "season_metadata"
    if metadata_table not in tables:
        raise GraphGenerationError("the database has no seasons or season_metadata table")

    version = connection.execute(f"SELECT max(schema_version) FROM {metadata_table}").fetchone()
    version = int(version[0]) if version and version[0] is not None else -1
    if version >= 4:
        if not {"videos", "teams"}.issubset(tables):
            raise GraphGenerationError("the release database is missing videos or teams")
        if not (database_path.parent / "timelines").is_dir():
            raise GraphGenerationError("the release database has no timelines directory")
        return version
    if "timeline_ticks" not in tables:
        raise GraphGenerationError("the database has no timeline_ticks table")

    columns = {row[0] for row in connection.execute("DESCRIBE timeline_ticks").fetchall()}
    required = set(REQUIRED_COLUMNS)
    if "resolved_cost" in columns:
        required -= {"cost", "attempt_index", "team_index"}
        required |= {"resolved_cost", "source_attempt_index", "source_team_index"}
    missing = sorted(required - columns)
    if missing:
        raise GraphGenerationError(
            "timeline_ticks is missing required columns: " + ", ".join(missing)
        )
    metadata = connection.execute(
        "SELECT schema_version, raid_timer_max_ms FROM season_metadata"
    ).fetchone()
    if metadata is None or metadata[0] not in {2, 3} or metadata[1] is None:
        raise GraphGenerationError("the database is not a supported Plana-stats schema-v2/v3 season database")
    return version


def _select_video_id(
    connection: duckdb.DuckDBPyConnection,
    requested_video_id: str | None,
    *, release: bool = False,
) -> str:
    video_ids = [
        str(row[0])
        for row in connection.execute(
            "SELECT video_id FROM videos ORDER BY video_id" if release else
            """
            SELECT DISTINCT youtube_video_id
            FROM timeline_ticks
            WHERE youtube_video_id IS NOT NULL
            ORDER BY youtube_video_id
            """
        ).fetchall()
    ]
    if not video_ids:
        raise GraphGenerationError("timeline_ticks contains no video IDs")
    if requested_video_id is not None:
        if requested_video_id not in video_ids:
            raise GraphGenerationError(
                f"video ID {requested_video_id!r} was not found; available IDs: "
                + ", ".join(video_ids)
            )
        return requested_video_id
    if len(video_ids) > 1:
        raise GraphGenerationError(
            "the database contains multiple videos; pass --video-id with one of: "
            + ", ".join(video_ids)
        )
    return video_ids[0]


def generate_graph(
    database_path: Path,
    output_path: Path | None = None,
    video_id: str | None = None,
) -> tuple[Path, str, int]:
    """Generate a standalone HTML graph and return output path, video ID, row count."""
    database_path = database_path.resolve()
    if not database_path.is_file():
        raise GraphGenerationError(f"database does not exist: {database_path}")

    try:
        connection = duckdb.connect(str(database_path), read_only=True)
    except duckdb.Error as exc:
        raise GraphGenerationError(f"could not open database: {exc}") from exc

    try:
        version = _validate_schema(connection, database_path)
        release = version >= 4
        selected_video_id = _select_video_id(connection, video_id, release=release)
        if release:
            timer_max_ms = int(connection.execute(
                "SELECT s.battle_timer_max_ms FROM seasons s JOIN videos v USING (season_id) "
                "WHERE v.video_id = ?", [selected_video_id]
            ).fetchone()[0] if version >= 6 else connection.execute(
                "SELECT battle_timer_max_ms FROM season_metadata"
            ).fetchone()[0])
            # timelines/<source>/<id>.parquet; v4 and earlier v5 releases keep a flat timelines/<id>.parquet.
            has_source = "source" in {row[0] for row in connection.execute("DESCRIBE videos").fetchall()}
            source = connection.execute(
                "SELECT CAST(source AS VARCHAR) FROM videos WHERE video_id = ?", [selected_video_id]
            ).fetchone()[0] if has_source else None
            timelines = database_path.parent / "timelines"
            timeline = timelines / source / f"{selected_video_id}.parquet" if source else None
            if timeline is None or not timeline.is_file():
                timeline = timelines / f"{selected_video_id}.parquet"
            if not timeline.is_file():
                raise GraphGenerationError(f"timeline file is missing for video ID {selected_video_id!r}")
            rows = [list(row) for row in connection.execute("""
                SELECT p.battle_timer_ms, p.frame_index, t.sequence_id, t.sequence_order,
                       p.normalized_hp, p.resolved_cost, p.hp_evidence, NULL,
                       NULL, NULL, NULL, NULL, t.sequence_id
                FROM read_parquet(?) p JOIN teams t USING(team_id)
                WHERE p.battle_timer_ms IS NOT NULL
                ORDER BY p.frame_index
            """, [str(timeline)]).fetchall()]
        else:
            timer_max_ms = int(connection.execute(
                "SELECT raid_timer_max_ms FROM season_metadata"
            ).fetchone()[0])
            columns = {row[0] for row in connection.execute("DESCRIBE timeline_ticks").fetchall()}
            reviewed = "resolved_cost" in columns
            attempt = "source_attempt_index" if reviewed else "attempt_index"
            team = "source_team_index" if reviewed else "team_index"
            cost = "resolved_cost" if reviewed else "cost"
            extra = (", raw_gauge_cost, cost_source, cost_correction_reason, raw_badge_cost, sequence_id"
                     if reviewed else "")
            rows = [list(row) for row in connection.execute(
                f"""
                SELECT timer_ms, frame_index, {attempt}, {team}, normalized_remaining_hp,
                       {cost}, hp_evidence_status, timer_text {extra}
                FROM timeline_ticks
                WHERE youtube_video_id = ? AND timer_ms IS NOT NULL
                ORDER BY frame_index
                """, [selected_video_id]).fetchall()]
        invalid_timer = next((row for row in rows if int(row[0]) < 0 or int(row[0]) > timer_max_ms), None)
        if invalid_timer is not None:
            raise GraphGenerationError(
                f"resolved timer {invalid_timer[0]}ms is outside the configured 0..{timer_max_ms}ms range"
            )
    except duckdb.Error as exc:
        raise GraphGenerationError(f"could not read timeline_ticks: {exc}") from exc
    finally:
        connection.close()

    if not rows:
        raise GraphGenerationError(
            f"video ID {selected_video_id!r} has no timeline ticks with an in-game timer"
        )

    hp_values = [int(row[4]) for row in rows if row[4] is not None]
    if not hp_values:
        raise GraphGenerationError(f"video ID {selected_video_id!r} has no normalized HP values")
    cost_values = [float(row[5]) for row in rows if row[5] is not None]
    cost_values.extend(float(row[8]) for row in rows if len(row) > 8 and row[8] is not None)

    config = {
        "title": f"{selected_video_id} — remaining HP and cost",
        "description": (
            "Chronological team segments plotted against their descending in-game raid "
            "timers. Hover over the graph to inspect individual timeline ticks."
        ),
        "videoId": selected_video_id,
        "database": database_path.name,
        "hpMaximum": _nice_hp_ceiling(max(hp_values)),
        "costMinimum": math.floor(min([-5, *cost_values])),
        "costMaximum": math.ceil(max([11, *cost_values])),
        "timerMaximumMs": timer_max_ms,
    }

    template_path = Path(__file__).with_name("templates") / "raid_hp_cost_graph.html"
    try:
        document = template_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise GraphGenerationError(f"could not read graph template: {exc}") from exc
    document = document.replace("__CHART_CONFIG__", _script_json(config))
    document = document.replace("__CHART_DATA__", _script_json(rows))

    if output_path is None:
        output_path = database_path.with_name(f"{database_path.stem}.hp-cost.html")
    else:
        output_path = output_path.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(document, encoding="utf-8")
    return output_path, selected_video_id, len(rows)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Generate a standalone interactive remaining-HP and cost graph from the "
            "timeline_ticks table in a Plana-stats DuckDB database."
        )
    )
    parser.add_argument("database", type=Path, help="Path to the Plana-stats DuckDB file")
    parser.add_argument(
        "--video-id",
        help="youtube_video_id to graph (required only when the database has multiple videos)",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="Output HTML path (default: <database-name>.hp-cost.html beside the database)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        output_path, video_id, row_count = generate_graph(
            args.database,
            output_path=args.output,
            video_id=args.video_id,
        )
    except GraphGenerationError as exc:
        _parser().error(str(exc))
    print(f"Generated {output_path} ({video_id}, {row_count} ticks)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
