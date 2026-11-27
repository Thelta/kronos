"""Portable, read-only presentations of a season snapshot.

The bundle carries the release database itself (season.duckdb), the skill-card
uses and timelines as one zstd Parquet file per video, and a report
generated from the same database. No source media is copied.
"""
from __future__ import annotations

from datetime import date, datetime
import html
import json
import os
from pathlib import Path
import tempfile
from typing import Any
from urllib.parse import urlencode
import zipfile

from .season_calendar import SEASON_KEY_PATTERN


def _json_default(value: Any) -> str:
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    raise TypeError(f"Unsupported export value: {type(value).__name__}")


def read_snapshot(path: str | Path) -> dict[str, list[dict[str, Any]]]:
    import duckdb

    with duckdb.connect(str(path), read_only=True) as connection:
        names = [r[0] for r in connection.execute(
            "SELECT table_name FROM information_schema.tables "
            "WHERE table_schema = 'main' AND table_type = 'BASE TABLE' ORDER BY table_name"
        ).fetchall()]
        tables = {}
        for name in names:
            quoted = '"' + name.replace('"', '""') + '"'
            result = connection.execute(f"SELECT * FROM {quoted} ORDER BY ALL")
            columns = [column[0] for column in result.description]
            tables[name] = [dict(zip(columns, row)) for row in result.fetchall()]
        return tables


def _team_key(row: dict[str, Any]) -> tuple[Any, ...]:
    if "team_id" in row:
        return (row.get("team_id"),)
    if "start_frame" in row and "end_frame" in row:
        return tuple(row.get(k) for k in ("youtube_video_id", "start_frame", "end_frame"))
    return tuple(row.get(k) for k in ("youtube_video_id", "attempt_index", "team_index"))


def _cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, default=_json_default)
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    return str(value)


def _student_names() -> dict[str, str]:
    """sid -> name for the report; the release itself stores sids only."""
    try:
        from .roster_review.join import load_join
        return {sid: student.name_en or student.name for sid, student in load_join().students.items()}
    except Exception:  # the report is a convenience; never fail a publication over names
        return {}


def _season_row(tables: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """The season's row: ``seasons`` (v6) or ``season_metadata`` (earlier releases)."""
    return (tables.get("seasons") or tables.get("season_metadata") or [{}])[0]


def render_report(tables: dict[str, list[dict[str, Any]]],
                  warnings: list[dict[str, Any]] | None = None,
                  names: dict[str, str] | None = None) -> str:
    e = lambda value: html.escape(_cell(value), quote=True)
    meta = _season_row(tables)
    teams = tables.get("teams", [])
    members: dict[tuple, list[dict]] = {}
    for member in tables.get("team_members", []):
        members.setdefault(_team_key(member), []).append(member)
    sections = []
    for team in teams:
        video = team.get("video_id", team.get("youtube_video_id", ""))
        millis = (team.get("start_video_time_ms") or team.get("started_video_time_ms")
                  or team.get("start_ms") or 0)
        url = "https://www.youtube.com/watch?" + urlencode({"v": video, "t": max(0, int(millis) // 1000)})
        roster = members.get(_team_key(team), [])
        from .roster_review.stars import decode
        display_members = []
        for member in roster:
            state = decode(member.get("star"))
            sid = member.get("sid", member.get("student_id"))
            display_members.append(dict(
                member, sid=sid,
                name=member.get("canonical_name") or (names or {}).get(str(sid)),
                build=member["build"] if "build" in member else state.label if state else None))
        rows = "".join(
            "<tr>" + "".join(f"<td>{e(member.get(field))}</td>" for field in
                            ("slot", "sid", "name", "level", "build")) + "</tr>"
            for member in sorted(display_members, key=lambda m: next(
                (m[key] for key in ("slot", "slot_index") if m.get(key) is not None), 99)))
        details = {k: v for k, v in team.items()
                   if k not in {"video_id", "youtube_video_id", "team_id"}}
        sections.append(
            f'<section><h2><a href="{e(url)}">{e(video)}</a> · '
            f'{e(team.get("sequence_id", team.get("attempt_index")))} / '
            f'Team {e(team.get("sequence_order", team.get("team_index")))}</h2>'
            '<table><thead><tr><th>Slot</th><th>sid</th><th>Student</th>'
            '<th>Level</th><th>Build</th></tr></thead>'
            f'<tbody>{rows}</tbody></table><details><summary>Team details and review</summary>'
            f'<dl>{"".join(f"<dt>{e(k)}</dt><dd>{e(v)}</dd>" for k, v in details.items())}</dl>'
            '</details></section>')
    videos = {row.get("video_id"): row for row in tables.get("videos", [])
              if row.get("video_id") is not None}
    channel_rows = tables.get("video_channels", [])
    video_rows = list(videos.values()) or channel_rows
    video_metadata = "".join(
        "<tr>" + "".join(f"<td>{e(row.get(key))}</td>" for key in
                          (("video_id", "channel_name", "channel_id", "score")
                           if "video_id" in row else
                           ("youtube_video_id", "channel_name", "channel_id"))) + "</tr>"
        for row in video_rows
    )
    warning_rows = "".join(
        f'<li><strong>{e(row.get("video_id"))}</strong> [{e(row.get("code"))}]: '
        f'{e(row.get("message"))}</li>' for row in (warnings or []))
    return ('<!doctype html><html lang="en"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width, initial-scale=1">'
            f'<title>{e(meta.get("label") or meta.get("season", "Season"))} review export</title>'
            '<style>body{font:15px system-ui,sans-serif;margin:0;color:#242424;background:#fff}'
            'main{max-width:1100px;margin:auto;padding:24px}h1{font-size:24px}h2{font-size:18px}'
            'section{border-top:1px solid #ddd;padding:16px 0}a{color:#175b88}'
            'table{border-collapse:collapse;width:100%;display:block;overflow:auto}'
            'th,td{text-align:left;border-bottom:1px solid #ddd;padding:8px;vertical-align:top}'
            'summary{cursor:pointer;margin:12px 0}dl{display:grid;grid-template-columns:minmax(150px,1fr) 3fr;gap:6px}'
            'dd{margin:0;overflow-wrap:anywhere}dt{color:#555}.note{color:#555}'
            '@media print{details{display:block}a{color:inherit}section{break-inside:avoid}}'
            '</style></head><body><main>'
            f'<h1>{e(" · ".join(str(meta[key]) for key in ("label", "season") if meta.get(key)) or "Season")}'
            ' review export</h1>'
            f'<p>{len(videos)} videos · {len(teams)} reviewed teams</p>'
            '<p class="note">Empty values are unknown. Build one–five is yellow stars 1–5; UE30–UE60 is blue stars 1–4. '
            'Partial attempts do not establish complete-run damage totals.</p>'
            + '<section><h2>Validation warnings</h2>'
            + (f'<ul>{warning_rows}</ul>' if warning_rows else '<p>None.</p>')
            + '</section>'
            + '<section><h2>Videos</h2><table><tbody>' + video_metadata + '</tbody></table></section>'
            + ("".join(sections) or '<p>No teams are eligible for publication.</p>')
            + '</main></body></html>')


def write_export_bundle(database: str | Path, output: str | Path) -> Path:
    """Atomically publish one ZIP containing season.duckdb, per-video skill-use Parquet, sidecars and report."""
    from .reviewed_export import SKILL_CARD_USES_DIR, SKILL_INFERENCE_DIR, TIMELINES_DIR, release_files
    database, output = Path(database).resolve(), Path(output).resolve()
    if database == output:
        raise ValueError("Bundle output must differ from the source database")
    tables = read_snapshot(database)
    validation = database.parent / "validation.json"
    warning_rows: list[dict[str, Any]] = []
    if validation.is_file():
        warning_rows = list(json.loads(validation.read_text(encoding="utf-8")).get("warnings", []))
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(dir=output.parent, suffix=".zip", delete=False) as stream:
            temporary = Path(stream.name)
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            meta = _season_row(tables)
            season = str(meta.get("season", "season"))
            # v6 seasons are <REGION>/<DATE>, which becomes two folders.
            prefix = season if SEASON_KEY_PATTERN.fullmatch(season) else season.replace("/", "_").replace("\\", "_")
            schema_version = int(meta.get("schema_version", 0))
            base = f"{prefix}/" if schema_version >= 4 else ""
            archive.writestr(f"{base}report.html", render_report(tables, warning_rows, _student_names()))
            if validation.is_file():
                archive.write(validation, f"{base}validation.json")
            # Per-video files keep their path below the release, so
            # `<folder>/<source>/<video_id>` survives into the archive.
            for timeline in release_files(database.parent / TIMELINES_DIR, ".parquet"):
                archive.write(timeline, base + timeline.relative_to(database.parent).as_posix())
            for diagnostic in release_files(database.parent / SKILL_INFERENCE_DIR, ".json"):
                archive.write(diagnostic, base + diagnostic.relative_to(database.parent).as_posix())
            archive.write(database, f"{base}season.duckdb")
            # v5 keeps skill-card uses beside the database, one Parquet file per
            # video. Parquet is already compressed, so it is stored, not deflated again.
            for uses in release_files(database.parent / SKILL_CARD_USES_DIR, ".parquet"):
                archive.write(uses, base + uses.relative_to(database.parent).as_posix(),
                              compress_type=zipfile.ZIP_STORED)
            archive.writestr(f"{base}README.txt", "Reviewed season export\n\nOpen report.html for the review report.\n"
                             "season.duckdb holds the release tables (seasons, videos, teams, team_members).\n"
                             "seasons.season is <REGION>/<DATE> from plana's raid calendar; videos.season_id points at a video's season.\n"
                             "Skill-card uses are one Parquet file per video in skill_card_uses/<source>/; query them with DuckDB, e.g.\n"
                             "  SELECT * FROM 'skill_card_uses/youtube/<video_id>.parquet'\n"
                             "Per-video timelines are Parquet files in timelines/<source>/.\n"
                             "Skill transitions and evidence are in skill-inference/<source>/.\n"
                             "<source> is the video's videos.source value (youtube).\n"
                             "validation.json contains warnings and exclusions outside the release database.\n"
                             "NULL values are unknown. groggy and extras are reserved.\n")
        os.replace(temporary, output)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return output
