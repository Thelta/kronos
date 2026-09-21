"""Portable, read-only presentations of a season snapshot.

All formats are generated from the same database. CSV retains relational
tables; JSON also nests members under teams. No source media is copied.
"""
from __future__ import annotations

import csv
from datetime import date, datetime
import html
import io
import json
import os
from pathlib import Path
import tempfile
from typing import Any
from urllib.parse import urlencode
import zipfile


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


def dataset_json(tables: dict[str, list[dict[str, Any]]]) -> str:
    members: dict[tuple, list[dict]] = {}
    for member in tables.get("team_members", []):
        members.setdefault(_team_key(member), []).append(member)
    payload = dict(tables)
    payload["teams"] = [dict(team, members=members.get(_team_key(team), []))
                        for team in tables.get("teams", [])]
    # Analysis-schema v2/v3 snapshots kept metadata in satellite tables. Keep
    # those presentations readable even though release-schema v4 stores the
    # fields directly on videos.
    descriptions = {row["youtube_video_id"]: row["description"] for row in tables.get("video_descriptions", [])}
    scores = {row["youtube_video_id"]: row["score"] for row in tables.get("title_scores", [])}
    channels = {row["youtube_video_id"]: {key: row[key] for key in ("channel_id", "channel_name")}
                for row in tables.get("video_channels", [])}
    if descriptions or scores or channels:
        payload["videos"] = [
            dict(row, **channels.get(row.get("youtube_video_id"), {}),
                 **({"description": descriptions[row["youtube_video_id"]]}
                    if row.get("youtube_video_id") in descriptions else {}),
                 **({"title_score": scores[row["youtube_video_id"]]}
                    if row.get("youtube_video_id") in scores else {}))
            for row in tables.get("videos", [])
        ]
    return json.dumps(payload, ensure_ascii=False, indent=2,
                      default=_json_default, allow_nan=False) + "\n"


def _cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, default=_json_default)
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    return str(value)


def render_report(tables: dict[str, list[dict[str, Any]]],
                  warnings: list[dict[str, Any]] | None = None) -> str:
    e = lambda value: html.escape(_cell(value), quote=True)
    meta = (tables.get("season_metadata") or [{}])[0]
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
            display_members.append(dict(member, star=state.label if state else None))
        rows = "".join(
            "<tr>" + "".join(f"<td>{e(member.get(field))}</td>" for field in
                            ("slot", "student_id", "canonical_name", "level", "star", "slot_source")) + "</tr>"
            for member in sorted(display_members, key=lambda m: m.get("slot", m.get("slot_index")) or 99))
        details = {k: v for k, v in team.items()
                   if k not in {"video_id", "youtube_video_id", "team_id"}}
        sections.append(
            f'<section><h2><a href="{e(url)}">{e(video)}</a> · '
            f'{e(team.get("sequence_id", team.get("attempt_index")))} / '
            f'Team {e(team.get("sequence_order", team.get("team_index")))}</h2>'
            '<table><thead><tr><th>Slot</th><th>Student ID</th><th>Student</th>'
            '<th>Level</th><th>Stars</th><th>Position source</th></tr></thead>'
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
            f'<title>{e(meta.get("season", "Season"))} review export</title>'
            '<style>body{font:15px system-ui,sans-serif;margin:0;color:#242424;background:#fff}'
            'main{max-width:1100px;margin:auto;padding:24px}h1{font-size:24px}h2{font-size:18px}'
            'section{border-top:1px solid #ddd;padding:16px 0}a{color:#175b88}'
            'table{border-collapse:collapse;width:100%;display:block;overflow:auto}'
            'th,td{text-align:left;border-bottom:1px solid #ddd;padding:8px;vertical-align:top}'
            'summary{cursor:pointer;margin:12px 0}dl{display:grid;grid-template-columns:minmax(150px,1fr) 3fr;gap:6px}'
            'dd{margin:0;overflow-wrap:anywhere}dt{color:#555}.note{color:#555}'
            '@media print{details{display:block}a{color:inherit}section{break-inside:avoid}}'
            '</style></head><body><main>'
            f'<h1>{e(meta.get("season", "Season"))} review export</h1>'
            f'<p>{len(videos)} videos · {len(teams)} reviewed teams</p>'
            '<p class="note">Empty values are unknown. Stars use yellow 1–5 (11–15) or blue 1–4 (21–24). '
            'Partial attempts do not establish complete-run damage totals.</p>'
            + '<section><h2>Validation warnings</h2>'
            + (f'<ul>{warning_rows}</ul>' if warning_rows else '<p>None.</p>')
            + '</section>'
            + '<section><h2>Videos</h2><table><tbody>' + video_metadata + '</tbody></table></section>'
            + ("".join(sections) or '<p>No teams are eligible for publication.</p>')
            + '</main></body></html>')


def write_export_bundle(database: str | Path, output: str | Path) -> Path:
    """Atomically publish one ZIP containing DB, JSON, CSV tables and report."""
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
            season = str((tables.get("season_metadata") or [{"season": "season"}])[0]["season"])
            prefix = season.replace("/", "_").replace("\\", "_")
            schema_version = int((tables.get("season_metadata") or [{"schema_version": 0}])[0].get("schema_version", 0))
            base = f"{prefix}/" if schema_version >= 4 else ""
            archive.write(database, f"{base}season.duckdb")
            archive.writestr(f"{base}dataset.json", dataset_json(tables))
            archive.writestr(f"{base}report.html", render_report(tables, warning_rows))
            if validation.is_file():
                archive.write(validation, f"{base}validation.json")
            timeline_dir = database.parent / "timelines"
            if timeline_dir.is_dir():
                for timeline in sorted(timeline_dir.glob("*.parquet")):
                    archive.write(timeline, f"{base}timelines/{timeline.name}")
            skill_dir = database.parent / "skill-inference"
            if skill_dir.is_dir():
                for diagnostic in sorted(skill_dir.glob("*.json")):
                    archive.write(diagnostic, f"{base}skill-inference/{diagnostic.name}")
            # Query column metadata even for empty tables so their CSV is usable.
            import duckdb
            with duckdb.connect(str(database), read_only=True) as connection:
                for name, rows in tables.items():
                    quoted = '"' + name.replace('"', '""') + '"'
                    columns = [r[0] for r in connection.execute(f"SELECT * FROM {quoted} LIMIT 0").description]
                    stream = io.StringIO(newline="")
                    writer = csv.writer(stream)
                    writer.writerow(columns)
                    for row in rows:
                        writer.writerow([_cell(row.get(k)) for k in columns])
                    archive.writestr(f"{base}csv/{name}.csv", stream.getvalue())
            archive.writestr(f"{base}README.txt", "Reviewed season export\n\nOpen report.html for the review report.\n"
                             "dataset.json contains tables with members nested under teams.\n"
                             "Per-video timelines are Parquet files in timelines/.\nSkill transitions and evidence are in skill-inference/.\n"
                             "validation.json contains warnings and exclusions outside the release database.\n"
                             "CSV empty cells represent unknown values. groggy and extras are reserved.\n")
        os.replace(temporary, output)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return output
