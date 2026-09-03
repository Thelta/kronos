"""Self-contained HTML visualizers for description-parser SQLite evidence."""

from __future__ import annotations

import html
import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PORTRAIT_URL = "https://d10ckrrtuobdz8.cloudfront.net/portraits/{sid}.webp"

STATUS_COLORS = {
    "present": "#28724f",
    "uncertain": "#9a6700",
    "not_present": "#6e7781",
    "failed": "#b42318",
}

LABEL_COLORS = {
    "team_begin": "#685c3c",
    "member_start": "#28724f",
    "member_continuation": "#7b5f32",
    "irrelevant": "#6e7781",
}


@dataclass(frozen=True, slots=True)
class VisualizationData:
    run_id: int
    raid_season: str
    run_status: str
    records: tuple[tuple[dict[str, Any], dict[str, Any]], ...]


@dataclass(frozen=True, slots=True)
class VisualizationResult:
    output: Path
    run_id: int
    raid_season: str
    records: int

    def as_dict(self) -> dict[str, object]:
        return {
            "output": str(self.output),
            "run_id": self.run_id,
            "raid_season": self.raid_season,
            "records": self.records,
        }


def load_visualization_data(
    database_path: Path,
    *,
    run_id: int | None = None,
    exclude_not_present: bool = False,
) -> VisualizationData:
    """Load one parser run without mutating or initializing its SQLite file."""
    if not database_path.is_file():
        raise FileNotFoundError(f"Description parser database not found: {database_path}")
    uri = f"{database_path.resolve().as_uri()}?mode=ro"
    with sqlite3.connect(uri, uri=True) as connection:
        connection.row_factory = sqlite3.Row
        _validate_schema(connection)
        run = _select_run(connection, run_id)
        rows = connection.execute(
            """
            SELECT
              item.ordinal,
              item.status AS item_status,
              item.error AS item_error,
              item.video_id AS item_video_id,
              parse.id AS parse_id,
              parse.video_id,
              parse.title,
              parse.description,
              parse.video_url,
              parse.created_at,
              parse.parse_status,
              parse.error AS parse_error,
              parse.result_json,
              parse.trace_json
            FROM description_run_items AS item
            LEFT JOIN description_parses AS parse ON parse.id = item.parse_id
            WHERE item.run_id = ?
            ORDER BY item.ordinal
            """,
            (run["id"],),
        ).fetchall()

    records: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for row in rows:
        status = str(row["parse_status"] or row["item_status"])
        if exclude_not_present and status == "not_present":
            continue
        result = _load_json_object(row["result_json"], "result_json", row["parse_id"])
        trace = _load_json_object(row["trace_json"], "trace_json", row["parse_id"])
        if not result:
            error = str(row["parse_error"] or row["item_error"] or "parse failed")
            result = {"status": status, "teams": [], "warnings": [error]}
        result.setdefault("status", status)
        result.setdefault("teams", [])
        result.setdefault("warnings", [])
        common = {
            "index": int(row["ordinal"]),
            "video_id": str(row["video_id"] or row["item_video_id"] or ""),
            "title": str(row["title"] or row["video_id"] or row["item_video_id"] or "(unavailable)"),
            "url": str(row["video_url"] or ""),
            "description": str(row["description"] or ""),
            "created_at": str(row["created_at"] or ""),
        }
        parse_doc = {**common, "parse": result}
        trace_doc = {**common, "trace": trace}
        records.append((parse_doc, trace_doc))

    return VisualizationData(
        run_id=int(run["id"]),
        raid_season=str(run["raid_season"]),
        run_status=str(run["status"]),
        records=tuple(records),
    )


def write_season_visualization(
    database_path: Path,
    output_path: Path,
    *,
    run_id: int | None = None,
    exclude_not_present: bool = False,
) -> VisualizationResult:
    data = load_visualization_data(
        database_path,
        run_id=run_id,
        exclude_not_present=exclude_not_present,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    title = f"Description teams · {data.raid_season} · run {data.run_id}"
    output_path.write_text(
        build_season_html(data.records, title, data.run_status),
        encoding="utf-8",
    )
    return VisualizationResult(output_path, data.run_id, data.raid_season, len(data.records))


def write_trace_visualization(
    database_path: Path,
    output_path: Path,
    *,
    run_id: int | None = None,
    exclude_not_present: bool = False,
) -> VisualizationResult:
    data = load_visualization_data(
        database_path,
        run_id=run_id,
        exclude_not_present=exclude_not_present,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    title = f"Description traces · {data.raid_season} · run {data.run_id}"
    output_path.write_text(
        build_trace_html(data.records, title, data.run_status),
        encoding="utf-8",
    )
    return VisualizationResult(output_path, data.run_id, data.raid_season, len(data.records))


def _validate_schema(connection: sqlite3.Connection) -> None:
    required = {
        "description_parser_runs": {"id", "raid_season", "status"},
        "description_run_items": {"run_id", "ordinal", "status", "parse_id", "error"},
        "description_parses": {
            "id",
            "video_id",
            "title",
            "description",
            "video_url",
            "created_at",
            "parse_status",
            "error",
            "result_json",
            "trace_json",
        },
    }
    existing = {
        table: {
            str(column[1])
            for column in connection.execute(f"PRAGMA table_info({table})")
        }
        for table in required
    }
    missing = [
        table
        for table, columns in required.items()
        if not columns.issubset(existing[table])
    ]
    if missing:
        raise ValueError(
            "Description parser database is missing required schema: "
            + ", ".join(missing)
        )


def _select_run(connection: sqlite3.Connection, run_id: int | None) -> sqlite3.Row:
    if run_id is None:
        row = connection.execute(
            """
            SELECT id, raid_season, status
            FROM description_parser_runs
            ORDER BY id DESC
            LIMIT 1
            """
        ).fetchone()
    else:
        if run_id <= 0:
            raise ValueError("run ID must be positive")
        row = connection.execute(
            """
            SELECT id, raid_season, status
            FROM description_parser_runs
            WHERE id = ?
            """,
            (run_id,),
        ).fetchone()
    if row is None:
        label = "latest" if run_id is None else str(run_id)
        raise ValueError(f"Description parser run {label} was not found")
    return row


def _load_json_object(value: object, column: str, parse_id: object) -> dict[str, Any]:
    if value is None:
        return {}
    try:
        payload = json.loads(str(value))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid {column} for parse {parse_id}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"{column} for parse {parse_id} must contain a JSON object")
    return payload


def e(value: object) -> str:
    return html.escape("" if value is None else str(value))


def _json_list(value: object) -> list[Any]:
    return value if isinstance(value, list) else []


def render_member(member: dict[str, Any]) -> str:
    sid = member.get("sid")
    name = member.get("student") or member.get("raw_line") or "?"
    issues = _json_list(member.get("issues"))
    raw = str(member.get("raw_line") or "")
    if sid:
        portrait = (
            f'<img class="portrait" loading="lazy" '
            f'src="{PORTRAIT_URL.format(sid=e(sid))}" alt="{e(name)}">'
        )
    else:
        portrait = '<div class="portrait missing">?</div>'

    build: list[str] = []
    if member.get("level") is not None:
        build.append(f"Lv{e(member['level'])}")
    if member.get("star") is not None:
        build.append(f"★{e(member['star'])}")
    if member.get("weapon_star") is not None:
        build.append(f"UE{e(member['weapon_star'])}")
    if member.get("skill_levels"):
        build.append(e(member["skill_levels"]))
    equipment = member.get("equipment_levels")
    if equipment:
        build.append("T" + "/".join(e(item) for item in equipment))
    for value in _json_list(member.get("bonus_stats")):
        build.append(f"bonus {e(value)}")
    for value in _json_list(member.get("affection")):
        build.append(f"bond {e(value)}")
    issue_html = (
        f'<div class="issues">{", ".join(e(item) for item in issues)}</div>'
        if issues
        else ""
    )
    bad = " bad" if issues else ""
    tooltip = raw
    if issues:
        tooltip += "\nissues=" + ", ".join(str(item) for item in issues)
    return (
        f'<article class="member{bad}" title="{e(tooltip)}">'
        f"{portrait}<div class=\"member-name\">{e(name)}</div>"
        f'<div class="member-build">{" · ".join(build)}</div>{issue_html}</article>'
    )


def render_team(team: dict[str, Any]) -> str:
    members = _json_list(team.get("members"))
    penalties = _json_list(team.get("penalties"))
    header = team.get("header") or f"Team {team.get('team_index')}"
    penalties_html = (
        f'<span class="penalties">{", ".join(e(item) for item in penalties)}</span>'
        if penalties
        else ""
    )
    return (
        '<section class="team">'
        f'<header class="team-head"><strong>{e(header)}</strong>{penalties_html}</header>'
        f'<div class="members">{"".join(render_member(member) for member in members)}</div>'
        "</section>"
    )


def render_description(description: object) -> str:
    if not description:
        return ""
    return (
        '<details class="description"><summary>Description</summary>'
        f"<pre>{e(description)}</pre></details>"
    )


def render_warnings(warnings: list[Any]) -> str:
    if not warnings:
        return ""
    return f'<div class="warnings">{" · ".join(e(item) for item in warnings)}</div>'


def render_season_video(parse_doc: dict[str, Any]) -> str:
    result = parse_doc.get("parse") or {}
    status = str(result.get("status") or "uncertain")
    teams = _json_list(result.get("teams"))
    warnings = _json_list(result.get("warnings"))
    title = parse_doc.get("title") or "(untitled)"
    title_html = e(title)
    if parse_doc.get("url"):
        title_html = (
            f'<a href="{e(parse_doc["url"])}" target="_blank" '
            f'rel="noopener">{title_html}</a>'
        )
    teams_html = "".join(render_team(team) for team in teams)
    if not teams_html:
        teams_html = '<div class="empty">No teams parsed</div>'
    return (
        f'<article class="video" data-status="{e(status)}">'
        '<header class="video-head">'
        f'<span class="index">#{int(parse_doc.get("index") or 0):04d}</span>'
        f'<span class="status" style="background:{STATUS_COLORS.get(status, "#5f6368")}">'
        f"{e(status)}</span><h2>{title_html}</h2></header>"
        f"{render_warnings(warnings)}"
        f"{render_description(parse_doc.get('description'))}"
        f'<div class="teams">{teams_html}</div></article>'
    )


def build_season_html(
    records: tuple[tuple[dict[str, Any], dict[str, Any]], ...],
    title: str,
    run_status: str,
) -> str:
    counts = _status_counts(records)
    body = "".join(render_season_video(parse_doc) for parse_doc, _ in records)
    return _page(
        title,
        run_status,
        counts,
        body,
        SEASON_CSS,
        filter_controls=True,
    )


def render_trace_video(
    parse_doc: dict[str, Any],
    trace_doc: dict[str, Any],
) -> str:
    result = parse_doc.get("parse") or {}
    trace = trace_doc.get("trace") or {}
    status = str(result.get("status") or "uncertain")
    warnings = _json_list(result.get("warnings"))
    title = parse_doc.get("title") or "(untitled)"
    title_html = e(title)
    if parse_doc.get("url"):
        title_html = (
            f'<a href="{e(parse_doc["url"])}" target="_blank" '
            f'rel="noopener">{title_html}</a>'
        )
    return (
        f'<article class="video" data-status="{e(status)}">'
        '<header class="video-head">'
        f'<span class="index">#{int(parse_doc.get("index") or 0):04d}</span>'
        f'<span class="status" style="background:{STATUS_COLORS.get(status, "#5f6368")}">'
        f"{e(status)}</span><h2>{title_html}</h2></header>"
        f"{render_warnings(warnings)}"
        f"{render_description(parse_doc.get('description'))}"
        f"{render_trace_summary(result, trace)}"
        '<div class="trace-grid">'
        f"{render_line_classification(trace)}"
        f"{render_grouped_teams(trace)}"
        "</div>"
        f"{render_team_calls(trace)}"
        f"{render_final_teams(result)}"
        "</article>"
    )


def render_trace_summary(result: dict[str, Any], trace: dict[str, Any]) -> str:
    teams = _json_list(result.get("teams"))
    member_count = sum(len(_json_list(team.get("members"))) for team in teams)
    calls = _json_list(trace.get("team_parse_calls"))
    repairs = sum(len(_json_list(call.get("repairs"))) for call in calls)
    items = [
        ("parser", trace.get("parser")),
        ("model", trace.get("model")),
        ("lines", trace.get("line_count")),
        ("requests", trace.get("request_count")),
        ("teams", len(teams)),
        ("members", member_count),
        ("team calls", len(calls)),
        ("repairs", repairs),
    ]
    return (
        '<dl class="summary">'
        + "".join(f"<div><dt>{e(key)}</dt><dd>{e(value)}</dd></div>" for key, value in items)
        + "</dl>"
    )


def render_line_classification(trace: dict[str, Any]) -> str:
    call = trace.get("line_classification") or {}
    parsed = call.get("parsed") or {}
    lines = _json_list(parsed.get("lines"))
    rows = []
    for item in lines:
        label = str(item.get("label") or "")
        rows.append(
            "<tr>"
            f'<td class="mono">{e(item.get("line_id"))}</td>'
            f'<td><span class="line-label" '
            f'style="background:{LABEL_COLORS.get(label, "#5f6368")}">{e(label)}</span></td>'
            f'<td class="mono">{e(item.get("team_hint"))}</td>'
            f"<td>{e(item.get('reason'))}</td></tr>"
        )
    return (
        '<details open class="panel"><summary>'
        f"Line classification ({len(lines)})</summary>"
        f"{render_model_meta(call.get('raw_response') or {})}"
        '<div class="table-wrap"><table><thead><tr><th>Line</th><th>Label</th>'
        f"<th>Team</th><th>Reason</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div>"
        "</details>"
    )


def render_grouped_teams(trace: dict[str, Any]) -> str:
    teams = _json_list(trace.get("grouped_teams"))
    content = []
    for team in teams:
        groups = _json_list(team.get("member_groups"))
        group_html = "".join(
            f'<li><code>{e(", ".join(group.get("line_ids") or []))}</code></li>'
            for group in groups
        )
        content.append(
            '<div class="grouped-team">'
            f'<strong>Team {e(team.get("team_index"))}: {e(team.get("header"))}</strong>'
            f'<div>Header: <code>{e(team.get("header_line_id"))}</code></div>'
            f'<ol>{group_html}</ol></div>'
        )
    content_html = "".join(content) if content else '<div class="empty">No grouped teams</div>'
    return (
        '<details open class="panel"><summary>'
        f"Grouped teams ({len(teams)})</summary>"
        f"{content_html}"
        "</details>"
    )


def render_team_calls(trace: dict[str, Any]) -> str:
    calls = _json_list(trace.get("team_parse_calls"))
    panels = []
    for call in calls:
        parsed = call.get("parsed") or {}
        validation = _json_list(call.get("validation"))
        rows = []
        for index, member in enumerate(_json_list(parsed.get("members"))):
            validation_item = validation[index] if index < len(validation) else {}
            issues = _json_list(validation_item.get("issues"))
            rows.append(
                f'<tr class="{"bad" if issues else ""}">'
                f'<td class="mono">{e(member.get("slot_index"))}</td>'
                f'<td class="mono">{e(", ".join(member.get("source_line_ids") or []))}</td>'
                f'<td class="raw"><pre>{e(member.get("source_text"))}</pre></td>'
                f'<td>{render_fields(_json_list(member.get("fields")))}</td>'
                f'<td><pre>{e(json.dumps(validation_item.get("derived_values") or {}, ensure_ascii=False, indent=2))}</pre></td>'
                f'<td class="issues">{e(", ".join(issues))}</td></tr>'
            )
        input_lines = "".join(
            f'<div><code>{e(line.get("line_id"))}</code> {e(line.get("text"))}</div>'
            for line in _json_list(call.get("input"))
        )
        repairs = _json_list(call.get("repairs"))
        panels.append(
            '<details open class="panel team-call"><summary>'
            f"Team parse {e(call.get('team_index'))} ({len(repairs)} repairs)</summary>"
            f"{render_model_meta(call.get('raw_response') or {})}"
            f'<div class="call-input">{input_lines}</div>'
            '<div class="table-wrap"><table><thead><tr><th>Slot</th><th>Lines</th>'
            "<th>Source</th><th>Fields</th><th>Derived</th><th>Issues</th></tr></thead>"
            f"<tbody>{''.join(rows)}</tbody></table></div>"
            f"{render_repairs(repairs)}"
            '<details><summary>Raw model response</summary>'
            f'<pre>{e(json.dumps(call.get("raw_response"), ensure_ascii=False, indent=2))}</pre>'
            "</details></details>"
        )
    return "".join(panels)


def render_repairs(repairs: list[Any]) -> str:
    if not repairs:
        return '<div class="empty">No model repairs</div>'
    panels = []
    for index, repair in enumerate(repairs, start=1):
        legacy = repair.get("legacy") or {}
        legacy_validation = legacy.get("validation") or {}
        parsed = repair.get("parsed") or {}
        validation = repair.get("validation") or {}
        accepted = bool(repair.get("accepted"))
        state = "accepted" if accepted else "rejected"
        panels.append(
            f'<details open class="repair {state}"><summary>'
            f'Repair {index}: {e(repair.get("reason"))} · {state}</summary>'
            f"{render_model_meta(repair.get('raw_response') or {})}"
            '<div class="repair-grid"><div><strong>Legacy</strong>'
            f'<pre>{e(json.dumps(legacy.get("member"), ensure_ascii=False, indent=2))}</pre>'
            f'<div class="issues">{e(", ".join(legacy_validation.get("issues") or []))}</div>'
            "</div><div><strong>Model repair</strong>"
            f'<pre>{e(parsed.get("source_text"))}</pre>'
            f"{render_fields(_json_list(parsed.get('fields')))}"
            f'<div class="issues">{e(", ".join(validation.get("issues") or []))}</div>'
            "</div></div></details>"
        )
    return '<div class="repairs">' + "".join(panels) + "</div>"


def render_model_meta(raw: dict[str, Any]) -> str:
    if not raw:
        return ""
    response = raw.get("response")
    items = [
        ("request", raw.get("request_id")),
        ("provider", raw.get("provider")),
        ("model", raw.get("model")),
        ("elapsed", f"{raw.get('elapsed_ms')}ms"),
        ("prompt", f"{raw.get('prompt_chars')} chars / {raw.get('prompt_lines')} lines"),
        ("response", f"{len(str(raw.get('text') or ''))} chars"),
        ("finish", response_finish_reason(response)),
        ("usage", response_usage(response)),
    ]
    return (
        '<dl class="model-meta">'
        + "".join(
            f"<div><dt>{e(key)}</dt><dd>{e(value)}</dd></div>"
            for key, value in items
            if value
        )
        + "</dl>"
    )


def response_finish_reason(response: object) -> str:
    if not isinstance(response, dict):
        return ""
    for key in ("choices", "candidates"):
        values = response.get(key)
        if isinstance(values, list) and values and isinstance(values[0], dict):
            return str(
                values[0].get("finish_reason")
                or values[0].get("native_finish_reason")
                or ""
            )
    return ""


def response_usage(response: object) -> str:
    if not isinstance(response, dict):
        return ""
    usage = response.get("usage") or response.get("usage_metadata")
    if not isinstance(usage, dict):
        return ""
    keys = (
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "prompt_token_count",
        "candidates_token_count",
        "total_token_count",
    )
    return ", ".join(f"{key}={usage[key]}" for key in keys if key in usage)


def render_fields(fields: list[Any]) -> str:
    if not fields:
        return '<span class="empty">No fields</span>'
    return "".join(
        '<div class="field">'
        f'<strong>{e(field.get("field_class"))}</strong> '
        f'<code>{e(field.get("raw_text"))}</code> '
        f'<span>{e(field.get("value_source"))}</span> → '
        f'<b>{e(field.get("value"))}</b></div>'
        for field in fields
    )


def render_final_teams(result: dict[str, Any]) -> str:
    teams = _json_list(result.get("teams"))
    panels = []
    for team in teams:
        rows = []
        for member in _json_list(team.get("members")):
            issues = _json_list(member.get("issues"))
            rows.append(
                f'<tr class="{"bad" if issues else ""}">'
                f'<td class="mono">{e(member.get("slot_index"))}</td>'
                f'<td>{e(member.get("student"))}</td>'
                f'<td class="mono">{e(member.get("sid"))}</td>'
                f'<td>{e(member.get("level"))}</td>'
                f'<td>{e(member.get("star"))}</td>'
                f'<td>{e(member.get("weapon_star"))}</td>'
                f'<td>{e(member.get("equipment_levels"))}</td>'
                f'<td>{e(member.get("skill_levels"))}</td>'
                f'<td class="raw"><pre>{e(member.get("raw_line"))}</pre></td>'
                f'<td class="issues">{e(", ".join(issues))}</td></tr>'
            )
        panels.append(
            '<details class="panel final-team"><summary>'
            f'Final team {e(team.get("team_index"))}: {e(team.get("header"))} '
            f'({len(rows)} members)</summary>'
            '<div class="table-wrap"><table><thead><tr><th>Slot</th><th>Student</th>'
            "<th>ID</th><th>Lv</th><th>★</th><th>UE</th><th>Equipment</th>"
            f"<th>Skills</th><th>Raw</th><th>Issues</th></tr></thead><tbody>{''.join(rows)}</tbody>"
            "</table></div></details>"
        )
    return "".join(panels)


def build_trace_html(
    records: tuple[tuple[dict[str, Any], dict[str, Any]], ...],
    title: str,
    run_status: str,
) -> str:
    counts = _status_counts(records)
    body = "".join(
        render_trace_video(parse_doc, trace_doc)
        for parse_doc, trace_doc in records
    )
    return _page(
        title,
        run_status,
        counts,
        body,
        TRACE_CSS,
        filter_controls=True,
    )


def _status_counts(
    records: tuple[tuple[dict[str, Any], dict[str, Any]], ...],
) -> dict[str, int]:
    counts = {status: 0 for status in STATUS_COLORS}
    for parse_doc, _ in records:
        status = str((parse_doc.get("parse") or {}).get("status") or "uncertain")
        counts[status] = counts.get(status, 0) + 1
    return counts


def _page(
    title: str,
    run_status: str,
    counts: dict[str, int],
    body: str,
    css: str,
    *,
    filter_controls: bool,
) -> str:
    filters = ""
    if filter_controls:
        filters = (
            '<nav class="filters" aria-label="Filter parse status">'
            '<button type="button" data-filter="all" class="active">All</button>'
            + "".join(
                f'<button type="button" data-filter="{e(status)}">'
                f"{e(status)} ({count})</button>"
                for status, count in counts.items()
            )
            + "</nav>"
        )
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{e(title)}</title>
<style>{BASE_CSS}{css}</style>
</head>
<body>
<header class="page-head">
  <h1>{e(title)}</h1>
  <span class="run-state">run status: {e(run_status)}</span>
  {filters}
</header>
<main>{body}</main>
<script>{FILTER_JS}</script>
</body>
</html>
"""


BASE_CSS = """
* { box-sizing: border-box; }
:root {
  color-scheme: light;
  --canvas: #f5f3ee;
  --surface: #fffefa;
  --surface-muted: #f1eee6;
  --border: #d4cec0;
  --border-strong: #8d8578;
  --text: #26231f;
  --muted: #69635a;
  --link: #5f4b2f;
  --danger: #b42318;
}
body {
  margin: 0;
  padding: 16px;
  background: var(--canvas);
  color: var(--text);
  font-family: "IBM Plex Sans", "Noto Sans", sans-serif;
  font-size: 14px;
}
main { max-width: 1500px; margin: 0 auto; }
.page-head {
  position: sticky;
  top: 0;
  z-index: 10;
  max-width: 1500px;
  min-height: 52px;
  margin: 0 auto 16px;
  padding: 10px 12px;
  display: flex;
  align-items: center;
  gap: 12px;
  flex-wrap: wrap;
  background: var(--surface);
  border: 1px solid var(--border-strong);
}
.page-head h1 { margin: 0; font-size: 17px; line-height: 1.3; }
.run-state { color: var(--muted); font-size: 12px; }
.filters { display: flex; gap: 6px; flex-wrap: wrap; margin-left: auto; }
button {
  padding: 5px 9px;
  border: 1px solid var(--border-strong);
  border-radius: 4px;
  background: var(--surface);
  color: var(--text);
  cursor: pointer;
  font: inherit;
  font-size: 12px;
}
button:hover { background: var(--surface-muted); }
button.active { background: #38332c; border-color: #38332c; color: #fff; }
a { color: var(--link); text-decoration-thickness: 1px; text-underline-offset: 2px; }
.video {
  margin-bottom: 12px;
  padding: 12px;
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 6px;
}
.video-head { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
.video-head h2 { flex: 1; min-width: 260px; margin: 0; font-size: 15px; }
.index, .mono, code, pre {
  font-family: "IBM Plex Mono", "Cascadia Mono", monospace;
}
.index { color: var(--muted); font-size: 12px; }
.status, .line-label {
  padding: 2px 6px;
  border-radius: 3px;
  color: #fff;
  font-size: 11px;
}
.warnings {
  margin: 8px 0;
  padding: 7px 9px;
  border-left: 3px solid #9a6700;
  background: #fff6d6;
  color: #6f4e00;
  font-size: 12px;
}
.description { margin: 8px 0; }
summary { cursor: pointer; }
.description pre, details > pre {
  max-height: 380px;
  overflow: auto;
  margin: 6px 0;
  padding: 8px;
  white-space: pre-wrap;
  overflow-wrap: anywhere;
  background: var(--surface-muted);
  border: 1px solid var(--border);
  font-size: 12px;
}
.empty { padding: 10px; color: var(--muted); }
.issues { color: var(--danger); font-size: 11px; }
"""


SEASON_CSS = """
.teams { margin-top: 8px; }
.team { margin-top: 8px; padding: 8px; background: var(--surface-muted); border-radius: 4px; }
.team-head { display: flex; gap: 8px; align-items: center; margin-bottom: 7px; font-size: 12px; }
.penalties { color: var(--danger); }
.members {
  display: grid;
  grid-template-columns: repeat(6, minmax(0, 1fr));
  gap: 6px;
}
.member {
  min-width: 0;
  padding: 6px;
  text-align: center;
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 4px;
}
.member.bad { border-color: #d92d20; background: #fff5f4; }
.portrait { width: 58px; height: 58px; object-fit: cover; border-radius: 3px; background: #e5e1d8; }
.portrait.missing {
  display: grid;
  place-items: center;
  margin: 0 auto;
  color: var(--muted);
  font-size: 24px;
}
.member-name { margin-top: 4px; font-size: 11px; overflow-wrap: anywhere; }
.member-build { margin-top: 3px; color: var(--muted); font-size: 10px; }
@media (max-width: 800px) {
  .members { grid-template-columns: repeat(3, minmax(0, 1fr)); }
}
"""


TRACE_CSS = """
.summary, .model-meta {
  display: flex;
  flex-wrap: wrap;
  gap: 7px 14px;
  margin: 9px 0;
  padding: 7px 8px;
  background: var(--surface-muted);
  border: 1px solid var(--border);
  font-size: 11px;
}
.summary div, .model-meta div { display: flex; gap: 4px; }
.summary dt, .model-meta dt { color: var(--muted); }
.summary dd, .model-meta dd { margin: 0; }
.trace-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
.panel {
  margin: 9px 0;
  padding: 8px;
  background: #fbfaf7;
  border: 1px solid var(--border);
  border-radius: 4px;
}
.panel > summary {
  margin: -8px -8px 8px;
  padding: 8px;
  background: var(--surface-muted);
  font-weight: 700;
}
.grouped-team, .call-input, .repair {
  margin: 7px 0;
  padding: 7px;
  background: var(--surface);
  border: 1px solid var(--border);
}
.table-wrap { overflow-x: auto; }
table { width: 100%; border-collapse: collapse; font-size: 12px; }
th, td { padding: 5px 6px; border-bottom: 1px solid var(--border); text-align: left; vertical-align: top; }
th { background: var(--surface-muted); }
tr.bad { background: #fff5f4; }
.raw pre { max-width: 380px; margin: 0; white-space: pre-wrap; overflow-wrap: anywhere; }
.field { margin-bottom: 3px; padding: 3px 5px; border: 1px solid var(--border); background: var(--surface); }
.repairs { margin-top: 8px; padding: 7px; background: var(--surface-muted); }
.repair.accepted { border-left: 3px solid #28724f; }
.repair.rejected { border-left: 3px solid var(--danger); }
.repair-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
@media (max-width: 1000px) {
  .trace-grid, .repair-grid { grid-template-columns: 1fr; }
}
"""


FILTER_JS = """
const buttons = document.querySelectorAll('button[data-filter]');
const videos = document.querySelectorAll('.video');
buttons.forEach(button => button.addEventListener('click', () => {
  buttons.forEach(item => item.classList.remove('active'));
  button.classList.add('active');
  const filter = button.dataset.filter;
  videos.forEach(video => {
    video.hidden = filter !== 'all' && video.dataset.status !== filter;
  });
}));
"""
