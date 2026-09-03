"""Read-only access to the persistent YouTube discovery catalog."""

from __future__ import annotations

import sqlite3
import re
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

from ..video_discovery import extract_title_points

SAFE_VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")


@dataclass(frozen=True, slots=True)
class DiscoveryVideo:
    video_id: str
    title: str
    description: str
    published_at: str
    label: str
    url: str
    title_score: int


def normalize_season(value: str) -> str:
    normalized = value.strip().upper()
    if not normalized or not normalized.startswith("S") or not normalized[1:].isdigit():
        raise ValueError("raid season must use the form S87")
    return f"S{int(normalized[1:])}"


def read_discovery_videos(
    db_path: Path,
    *,
    raid_season: str,
    limit: int | None = None,
    video_ids: tuple[str, ...] = (),
) -> list[DiscoveryVideo]:
    """Read eligible videos without creating, migrating, or mutating the source DB."""
    if not db_path.is_file():
        raise FileNotFoundError(f"Discovery database not found: {db_path}")
    if limit is not None and limit < 0:
        raise ValueError("limit must be zero or positive")
    season = normalize_season(raid_season)
    if any(not SAFE_VIDEO_ID_RE.fullmatch(video_id) for video_id in video_ids):
        raise ValueError("video IDs must use only ASCII letters, digits, underscores, and hyphens")
    database_uri_path = quote(db_path.resolve().as_posix())
    uri = f"file:{database_uri_path}?mode=ro"
    with sqlite3.connect(uri, uri=True) as connection:
        connection.row_factory = sqlite3.Row
        _validate_schema(connection)
        where = ["upper(trim(dr.raid_season)) = ?"]
        params: list[object] = [season]
        if video_ids:
            where.append("v.video_id IN (" + ", ".join("?" for _ in video_ids) + ")")
            params.extend(video_ids)
        sql = f"""
            SELECT v.video_id, v.title, v.description, v.published_at, MAX(dr.raid_label) AS raid_label
            FROM videos AS v
            JOIN discoveries AS d ON d.video_id = v.video_id
            JOIN discovery_runs AS dr ON dr.id = d.run_id
            WHERE {' AND '.join(where)}
            GROUP BY v.video_id, v.title, v.description, v.published_at
        """
        rows = connection.execute(sql, params).fetchall()
    videos = [
        DiscoveryVideo(
            video_id=str(row["video_id"]), title=str(row["title"]), description=str(row["description"]),
            published_at=str(row["published_at"]), label=str(row["raid_label"] or ""),
            url=f"https://www.youtube.com/watch?v={row['video_id']}",
            title_score=int(extract_title_points(str(row["title"])) or 0),
        )
        for row in rows
        if SAFE_VIDEO_ID_RE.fullmatch(str(row["video_id"]))
    ]
    videos.sort(key=lambda item: (-item.title_score, item.published_at, item.video_id))
    return videos[:limit] if limit else videos


def _validate_schema(connection: sqlite3.Connection) -> None:
    required = {
        "videos": {"video_id", "title", "description", "published_at"},
        "discoveries": {"run_id", "video_id"},
        "discovery_runs": {"id", "raid_season", "raid_label"},
    }
    existing = {
        name: {str(column[1]) for column in connection.execute(f"PRAGMA table_info({name})")}
        for name in required
    }
    missing = [name for name, columns in required.items() if not columns.issubset(existing[name])]
    if missing:
        raise ValueError(f"Discovery database is missing required schema: {', '.join(missing)}")
