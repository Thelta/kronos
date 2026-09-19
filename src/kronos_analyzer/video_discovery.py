"""Single-shot YouTube Total Assault video discovery."""

from __future__ import annotations

import json
import logging
import os
import re
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from importlib.resources import files
from pathlib import Path
from typing import Sequence


logger = logging.getLogger(__name__)

DEFAULT_COLLECTION_DAYS = 14
DEFAULT_MAX_RESULTS_PER_QUERY = 200
DEFAULT_QUERY_SLICE_HOURS = 168
TITLE_POINTS_RE = re.compile(r"(?<!\d)(?P<value>[\d.,]{8,12})(?!\d)")
LIVE_ARCHIVE_PATTERNS = (
    re.compile(r"\blive\b", re.IGNORECASE), re.compile(r"ライブ"),
    re.compile(r"生放送"), re.compile(r"生配信"), re.compile(r"直播"),
    re.compile(r"录播"), re.compile(r"配信アーカイブ"),
    re.compile(r"streamed live", re.IGNORECASE),
)
YOUTUBE_SEARCH_URL = "https://www.googleapis.com/youtube/v3/search"
YOUTUBE_VIDEOS_URL = "https://www.googleapis.com/youtube/v3/videos"
WIKI_API_URL = "https://bluearchive.wiki/w/api.php"


@dataclass(frozen=True)
class RaidSeason:
    season: str
    label: str
    start_at: datetime
    end_at: datetime
    internal: str = ""
    terrain: str = ""


@dataclass(frozen=True)
class DiscoveryQuery:
    language: str
    text: str


@dataclass(frozen=True)
class DiscoveredVideo:
    video_id: str
    title: str
    description: str
    channel_id: str
    channel_title: str
    published_at: str
    thumbnail_url: str | None


@dataclass(frozen=True)
class DiscoveryCommandResult:
    run_id: int
    status: str
    discovery_count: int


@dataclass(frozen=True)
class DescriptionHydrationResult:
    """Outcome of refreshing existing discovery records from ``videos.list``."""

    raid_season: str
    selected: int
    updated: int
    missing: int

    def as_dict(self) -> dict[str, object]:
        return {
            "raid_season": self.raid_season,
            "selected": self.selected,
            "updated": self.updated,
            "missing": self.missing,
        }


def run_discovery_command(*, db_path: Path, raid_season: str | None, youtube_api_key: str | None, max_results_per_query: int, query_overlap_seconds: int, query_slice_hours: int = DEFAULT_QUERY_SLICE_HOURS) -> int:
    if max_results_per_query < 0:
        raise ValueError("--max-results-per-query must be zero or positive")
    if query_overlap_seconds < 0:
        raise ValueError("--query-overlap-seconds must be zero or positive")
    if query_slice_hours < 0:
        raise ValueError("--query-slice-hours must be zero or positive")
    connection = connect_database(db_path)
    try:
        result = run_single_cycle(
            connection, provider=YouTubeProvider(
                youtube_api_key or os.environ.get("YOUTUBE_API_KEY"),
                query_slice_hours=query_slice_hours,
            ), requested_season=raid_season,
            max_results_per_query=max_results_per_query,
            query_overlap_seconds=query_overlap_seconds,
        )
    finally:
        connection.close()
    logger.info("Discovery run %d finished status=%s discoveries=%d", result.run_id, result.status, result.discovery_count)
    return {"success": 0, "no_active_raid": 0, "partial_failure": 2}.get(result.status, 1)


def hydrate_discovery_descriptions(*, db_path: Path, raid_season: str, youtube_api_key: str | None) -> DescriptionHydrationResult:
    """Replace season-scoped search snippets with full ``videos.list`` metadata.

    This intentionally updates only existing rows.  A missing/private/deleted
    ID is reported and left intact, so an API response can never erase useful
    discovery provenance or a previously cached description.
    """
    if not db_path.is_file():
        raise FileNotFoundError(f"Discovery database not found: {db_path}")
    season = normalize_raid_season(raid_season)
    provider = YouTubeProvider(youtube_api_key or os.environ.get("YOUTUBE_API_KEY"))
    connection = sqlite3.connect(db_path)
    connection.row_factory = sqlite3.Row
    try:
        _validate_hydration_schema(connection)
        video_ids = _season_video_ids(connection, season)
        hydrated = provider.hydrate(video_ids)
        updated = 0
        for batch in _batches(tuple(hydrated.values()), 50):
            # A completed API batch is committed as one SQLite transaction.
            # If its write fails, no metadata from that batch is persisted.
            with connection:
                updated += sum(update_hydrated_video(connection, video) for video in batch)
        return DescriptionHydrationResult(
            raid_season=season,
            selected=len(video_ids),
            updated=updated,
            missing=len(set(video_ids) - set(hydrated)),
        )
    finally:
        connection.close()


def connect_database(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    initialize_database(connection)
    return connection


def initialize_database(connection: sqlite3.Connection) -> None:
    existing_tables = {
        str(row[0]) for row in connection.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        )
    }
    for table in existing_tables:
        columns = {str(row[1]) for row in connection.execute(f"PRAGMA table_info({table})")}
        if "platform" in columns:
            raise ValueError("Existing discovery database uses the unsupported multi-provider schema")
    connection.executescript("""
    CREATE TABLE IF NOT EXISTS raid_seasons (
      season TEXT PRIMARY KEY, label TEXT NOT NULL, internal TEXT NOT NULL,
      terrain TEXT NOT NULL, start_at TEXT NOT NULL, end_at TEXT NOT NULL,
      refreshed_at TEXT NOT NULL
    );
    CREATE TABLE IF NOT EXISTS discovery_runs (
      id INTEGER PRIMARY KEY AUTOINCREMENT, started_at TEXT NOT NULL,
      finished_at TEXT, status TEXT NOT NULL, raid_season TEXT,
      raid_label TEXT, error_message TEXT, discovery_count INTEGER NOT NULL DEFAULT 0
    );
    CREATE TABLE IF NOT EXISTS videos (
      video_id TEXT PRIMARY KEY, title TEXT NOT NULL,
      description TEXT NOT NULL, channel_id TEXT NOT NULL, channel_title TEXT NOT NULL,
      published_at TEXT NOT NULL, thumbnail_url TEXT, first_seen_at TEXT NOT NULL,
      last_seen_at TEXT NOT NULL
    );
    CREATE TABLE IF NOT EXISTS discoveries (
      id INTEGER PRIMARY KEY AUTOINCREMENT, run_id INTEGER NOT NULL,
      video_id TEXT NOT NULL, query_language TEXT NOT NULL,
      query_text TEXT NOT NULL, result_position INTEGER NOT NULL, discovered_at TEXT NOT NULL,
      FOREIGN KEY(run_id) REFERENCES discovery_runs(id),
      FOREIGN KEY(video_id) REFERENCES videos(video_id),
      UNIQUE(run_id, video_id, query_language, query_text)
    );
    CREATE TABLE IF NOT EXISTS query_cursors (
      season TEXT NOT NULL, query_language TEXT NOT NULL,
      query_text TEXT NOT NULL, last_successful_poll_at TEXT NOT NULL,
      PRIMARY KEY(season, query_language, query_text)
    );
    CREATE INDEX IF NOT EXISTS idx_discoveries_video ON discoveries(video_id);
    """)
    connection.commit()


def run_single_cycle(connection: sqlite3.Connection, *, provider, requested_season: str | None, max_results_per_query: int, query_overlap_seconds: int, now: datetime | None = None, catalog: Sequence[RaidSeason] | None = None) -> DiscoveryCommandResult:
    now = (now or datetime.now(UTC)).astimezone(UTC)
    started_at = format_time(now)
    try:
        raid = resolve_raid(connection, requested_season=requested_season, now=now, catalog=catalog)
    except Exception as exc:
        run_id = insert_run(connection, started_at, "failed", None, str(exc))
        return DiscoveryCommandResult(run_id, "failed", 0)
    if raid is None:
        run_id = insert_run(connection, started_at, "no_active_raid", None, None)
        return DiscoveryCommandResult(run_id, "no_active_raid", 0)
    run_id = insert_run(connection, started_at, "running", raid, None)
    discovery_count, status, error = run_youtube_provider(
        connection, run_id=run_id, provider=provider, raid=raid, now=now,
        requested_season=requested_season is not None,
        max_results_per_query=max_results_per_query,
        query_overlap_seconds=query_overlap_seconds,
    )
    if error:
        logger.warning("YouTube discovery %s: %s", status, error)
    connection.execute("UPDATE discovery_runs SET finished_at=?, status=?, discovery_count=?, error_message=? WHERE id=?", (format_time(datetime.now(UTC)), status, discovery_count, error, run_id))
    connection.commit()
    return DiscoveryCommandResult(run_id, status, discovery_count)


def run_youtube_provider(connection: sqlite3.Connection, *, run_id: int, provider, raid: RaidSeason, now: datetime, requested_season: bool, max_results_per_query: int, query_overlap_seconds: int) -> tuple[int, str, str | None]:
    count = 0
    queries: Sequence[DiscoveryQuery] = ()
    try:
        queries = provider.queries(raid)
    except Exception as exc:
        connection.commit()
        return 0, "failed", str(exc)

    errors: list[str] = []
    for query in queries:
        try:
            start, end = query_window(connection, raid, query, now, requested_season, query_overlap_seconds)
            logger.info("Discovery season=%s query=%r collection_after=%s collection_before=%s",
                        raid.season, query.text, format_time(start), format_time(end))
            results = provider.search(query, published_after=start, published_before=end, max_results=max_results_per_query)
            seen_at = format_time(now)
            for position, result in enumerate(results, start=1):
                upsert_video(connection, result, seen_at)
                if insert_discovery(connection, run_id, result, query, position, seen_at):
                    count += 1
            upsert_cursor(connection, raid, query, now)
            connection.commit()
        except Exception as exc:
            errors.append(f"{query.language}: {exc}")
    provider_status = "success" if not errors else "partial_failure" if len(errors) < len(queries) else "failed"
    error_message = "\n".join(errors) or None
    connection.commit()
    return count, provider_status, error_message


def resolve_raid(connection: sqlite3.Connection, *, requested_season: str | None, now: datetime, catalog: Sequence[RaidSeason] | None) -> RaidSeason | None:
    normalized = requested_season.strip().upper() if requested_season else None
    if catalog is not None:
        raids = list(catalog)
    else:
        cached = load_cached_raids(connection)
        try:
            raids = fetch_total_assault_catalog()
        except Exception:
            if not cached:
                raise
            logger.warning("Raid catalog refresh failed; using cached seasons", exc_info=True)
            raids = cached
        else:
            cache_raids(connection, raids)
    if normalized:
        matched = next((raid for raid in raids if raid.season.upper() == normalized), None)
        if matched is None:
            raise ValueError(f"JP Total Assault season {normalized!r} was not found")
        return matched
    active = [raid for raid in raids if raid.start_at <= now <= collection_end(raid)]
    return max(active, key=lambda raid: (raid.start_at, raid.end_at), default=None)


def load_cached_raids(connection: sqlite3.Connection) -> list[RaidSeason]:
    return [RaidSeason(str(row["season"]), str(row["label"]), parse_time(str(row["start_at"])), parse_time(str(row["end_at"])), str(row["internal"]), str(row["terrain"])) for row in connection.execute("SELECT season, label, internal, terrain, start_at, end_at FROM raid_seasons")]


def cache_raids(connection: sqlite3.Connection, raids: Sequence[RaidSeason]) -> None:
    refreshed_at = format_time(datetime.now(UTC))
    connection.executemany("INSERT INTO raid_seasons VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT(season) DO UPDATE SET label=excluded.label, internal=excluded.internal, terrain=excluded.terrain, start_at=excluded.start_at, end_at=excluded.end_at, refreshed_at=excluded.refreshed_at", [(raid.season, raid.label, raid.internal, raid.terrain, format_time(raid.start_at), format_time(raid.end_at), refreshed_at) for raid in raids])
    connection.commit()


def fetch_total_assault_catalog() -> list[RaidSeason]:
    import httpx
    response = httpx.get(WIKI_API_URL, params={"action":"query", "format":"json", "titles":"Total_Assault", "prop":"revisions", "rvprop":"content", "rvslots":"main"}, headers={"User-Agent":"kronos-analyzer/0.1"}, timeout=30.0, follow_redirects=True)
    response.raise_for_status()
    pages = response.json()["query"]["pages"]
    page = next(iter(pages.values()))
    text = page["revisions"][0]["slots"]["main"]["*"]
    section_start = text.find("== Raid list ==")
    section_end = text.find("==Raid Shop==", section_start)
    if section_end < 0:
        section_end = text.find("== Raid Shop ==", section_start)
    section = text[section_start:section_end if section_end >= 0 else None]
    match = re.search(r"JP=\{\{RaidTable \|(.*?)\}\}(?=\n\|-|\n</tabber>)", section, re.DOTALL)
    if match is None:
        raise ValueError("JP Total Assault raid table was not found in wiki data")
    raw_raids = [dict((key.strip(), value.strip()) for key, value in (item.split("=", 1) for item in block.split("|") if "=" in item)) for block in re.findall(r"\{\{Raid \|(.*?)\}\}", match.group(1), re.DOTALL)]
    return [raid_from_wiki(raw) for raw in raw_raids]


def raid_from_wiki(raw: dict[str, str]) -> RaidSeason:
    season_number = int(raw["Season"])
    season = f"S{season_number}" if season_number else "B1"
    label = raw["Name"]
    start_at = parse_wiki_time(raw["Start_date"])
    end_at = parse_wiki_time(raw.get("End_date", raw["Start_date"]))
    return RaidSeason(season, label, start_at, end_at, label.split(":", 1)[0], raw.get("Environment", ""))


def query_window(connection: sqlite3.Connection, raid: RaidSeason, query: DiscoveryQuery, now: datetime, requested_season: bool, overlap_seconds: int) -> tuple[datetime, datetime]:
    end = min(collection_end(raid), now)
    if requested_season:
        return raid.start_at, end
    row = connection.execute("SELECT last_successful_poll_at FROM query_cursors WHERE season=? AND query_language=? AND query_text=?", (raid.season, query.language, query.text)).fetchone()
    if row is None:
        return raid.start_at, end
    start = max(raid.start_at, parse_time(str(row[0])) - timedelta(seconds=overlap_seconds))
    return min(start, end), end


def collection_end(raid: RaidSeason) -> datetime:
    """Include post-raid uploads through two weeks after the raid starts."""
    return raid.start_at + timedelta(days=DEFAULT_COLLECTION_DAYS)


def insert_run(connection: sqlite3.Connection, started_at: str, status: str, raid: RaidSeason | None, error: str | None) -> int:
    cursor = connection.execute("INSERT INTO discovery_runs(started_at, finished_at, status, raid_season, raid_label, error_message) VALUES (?, ?, ?, ?, ?, ?)", (started_at, started_at if status != "running" else None, status, raid.season if raid else None, raid.label if raid else None, error))
    connection.commit()
    return int(cursor.lastrowid)


def upsert_video(connection: sqlite3.Connection, video: DiscoveredVideo, seen_at: str) -> None:
    connection.execute("INSERT INTO videos VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT(video_id) DO UPDATE SET title=excluded.title, description=excluded.description, channel_id=excluded.channel_id, channel_title=excluded.channel_title, published_at=excluded.published_at, thumbnail_url=excluded.thumbnail_url, last_seen_at=excluded.last_seen_at", (video.video_id, video.title, video.description, video.channel_id, video.channel_title, video.published_at, video.thumbnail_url, seen_at, seen_at))


def update_hydrated_video(connection: sqlite3.Connection, video: DiscoveredVideo) -> int:
    """Update authoritative metadata without changing discovery timestamps."""
    cursor = connection.execute(
        """
        UPDATE videos
        SET title=?, description=?, channel_id=?, channel_title=?, published_at=?, thumbnail_url=?
        WHERE video_id=?
          AND (title IS NOT ? OR description IS NOT ? OR channel_id IS NOT ?
               OR channel_title IS NOT ? OR published_at IS NOT ? OR thumbnail_url IS NOT ?)
        """,
        (
            video.title, video.description, video.channel_id, video.channel_title,
            video.published_at, video.thumbnail_url, video.video_id,
            video.title, video.description, video.channel_id, video.channel_title,
            video.published_at, video.thumbnail_url,
        ),
    )
    return int(cursor.rowcount)


def insert_discovery(connection: sqlite3.Connection, run_id: int, video: DiscoveredVideo, query: DiscoveryQuery, position: int, seen_at: str) -> bool:
    cursor = connection.execute("INSERT OR IGNORE INTO discoveries(run_id, video_id, query_language, query_text, result_position, discovered_at) VALUES (?, ?, ?, ?, ?, ?)", (run_id, video.video_id, query.language, query.text, position, seen_at))
    return cursor.rowcount == 1


def upsert_cursor(connection: sqlite3.Connection, raid: RaidSeason, query: DiscoveryQuery, now: datetime) -> None:
    connection.execute("INSERT INTO query_cursors VALUES (?, ?, ?, ?) ON CONFLICT(season, query_language, query_text) DO UPDATE SET last_successful_poll_at=excluded.last_successful_poll_at", (raid.season, query.language, query.text, format_time(now)))


class YouTubeProvider:
    def __init__(self, api_key: str | None, *, query_slice_hours: int = DEFAULT_QUERY_SLICE_HOURS) -> None:
        if query_slice_hours < 0:
            raise ValueError("query_slice_hours must be zero or positive")
        self.api_key = api_key
        self.query_slice_hours = query_slice_hours
    def queries(self, raid: RaidSeason) -> Sequence[DiscoveryQuery]:
        names = boss_names(raid)
        japanese_names = dict.fromkeys([names["jp"], *names.get("jp_aliases", [])])
        return (
            *(DiscoveryQuery("jp", f"総力戦 {name}") for name in japanese_names),
            DiscoveryQuery("en", f"blue archive {names['en']}"),
        )
    def search(self, query: DiscoveryQuery, *, published_after: datetime, published_before: datetime, max_results: int) -> list[DiscoveredVideo]:
        if not self.api_key: raise ValueError("YouTube discovery requires --youtube-api-key or YOUTUBE_API_KEY")
        if max_results < 0: raise ValueError("max_results must be zero or positive")
        windows = build_time_windows(
            published_after=published_after,
            published_before=published_before,
            slice_hours=self.query_slice_hours,
        )
        results: list[DiscoveredVideo] = []
        seen: set[str] = set()
        for window_after, window_before in reversed(windows):
            remaining = 0 if max_results == 0 else max_results - len(results)
            if max_results > 0 and remaining <= 0:
                break
            window_results = self._search_window(
                query,
                published_after=window_after,
                published_before=window_before,
                max_results=remaining,
            )
            for result in window_results:
                if result.video_id in seen:
                    continue
                seen.add(result.video_id)
                results.append(result)
                if max_results > 0 and len(results) >= max_results:
                    return list(self.hydrate(results).values())
        return list(self.hydrate(results).values())

    def hydrate(self, videos: Sequence[DiscoveredVideo] | Sequence[str]) -> dict[str, DiscoveredVideo]:
        """Fetch canonical metadata for up to fifty IDs per YouTube API call.

        ``search.list`` deliberately truncates descriptions.  All discovery
        candidates therefore pass through this method before they reach the
        SQLite catalog.  Returned records retain the caller's order.
        """
        if not self.api_key:
            raise ValueError("YouTube discovery requires --youtube-api-key or YOUTUBE_API_KEY")
        video_ids = [item.video_id if isinstance(item, DiscoveredVideo) else item for item in videos]
        if any(not isinstance(video_id, str) or not video_id for video_id in video_ids):
            raise ValueError("YouTube video IDs must be non-empty strings")
        hydrated_by_id: dict[str, DiscoveredVideo] = {}
        requested = set(video_ids)
        for batch in _batches(video_ids, 50):
            hydrated_by_id.update(self._hydrate_batch(batch, requested))
        return {video_id: hydrated_by_id[video_id] for video_id in video_ids if video_id in hydrated_by_id}

    def _hydrate_batch(self, video_ids: Sequence[str], requested: set[str]) -> dict[str, DiscoveredVideo]:
        import httpx
        response = httpx.get(
            YOUTUBE_VIDEOS_URL,
            params={"part": "snippet", "id": ",".join(video_ids), "key": self.api_key},
            timeout=60.0,
        )
        response.raise_for_status()
        hydrated: dict[str, DiscoveredVideo] = {}
        for item in response.json().get("items", []):
            video_id = item.get("id")
            snippet = item.get("snippet") or {}
            if not isinstance(video_id, str) or video_id not in requested:
                continue
            hydrated[video_id] = discovered_video_from_snippet(video_id, snippet)
        return hydrated

    def _search_window(self, query: DiscoveryQuery, *, published_after: datetime, published_before: datetime, max_results: int) -> list[DiscoveredVideo]:
        import httpx
        results: list[DiscoveredVideo] = []
        seen: set[str] = set()
        page_token: str | None = None
        counts = {"raw": 0, "invalid_id": 0, "live": 0, "no_score": 0, "duplicate": 0}
        while max_results == 0 or len(results) < max_results:
            request_size = 50 if max_results == 0 else min(50, max_results - len(results))
            params: dict[str, str] = {
                "part": "snippet", "type": "video", "order": "date", "q": query.text,
                "maxResults": str(request_size),
                "publishedAfter": format_time(published_after),
                "publishedBefore": format_time(published_before), "key": self.api_key,
            }
            if page_token:
                params["pageToken"] = page_token
            response = httpx.get(YOUTUBE_SEARCH_URL, params=params, timeout=60.0)
            response.raise_for_status()
            payload = response.json()
            for item in payload.get("items", []):
                counts["raw"] += 1
                video_id = item.get("id", {}).get("videoId")
                snippet = item.get("snippet") or {}
                title = str(snippet.get("title", ""))
                description = str(snippet.get("description", ""))
                if not isinstance(video_id, str) or not video_id:
                    counts["invalid_id"] += 1
                    continue
                if str(snippet.get("liveBroadcastContent", "none")).lower() in {"live", "upcoming"} or any(pattern.search(f"{title}\n{description}") for pattern in LIVE_ARCHIVE_PATTERNS):
                    counts["live"] += 1
                    continue
                if extract_title_points(title) is None:
                    counts["no_score"] += 1
                    continue
                if video_id in seen:
                    counts["duplicate"] += 1
                    continue
                seen.add(video_id)
                results.append(discovered_video_from_snippet(video_id, snippet))
                if max_results > 0 and len(results) >= max_results:
                    break
            page_token = payload.get("nextPageToken")
            if not isinstance(page_token, str) or not page_token:
                break
        logger.info(
            "YouTube search query=%r after=%s before=%s raw=%d accepted=%d rejected_live=%d rejected_no_score=%d invalid_id=%d duplicates=%d",
            query.text, format_time(published_after), format_time(published_before),
            counts["raw"], len(results), counts["live"], counts["no_score"], counts["invalid_id"], counts["duplicate"],
        )
        return results


def build_time_windows(*, published_after: datetime, published_before: datetime, slice_hours: int) -> tuple[tuple[datetime, datetime], ...]:
    """Split a search range into non-overlapping windows, newest searched first by the caller."""

    start = published_after.astimezone(UTC)
    end = published_before.astimezone(UTC)
    if start >= end:
        return ()
    if slice_hours <= 0:
        return ((start, end),)
    step = timedelta(hours=slice_hours)
    windows: list[tuple[datetime, datetime]] = []
    cursor = start
    while cursor < end:
        window_end = min(cursor + step, end)
        windows.append((cursor, window_end))
        cursor = window_end
    return tuple(windows)


def boss_names(raid: RaidSeason) -> dict[str, object]:
    configured = json.loads(files("kronos_analyzer").joinpath("data/video_discovery_bosses.json").read_text(encoding="utf-8"))
    try: return configured[raid.label]
    except KeyError as exc: raise ValueError(f"No video-discovery boss mapping for {raid.label!r}") from exc


def normalize_raid_season(value: str) -> str:
    normalized = value.strip().upper()
    if not normalized or not normalized.startswith("S") or not normalized[1:].isdigit():
        raise ValueError("raid season must use the form S87")
    return f"S{int(normalized[1:])}"


def _season_video_ids(connection: sqlite3.Connection, season: str) -> list[str]:
    """Return every distinct catalog ID attached to the normalized season."""
    rows = connection.execute(
        """
        SELECT DISTINCT v.video_id
        FROM videos AS v
        JOIN discoveries AS d ON d.video_id = v.video_id
        JOIN discovery_runs AS r ON r.id = d.run_id
        WHERE upper(trim(r.raid_season)) GLOB 'S[0-9]*'
          AND ('S' || CAST(substr(upper(trim(r.raid_season)), 2) AS INTEGER)) = ?
        ORDER BY v.video_id
        """,
        (season,),
    ).fetchall()
    return [str(row[0]) for row in rows]


def _validate_hydration_schema(connection: sqlite3.Connection) -> None:
    required = {
        "videos": {"video_id", "title", "description", "channel_id", "channel_title", "published_at", "thumbnail_url"},
        "discoveries": {"run_id", "video_id"},
        "discovery_runs": {"id", "raid_season"},
    }
    existing = {
        name: {str(column[1]) for column in connection.execute(f"PRAGMA table_info({name})")}
        for name in required
    }
    missing = [name for name, columns in required.items() if not columns.issubset(existing[name])]
    if missing:
        raise ValueError(f"Discovery database is missing required schema: {', '.join(missing)}")


def _batches(values: Sequence[object], size: int) -> tuple[tuple[object, ...], ...]:
    return tuple(tuple(values[index:index + size]) for index in range(0, len(values), size))


def discovered_video_from_snippet(video_id: str, snippet: object) -> DiscoveredVideo:
    values = snippet if isinstance(snippet, dict) else {}
    return DiscoveredVideo(
        video_id,
        str(values.get("title", "")),
        str(values.get("description", "")),
        str(values.get("channelId", "")),
        str(values.get("channelTitle", "")),
        str(values.get("publishedAt", "")),
        thumbnail_url(values.get("thumbnails") or {}),
    )


def acceptable_video(title: str, description: str, live: str) -> bool: return live.lower() not in {"live", "upcoming"} and not any(pattern.search(f"{title}\n{description}") for pattern in LIVE_ARCHIVE_PATTERNS) and extract_title_points(title) is not None
def extract_title_points(title: str) -> str | None:
    for match in TITLE_POINTS_RE.finditer(title):
        digits = match.group("value").replace(",", "").replace(".", "")
        if len(digits) == 8 and digits.isdigit(): return digits
    return None
def thumbnail_url(values: object) -> str | None:
    if not isinstance(values, dict): return None
    for key in ("maxres", "standard", "high", "medium", "default"):
        value = values.get(key)
        if isinstance(value, dict) and isinstance(value.get("url"), str): return value["url"]
    return None
def parse_wiki_time(value: str) -> datetime:
    normalized = value.strip()
    if re.search(r"[+-]\d{2}$", normalized):
        normalized = f"{normalized}:00"
    elif re.search(r"[+-]\d{4}$", normalized):
        normalized = f"{normalized[:-2]}:{normalized[-2:]}"
    for candidate in (normalized, normalized.replace("Z", "+00:00")):
        try:
            parsed = datetime.fromisoformat(candidate)
        except ValueError:
            continue
        return parsed.replace(tzinfo=UTC) if parsed.tzinfo is None else parsed.astimezone(UTC)
    for time_format in ("%m/%d/%Y %H:%M", "%m/%d/%Y %H:%M:%S", "%m/%d/%Y"):
        try:
            return datetime.strptime(normalized, time_format).replace(tzinfo=UTC)
        except ValueError:
            continue
    raise ValueError(f"Unsupported raid timestamp format: {value!r}")
def format_time(value: datetime) -> str: return value.astimezone(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")
def parse_time(value: str) -> datetime: return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(UTC)
