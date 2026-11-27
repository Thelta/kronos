"""Season keys from plana's raid calendar.

A reviewed season is identified by ``<REGION>/<DATE>``, e.g. ``JP/20260902``:
the region and the ``date`` of its Total Assault entry in the ``calendar`` of
plana's ``/v2/manifest.json``. The calendar's own ``season`` (``S91``) is kept
as the season's label. Nothing is guessed: no match, more than one match, a
Grand Assault-only match or a boss that disagrees with the calendar is an error.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Any

PLANA_MANIFEST_URL = "https://d10ckrrtuobdz8.cloudfront.net/v2/manifest.json"
# Homework releases are JP-only for now.
HOMEWORK_REGION = "JP"
SEASON_KEY_PATTERN = re.compile(r"([A-Z]+)/(\d{8})")
_SAFE_PATH_PART = re.compile(r"[A-Za-z0-9_-]+")


class SeasonCalendarError(ValueError):
    pass


@dataclass(frozen=True)
class CalendarSeason:
    """One Total Assault season: ``key`` is ``<region>/<date>``, ``label`` the calendar season (S91)."""

    region: str
    date: str
    label: str
    boss: str
    internal: str

    @property
    def key(self) -> str:
        return f"{self.region}/{self.date}"

    def check_boss(self, boss: str) -> None:
        if boss != self.boss:
            raise SeasonCalendarError(
                f"the analysis boss {boss!r} is not {self.label} ({self.key}) {self.boss!r} in plana's calendar")


def parse_season_key(key: str) -> tuple[str, str]:
    match = SEASON_KEY_PATTERN.fullmatch(key)
    if match is None:
        raise SeasonCalendarError(f"season {key!r} is not <REGION>/<YYYYMMDD>, e.g. JP/20260902")
    return match.group(1), match.group(2)


def load_calendar(source: Path | str | None = None) -> dict[str, Any]:
    """plana's raid calendar: a local manifest/calendar JSON, or the live manifest."""
    if source is None:
        import httpx
        response = httpx.get(PLANA_MANIFEST_URL, timeout=30.0, follow_redirects=True,
                             headers={"User-Agent": "kronos-analyzer"})
        response.raise_for_status()
        payload = response.json()
    else:
        payload = json.loads(Path(source).read_text(encoding="utf-8"))
    calendar = payload.get("calendar", payload) if isinstance(payload, dict) else None
    if not isinstance(calendar, dict) or not isinstance(calendar.get("raid"), dict):
        raise SeasonCalendarError(f"{source or PLANA_MANIFEST_URL} holds no raid calendar")
    return calendar


def lookup_season(calendar: dict[str, Any], season: str, *, region: str = HOMEWORK_REGION) -> CalendarSeason:
    """The Total Assault entry for ``season``: a label (``S91``) in ``region`` or a key (``JP/20260902``)."""
    if "/" in season:
        region, date = parse_season_key(season)
        wanted = lambda entry: str(entry.get("date")) == date  # noqa: E731
    else:
        wanted = lambda entry: entry.get("season") == season  # noqa: E731

    def matching(kind: str) -> list[dict[str, Any]]:
        entries = (calendar.get(kind) or {}).get(region) or []
        return [entry for entry in entries if isinstance(entry, dict) and wanted(entry)]

    matches = matching("raid")
    if not matches:
        if matching("elimination_raid") or matching("eliminate_raid"):
            raise SeasonCalendarError(f"{season} is a Grand Assault in the {region} calendar; its armor cannot be derived")
        raise SeasonCalendarError(f"no {region} Total Assault calendar entry for season {season!r}")
    if len(matches) > 1:
        raise SeasonCalendarError(f"{len(matches)} {region} calendar entries match season {season!r}")
    entry = matches[0]
    found = CalendarSeason(region=region, date=str(entry.get("date") or ""), label=str(entry.get("season") or ""),
                           boss=str(entry.get("label") or ""), internal=str(entry.get("internal") or ""))
    parse_season_key(found.key)
    if _SAFE_PATH_PART.fullmatch(found.internal) is None:
        raise SeasonCalendarError(f"raid key {found.internal!r} is unsafe for a release path")
    return found


__all__ = [
    "CalendarSeason", "HOMEWORK_REGION", "PLANA_MANIFEST_URL", "SEASON_KEY_PATTERN", "SeasonCalendarError",
    "load_calendar", "lookup_season", "parse_season_key",
]
