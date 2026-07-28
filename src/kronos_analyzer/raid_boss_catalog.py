from __future__ import annotations

from dataclasses import dataclass
from importlib.resources import files
import json
from typing import Any


@dataclass(frozen=True)
class RaidBossDefinition:
    label: str
    timer_seconds: int
    names: dict[str, str]

    @property
    def timer_max_ms(self) -> int:
        return self.timer_seconds * 1000


def load_raid_boss_catalog() -> dict[str, RaidBossDefinition]:
    payload = json.loads(
        files("kronos_analyzer")
        .joinpath("data/video_discovery_bosses.json")
        .read_text(encoding="utf-8")
    )
    if not isinstance(payload, dict):
        raise ValueError("Raid boss catalog must be a JSON object")
    result: dict[str, RaidBossDefinition] = {}
    for label, raw in payload.items():
        if not isinstance(label, str) or not isinstance(raw, dict):
            raise ValueError("Raid boss catalog entries must be objects keyed by label")
        seconds = raw.get("timer_seconds")
        if isinstance(seconds, bool) or not isinstance(seconds, int) or seconds <= 0:
            raise ValueError(f"Raid boss {label!r} has invalid timer_seconds {seconds!r}")
        names = {
            key: value
            for key, value in raw.items()
            if key != "timer_seconds" and isinstance(key, str) and isinstance(value, str)
        }
        result[label] = RaidBossDefinition(label, seconds, names)
    return result


def resolve_raid_boss(value: str) -> RaidBossDefinition:
    requested = value.strip().casefold()
    if not requested:
        raise ValueError("Raid boss must not be empty")
    catalog = load_raid_boss_catalog()
    matches: list[RaidBossDefinition] = []
    for definition in catalog.values():
        aliases = {definition.label.casefold(), *(name.casefold() for name in definition.names.values())}
        if requested in aliases:
            matches.append(definition)
    if not matches:
        raise ValueError(
            f"Unknown raid boss {value!r}; available bosses: "
            + ", ".join(sorted(catalog))
        )
    if len(matches) != 1:
        raise ValueError(f"Raid boss {value!r} is ambiguous")
    return matches[0]


def boss_catalog_payload() -> list[dict[str, Any]]:
    return [
        {
            "label": definition.label,
            "timer_seconds": definition.timer_seconds,
            "names": dict(definition.names),
        }
        for definition in load_raid_boss_catalog().values()
    ]


__all__ = [
    "RaidBossDefinition",
    "boss_catalog_payload",
    "load_raid_boss_catalog",
    "resolve_raid_boss",
]
