"""Find likely HP digit-loss drops in analysis artifacts without mutating them.

The probe looks for an abrupt decrease that is close to a whole decimal prefix
(for example, 109,255,974 -> 10,925,564).  It reports whether later primary
OCR evidence in the same analyzed team recovers above the pre-drop value.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _primary_hp(diagnostics_json: str | None) -> tuple[int | None, str | None]:
    if not diagnostics_json:
        return None, None
    diagnostics = json.loads(diagnostics_json)
    for field in diagnostics.get("fields", []):
        if not isinstance(field, dict) or field.get("name") != "boss_hp":
            continue
        primary = field.get("primary")
        if not isinstance(primary, dict):
            return None, None
        value = primary.get("value")
        hp = (
            value[0]
            if isinstance(value, list)
            and value
            and isinstance(value[0], int)
            and not isinstance(value[0], bool)
            else None
        )
        issue = primary.get("issue")
        return hp, issue if isinstance(issue, str) else None
    return None, None


def _lost_decimal_prefix(previous: int, candidate: int) -> int | None:
    """Return a plausible missing prefix amount, restricted to strong cases."""
    if candidate < 0 or previous <= candidate:
        return None
    difference = previous - candidate
    for prefix in (10_000_000, 100_000_000, 1_000_000_000):
        # Allow real damage between adjacent sampled frames while still
        # requiring the drop to be tightly centered on one decimal prefix.
        if abs(difference - prefix) <= prefix * 0.03:
            return prefix
    return None


def probe(path: Path) -> list[dict[str, Any]]:
    import duckdb

    connection = duckdb.connect(str(path), read_only=True)
    try:
        rows = connection.execute(
            """
            SELECT events.frame_index, events.video_time_ms,
                   resolutions.attempt_index, resolutions.team_index,
                   events.scene_payload_json, events.scene_diagnostics_json
            FROM frame_events AS events
            LEFT JOIN raid_timer_resolutions AS resolutions USING (frame_index)
            WHERE events.scene = 'raid'
            ORDER BY events.frame_index
            """
        ).fetchall()
    finally:
        connection.close()

    teams: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for frame_index, video_time_ms, attempt_index, team_index, payload_json, diagnostics_json in rows:
        if attempt_index is None or team_index is None:
            continue
        payload = json.loads(payload_json)
        hp = payload.get("boss_remaining_hp")
        if isinstance(hp, bool) or not isinstance(hp, int):
            continue
        primary_hp, primary_issue = _primary_hp(diagnostics_json)
        teams.setdefault((int(attempt_index), int(team_index)), []).append(
            {
                "frame_index": int(frame_index),
                "video_time_ms": int(video_time_ms),
                "timer": payload.get("timer"),
                "hp": hp,
                "primary_hp": primary_hp,
                "primary_issue": primary_issue,
            }
        )

    findings: list[dict[str, Any]] = []
    for (attempt_index, team_index), samples in teams.items():
        for position in range(1, len(samples)):
            before = samples[position - 1]
            sample = samples[position]
            prefix = _lost_decimal_prefix(before["hp"], sample["hp"])
            if prefix is None:
                continue
            recovery = next(
                (
                    later
                    for later in samples[position + 1 :]
                    if later["primary_hp"] is not None
                    and later["primary_hp"] >= before["hp"] - prefix * 0.10
                ),
                None,
            )
            findings.append(
                {
                    "analysis": str(path),
                    "attempt_index": attempt_index,
                    "team_index": team_index,
                    "missing_prefix": prefix,
                    "before": before,
                    "drop": sample,
                    "recovery": recovery,
                }
            )
    return findings


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    paths = sorted(args.root.glob("*.analysis.duckdb")) if args.root.is_dir() else [args.root]
    findings: list[dict[str, Any]] = []
    for path in paths:
        try:
            findings.extend(probe(path))
        except Exception as exc:  # diagnostic tool: keep scanning the corpus
            print(json.dumps({"analysis": str(path), "error": str(exc)}))
    print(json.dumps(findings, indent=2))


if __name__ == "__main__":
    main()
