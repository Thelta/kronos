"""Dedicated SQLite persistence for description-parser evidence."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from . import extract
from .discovery import DiscoveryVideo
from .pipeline import PARSER_VERSION


def utc_now() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


class DescriptionStore:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(path)
        self.connection.row_factory = sqlite3.Row
        self.connection.execute("PRAGMA foreign_keys=ON")
        self._initialize()

    def close(self) -> None:
        self.connection.close()

    def _initialize(self) -> None:
        self.connection.executescript("""
        CREATE TABLE IF NOT EXISTS description_parser_runs (
          id INTEGER PRIMARY KEY AUTOINCREMENT, started_at TEXT NOT NULL, finished_at TEXT,
          status TEXT NOT NULL, raid_season TEXT NOT NULL, parser_version TEXT NOT NULL,
          model_config_json TEXT NOT NULL, en_catalog_sha256 TEXT NOT NULL, jp_catalog_sha256 TEXT NOT NULL,
          selected_count INTEGER NOT NULL DEFAULT 0, completed_count INTEGER NOT NULL DEFAULT 0,
          skipped_count INTEGER NOT NULL DEFAULT 0, failed_count INTEGER NOT NULL DEFAULT 0, fatal_error TEXT
        );
        CREATE TABLE IF NOT EXISTS description_run_items (
          id INTEGER PRIMARY KEY AUTOINCREMENT, run_id INTEGER NOT NULL, ordinal INTEGER NOT NULL,
          video_id TEXT NOT NULL, status TEXT NOT NULL, parse_id INTEGER, error TEXT,
          FOREIGN KEY(run_id) REFERENCES description_parser_runs(id),
          FOREIGN KEY(parse_id) REFERENCES description_parses(id), UNIQUE(run_id, ordinal)
        );
        CREATE TABLE IF NOT EXISTS description_parses (
          id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL, video_id TEXT NOT NULL,
          title TEXT NOT NULL, description TEXT NOT NULL, published_at TEXT NOT NULL, raid_label TEXT NOT NULL,
          video_url TEXT NOT NULL, title_score INTEGER NOT NULL, input_sha256 TEXT NOT NULL,
          fingerprint TEXT NOT NULL, parser_version TEXT NOT NULL, model_config_json TEXT NOT NULL,
          en_catalog_sha256 TEXT NOT NULL, jp_catalog_sha256 TEXT NOT NULL, result_json TEXT NOT NULL,
          trace_json TEXT NOT NULL, request_count INTEGER NOT NULL, parse_status TEXT NOT NULL, error TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_description_parses_lookup ON description_parses(video_id, fingerprint, id DESC);
        CREATE TABLE IF NOT EXISTS description_teams (
          id INTEGER PRIMARY KEY AUTOINCREMENT, parse_id INTEGER NOT NULL, team_index INTEGER NOT NULL,
          header TEXT NOT NULL, penalties_json TEXT NOT NULL,
          FOREIGN KEY(parse_id) REFERENCES description_parses(id) ON DELETE CASCADE, UNIQUE(parse_id, team_index)
        );
        CREATE TABLE IF NOT EXISTS description_team_members (
          id INTEGER PRIMARY KEY AUTOINCREMENT, team_id INTEGER NOT NULL, slot_index INTEGER NOT NULL,
          student_id TEXT, student_en_name TEXT NOT NULL, student_jp_name TEXT, level INTEGER, star INTEGER,
          weapon_star INTEGER, equipment_levels_json TEXT, affection_json TEXT, bonus_stats_json TEXT,
          skill_levels TEXT, explicit_slot INTEGER NOT NULL, raw_line TEXT NOT NULL, issues_json TEXT NOT NULL,
          FOREIGN KEY(team_id) REFERENCES description_teams(id) ON DELETE CASCADE
        );
        """)
        self.connection.commit()

    def start_run(self, *, season: str, model_config: dict[str, Any], en_hash: str, jp_hash: str, selected: int) -> int:
        cursor = self.connection.execute(
            "INSERT INTO description_parser_runs(started_at,status,raid_season,parser_version,model_config_json,en_catalog_sha256,jp_catalog_sha256,selected_count) VALUES (?,?,?,?,?,?,?,?)",
            (utc_now(), "running", season, PARSER_VERSION, _json(model_config), en_hash, jp_hash, selected),
        )
        self.connection.commit()
        return int(cursor.lastrowid)

    def finish_run(self, run_id: int, *, completed: int, skipped: int, failed: int, fatal_error: str | None = None) -> None:
        status = "failed" if fatal_error else "partial_failure" if failed else "completed"
        self.connection.execute(
            "UPDATE description_parser_runs SET finished_at=?,status=?,completed_count=?,skipped_count=?,failed_count=?,fatal_error=? WHERE id=?",
            (utc_now(), status, completed, skipped, failed, fatal_error, run_id),
        )
        self.connection.commit()

    def existing_terminal_parse(self, video_id: str, fingerprint: str) -> int | None:
        row = self.connection.execute(
            "SELECT id FROM description_parses WHERE video_id=? AND fingerprint=? AND error IS NULL AND parse_status IN ('present','uncertain','not_present') ORDER BY id DESC LIMIT 1",
            (video_id, fingerprint),
        ).fetchone()
        return int(row["id"]) if row else None

    def add_item(self, run_id: int, ordinal: int, video_id: str, status: str, parse_id: int | None = None, error: str | None = None) -> None:
        self.connection.execute(
            "INSERT INTO description_run_items(run_id,ordinal,video_id,status,parse_id,error) VALUES (?,?,?,?,?,?)",
            (run_id, ordinal, video_id, status, parse_id, error),
        )
        self.connection.commit()

    def save_completed_item(self, *, run_id: int, ordinal: int, video: DiscoveryVideo, fingerprint: str, description_hash: str, model_config: dict[str, Any], en_hash: str, jp_hash: str, result: extract.TeamCompositionParseResult, trace: dict[str, Any], jp_names: dict[str, str]) -> int:
        """Commit a result, its normalized rows, and its run item atomically."""
        request_count = int(trace.get("request_count", 0))
        with self.connection:
            cursor = self.connection.execute(
                """INSERT INTO description_parses(created_at,video_id,title,description,published_at,raid_label,video_url,title_score,input_sha256,fingerprint,parser_version,model_config_json,en_catalog_sha256,jp_catalog_sha256,result_json,trace_json,request_count,parse_status,error)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,NULL)""",
                (utc_now(), video.video_id, video.title, video.description, video.published_at, video.label, video.url, video.title_score, description_hash, fingerprint, PARSER_VERSION, _json(model_config), en_hash, jp_hash, _json(asdict(result)), _json(trace), request_count, result.status),
            )
            parse_id = int(cursor.lastrowid)
            for team in result.teams:
                team_id = int(self.connection.execute(
                    "INSERT INTO description_teams(parse_id,team_index,header,penalties_json) VALUES (?,?,?,?)",
                    (parse_id, team.team_index, team.header, _json(team.penalties)),
                ).lastrowid)
                self.connection.executemany(
                    """INSERT INTO description_team_members(team_id,slot_index,student_id,student_en_name,student_jp_name,level,star,weapon_star,equipment_levels_json,affection_json,bonus_stats_json,skill_levels,explicit_slot,raw_line,issues_json)
                    VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    [(
                        team_id, member.slot_index, member.sid, member.student, jp_names.get(member.student), member.level, member.star, member.weapon_star,
                        _optional_json(member.equipment_levels), _optional_json(member.affection), _optional_json(member.bonus_stats), member.skill_levels,
                        int(member.explicit_slot), member.raw_line, _json(member.issues),
                    ) for member in team.members],
                )
            self._insert_item(run_id, ordinal, video.video_id, "completed", parse_id=parse_id)
        return parse_id

    def save_failed_item(self, *, run_id: int, ordinal: int, video: DiscoveryVideo, fingerprint: str, description_hash: str, model_config: dict[str, Any], en_hash: str, jp_hash: str, error: str) -> int:
        """Commit a failure snapshot and its run item atomically."""
        with self.connection:
            cursor = self.connection.execute(
                """INSERT INTO description_parses(created_at,video_id,title,description,published_at,raid_label,video_url,title_score,input_sha256,fingerprint,parser_version,model_config_json,en_catalog_sha256,jp_catalog_sha256,result_json,trace_json,request_count,parse_status,error)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (utc_now(), video.video_id, video.title, video.description, video.published_at, video.label, video.url, video.title_score, description_hash, fingerprint, PARSER_VERSION, _json(model_config), en_hash, jp_hash, "{}", "{}", 0, "failed", error),
            )
            parse_id = int(cursor.lastrowid)
            self._insert_item(run_id, ordinal, video.video_id, "failed", parse_id=parse_id, error=error)
        return parse_id

    def _insert_item(self, run_id: int, ordinal: int, video_id: str, status: str, *, parse_id: int | None = None, error: str | None = None) -> None:
        self.connection.execute(
            "INSERT INTO description_run_items(run_id,ordinal,video_id,status,parse_id,error) VALUES (?,?,?,?,?,?)",
            (run_id, ordinal, video_id, status, parse_id, error),
        )


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _optional_json(value: Any) -> str | None:
    return _json(value) if value is not None else None
