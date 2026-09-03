"""Batch orchestration for discovery descriptions and parser persistence."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import ParserConfig
from .discovery import normalize_season, read_discovery_videos
from .pipeline import PARSER_VERSION, parse_team_compositions
from .storage import DescriptionStore
from .students import StudentData, ensure_student_catalogs, load_student_data


@dataclass(frozen=True, slots=True)
class BatchSummary:
    output: Path
    run_id: int
    selected: int
    completed: int
    skipped: int
    failed: int

    def as_dict(self) -> dict[str, object]:
        return {"output": str(self.output), "run_id": self.run_id, "selected": self.selected, "completed": self.completed, "skipped": self.skipped, "failed": self.failed}


def model_config_for_fingerprint(config: ParserConfig) -> dict[str, Any]:
    """Only settings that can alter parser output belong in the fingerprint."""
    return {
        "model": config.model_alias, "base_url": config.base_url, "seed": config.seed,
        "max_tokens": config.max_tokens, "temperature": config.temperature, "top_p": config.top_p,
        "include_thoughts": config.include_thoughts, "thinking_budget": config.thinking_budget,
        "thinking_level": config.thinking_level,
    }


def parse_descriptions(*, raid_season: str, discovery_db: Path, output: Path, student_cache: Path, refresh_students: bool, config: ParserConfig, limit: int | None = None, video_ids: tuple[str, ...] = (), force: bool = False) -> BatchSummary:
    season = normalize_season(raid_season)
    en_path, jp_path = ensure_student_catalogs(student_cache, refresh=refresh_students)
    students = load_student_data(en_path, jp_path)
    videos = read_discovery_videos(discovery_db, raid_season=season, limit=limit, video_ids=video_ids)
    model_config = model_config_for_fingerprint(config)
    store = DescriptionStore(output)
    completed = skipped = failed = 0
    run_id = store.start_run(season=season, model_config=model_config, en_hash=students.en_catalog_sha256, jp_hash=students.jp_catalog_sha256, selected=len(videos))
    try:
        for ordinal, video in enumerate(videos, start=1):
            description_hash = hashlib.sha256(video.description.encode("utf-8")).hexdigest()
            fingerprint = parser_fingerprint(video.video_id, description_hash, model_config, students)
            previous = None if force else store.existing_terminal_parse(video.video_id, fingerprint)
            if previous is not None:
                store.add_item(run_id, ordinal, video.video_id, "skipped", parse_id=previous)
                skipped += 1
                continue
            try:
                result, trace = parse_team_compositions(video.description, config, student_alias_index=students.alias_index, student_roles_by_name=students.role_by_name, student_ids_by_name=students.sid_by_name)
                parse_id = store.save_completed_item(run_id=run_id, ordinal=ordinal, video=video, fingerprint=fingerprint, description_hash=description_hash, model_config=model_config, en_hash=students.en_catalog_sha256, jp_hash=students.jp_catalog_sha256, result=result, trace=trace, jp_names=students.jp_name_by_name)
                completed += 1
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                parse_id = store.save_failed_item(run_id=run_id, ordinal=ordinal, video=video, fingerprint=fingerprint, description_hash=description_hash, model_config=model_config, en_hash=students.en_catalog_sha256, jp_hash=students.jp_catalog_sha256, error=error)
                failed += 1
        store.finish_run(run_id, completed=completed, skipped=skipped, failed=failed)
    except Exception as exc:
        store.finish_run(run_id, completed=completed, skipped=skipped, failed=failed, fatal_error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        store.close()
    return BatchSummary(output=output, run_id=run_id, selected=len(videos), completed=completed, skipped=skipped, failed=failed)


def parser_fingerprint(video_id: str, description_sha256: str, model_config: dict[str, Any], students: StudentData) -> str:
    payload = {"video_id": video_id, "description_sha256": description_sha256, "parser_version": PARSER_VERSION, "model_config": model_config, "en_catalog_sha256": students.en_catalog_sha256, "jp_catalog_sha256": students.jp_catalog_sha256}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
