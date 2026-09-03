"""Bilingual SchaleDB student catalog loading and cache management."""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import extract

SCHALEDB_STUDENTS_URL = "https://schaledb.com/data/{language}/students.min.json"


@dataclass(frozen=True, slots=True)
class StudentData:
    alias_index: dict[str, str]
    role_by_name: dict[str, str]
    sid_by_name: dict[str, str]
    jp_name_by_name: dict[str, str]
    en_catalog_sha256: str
    jp_catalog_sha256: str


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ensure_student_catalogs(cache_dir: Path, *, refresh: bool = False) -> tuple[Path, Path]:
    """Return cached EN/JP datasets, refreshing only when explicitly requested.

    A failed refresh deliberately falls back to a complete existing cache.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    paths = (cache_dir / "students.en.min.json", cache_dir / "students.jp.min.json")
    if refresh:
        try:
            import httpx
            downloads: list[bytes] = []
            for language in ("en", "jp"):
                response = httpx.get(SCHALEDB_STUDENTS_URL.format(language=language), timeout=30.0)
                response.raise_for_status()
                # Validate before replacing a useful cache entry.
                payload = response.json()
                if not isinstance(payload, dict):
                    raise ValueError(f"SchaleDB {language} dataset is not an object")
                downloads.append(response.content)
            _replace_catalog_pair(paths, tuple(downloads))
        except Exception:
            if all(path.is_file() and path.stat().st_size for path in paths):
                return paths
            raise
    if not all(path.is_file() and path.stat().st_size for path in paths):
        missing = ", ".join(str(path) for path in paths if not path.is_file() or not path.stat().st_size)
        raise FileNotFoundError(
            f"SchaleDB student cache is missing ({missing}); rerun with --refresh-students"
        )
    return paths


def _replace_catalog_pair(paths: tuple[Path, Path], contents: tuple[bytes, bytes]) -> None:
    """Replace both catalog files as a recoverable pair.

    New bytes are fully written beside the cache first. Existing files are kept
    as temporary siblings until both replacements succeed, then restored on any
    failure. This prevents a half-refreshed EN/JP catalog pair from becoming
    the fallback cache.
    """
    suffix = f".{uuid.uuid4().hex}.tmp"
    temporary = tuple(path.with_name(path.name + suffix) for path in paths)
    backups = tuple(path.with_name(path.name + suffix + ".bak") for path in paths)
    originals = tuple(path.exists() for path in paths)
    replaced = [False, False]
    backed_up = [False, False]
    try:
        for path, content in zip(temporary, contents, strict=True):
            path.write_bytes(content)
        for index, path in enumerate(paths):
            if originals[index]:
                os.replace(path, backups[index])
                backed_up[index] = True
        for index, path in enumerate(paths):
            os.replace(temporary[index], path)
            replaced[index] = True
    except Exception:
        for index, path in enumerate(paths):
            if replaced[index] and path.exists():
                path.unlink()
            if backed_up[index] and backups[index].exists():
                os.replace(backups[index], path)
        raise
    finally:
        for path in (*temporary, *backups):
            if path.exists():
                path.unlink()


def load_student_data(en_path: Path, jp_path: Path) -> StudentData:
    en = _load(en_path)
    jp = _load(jp_path)
    ids = dict.fromkeys([*en.keys(), *jp.keys()])
    names: list[str] = []
    aliases: dict[str, list[str]] = {}
    roles: dict[str, str] = {}
    sids: dict[str, str] = {}
    jp_names: dict[str, str] = {}
    for sid in ids:
        en_entry = en.get(sid)
        jp_entry = jp.get(sid)
        canonical = _name(en_entry) or _name(jp_entry)
        if not canonical:
            continue
        names.append(canonical)
        sids[canonical] = str(sid)
        localized = _name(jp_entry)
        if localized:
            jp_names[canonical] = localized
        values = aliases.setdefault(canonical, [])
        for entry in (en_entry, jp_entry):
            values.extend(_aliases(entry))
        role = _role(en_entry) or _role(jp_entry)
        if role:
            roles[canonical] = role
    return StudentData(
        alias_index=extract.build_student_alias_index(names, search_tags_by_name=aliases),
        role_by_name=roles,
        sid_by_name=sids,
        jp_name_by_name=jp_names,
        en_catalog_sha256=sha256_file(en_path),
        jp_catalog_sha256=sha256_file(jp_path),
    )


def _load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"SchaleDB dataset {path} must be a JSON object")
    return value


def _name(entry: Any) -> str | None:
    if not isinstance(entry, dict):
        return None
    value = entry.get("Name", entry.get("name"))
    return value.strip() if isinstance(value, str) and value.strip() else None


def _aliases(entry: Any) -> list[str]:
    if not isinstance(entry, dict):
        return []
    values: list[str] = []
    for key in ("SearchTags", "search_tags"):
        raw = entry.get(key)
        if isinstance(raw, list):
            values.extend(str(value).strip() for value in raw if str(value).strip())
    for key in ("Name", "name", "PathName", "path_name", "DevName", "dev_name"):
        raw = entry.get(key)
        if isinstance(raw, str) and raw.strip():
            values.append(raw.strip())
    return values


def _role(entry: Any) -> str | None:
    if not isinstance(entry, dict):
        return None
    value = entry.get("SquadType", entry.get("squad_type"))
    if value == "Main":
        return "striker"
    if value == "Support":
        return "special"
    return None
