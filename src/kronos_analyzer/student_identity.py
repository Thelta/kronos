from __future__ import annotations

from dataclasses import dataclass
from importlib.resources import files
import json
from pathlib import Path
from typing import Any, Mapping


DEFAULT_STUDENT_DATA_URL = "https://schaledb.com/data/jp/students.min.json"
DEFAULT_PORTRAIT_URL_TEMPLATE = (
    "https://d10ckrrtuobdz8.cloudfront.net/portraits/{student_id}.webp"
)


@dataclass(frozen=True, slots=True)
class StudentIdentity:
    student_id: str
    dev_name: str
    path_name: str
    display_name: str


@dataclass(frozen=True, slots=True)
class StudentIdentityResolution:
    requested_dev_name: str
    resolved: StudentIdentity | None
    method: str | None
    alias_target: str | None
    candidates: tuple[StudentIdentity, ...] = ()


class StudentIdentityResolver:
    """Resolve model identity labels onto SchaleDB numeric student IDs."""

    def __init__(
        self,
        students: tuple[StudentIdentity, ...],
        aliases: Mapping[str, str] | None = None,
    ) -> None:
        if not students:
            raise ValueError("Student identity table contains no students")
        self.students = students
        self.aliases = {
            str(source).casefold(): str(target)
            for source, target in (aliases or {}).items()
        }
        self._by_dev_name = _index_students(students, lambda student: student.dev_name)
        self._by_path_name = _index_students(students, lambda student: student.path_name)

    @classmethod
    def from_json(
        cls,
        path: str | Path,
        *,
        aliases: Mapping[str, str] | None = None,
    ) -> "StudentIdentityResolver":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_payload(payload, aliases=aliases)

    @classmethod
    def from_payload(
        cls,
        payload: object,
        *,
        aliases: Mapping[str, str] | None = None,
    ) -> "StudentIdentityResolver":
        if not isinstance(payload, dict):
            raise ValueError("Student identity JSON must contain an object")
        students: list[StudentIdentity] = []
        for key, value in payload.items():
            if not isinstance(value, dict):
                continue
            student_id = str(value.get("Id", key))
            dev_name = str(value.get("DevName", "")).strip()
            path_name = str(value.get("PathName", "")).strip()
            display_name = str(value.get("Name", "")).strip()
            if not student_id or not dev_name:
                continue
            students.append(
                StudentIdentity(
                    student_id=student_id,
                    dev_name=dev_name,
                    path_name=path_name,
                    display_name=display_name,
                )
            )
        resolved_aliases = load_default_student_aliases() if aliases is None else aliases
        return cls(tuple(students), resolved_aliases)

    def resolve(self, dev_name: str) -> StudentIdentityResolution:
        requested = str(dev_name).strip()
        if not requested:
            return StudentIdentityResolution(requested, None, None, None)
        direct = self._resolve_key(requested)
        if len(direct) == 1:
            student, method = direct[0]
            return StudentIdentityResolution(
                requested_dev_name=requested,
                resolved=student,
                method=method,
                alias_target=None,
                candidates=(student,),
            )
        if len(direct) > 1:
            return StudentIdentityResolution(
                requested_dev_name=requested,
                resolved=None,
                method=None,
                alias_target=None,
                candidates=tuple(student for student, _ in direct),
            )

        alias_target = self.aliases.get(requested.casefold())
        if alias_target is None:
            return StudentIdentityResolution(requested, None, None, None)
        aliased = self._resolve_key(alias_target)
        if len(aliased) == 1:
            student, method = aliased[0]
            return StudentIdentityResolution(
                requested_dev_name=requested,
                resolved=student,
                method=f"alias:{method}",
                alias_target=alias_target,
                candidates=(student,),
            )
        return StudentIdentityResolution(
            requested_dev_name=requested,
            resolved=None,
            method=None,
            alias_target=alias_target,
            candidates=tuple(student for student, _ in aliased),
        )

    def _resolve_key(self, value: str) -> list[tuple[StudentIdentity, str]]:
        key = value.casefold()
        results: list[tuple[StudentIdentity, str]] = []
        seen: set[str] = set()
        for method, index in (
            ("dev_name", self._by_dev_name),
            ("path_name", self._by_path_name),
        ):
            for student in index.get(key, ()):
                if student.student_id in seen:
                    continue
                seen.add(student.student_id)
                results.append((student, method))
        return results


def load_default_student_aliases() -> dict[str, str]:
    resource = files("kronos_analyzer").joinpath("data/student_devname_aliases.json")
    payload = json.loads(resource.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Student DevName aliases must contain an object")
    return {str(key): str(value) for key, value in payload.items()}


def student_portrait_url(
    student_id: str | int,
    template: str = DEFAULT_PORTRAIT_URL_TEMPLATE,
) -> str:
    return template.format(student_id=str(student_id))


def _index_students(
    students: tuple[StudentIdentity, ...],
    value_getter: Any,
) -> dict[str, tuple[StudentIdentity, ...]]:
    grouped: dict[str, list[StudentIdentity]] = {}
    for student in students:
        value = str(value_getter(student)).strip()
        if value:
            grouped.setdefault(value.casefold(), []).append(student)
    return {key: tuple(value) for key, value in grouped.items()}


__all__ = [
    "DEFAULT_PORTRAIT_URL_TEMPLATE",
    "DEFAULT_STUDENT_DATA_URL",
    "StudentIdentity",
    "StudentIdentityResolution",
    "StudentIdentityResolver",
    "load_default_student_aliases",
    "student_portrait_url",
]
