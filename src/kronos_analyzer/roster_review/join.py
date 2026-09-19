"""Shared identity join: portrait label / OCR reading -> SchaleDB student id.

Every signal names students differently. The skill recogniser emits portrait
labels, the formation screen emits OCR'd JP display names, the description
parser already emits numeric ids. Review only means something if all three land
in one namespace, so all of them are funnelled through here.

Two things this module refuses to paper over:

*Portrait coverage.* ``data/skill_portrait_students.json`` is generated from
game data by ``tools/build_portrait_student_join.py`` and records which tier
resolved each portrait. A portrait that is absent is reported, never guessed at
by stripping a trailing ``_<digits>`` -- that transform is wrong for students
whose own ``DevName`` ends that way (``CH0355_02`` is a student, not a variant
of ``CH0355``).

*Students that share a display name.* Two records are named ``ホシノ（臨戦）``
and two are named ``シュン（水着）``, in both locales. They are **not** duplicates:
they have different ``DevName``s, different ``PathName``s
(``hoshino_battle_tank`` vs ``hoshino_battle_dealer``) and, decisively,
different skill-card portraits, so the card recogniser already tells them apart.

Merging them would throw away a distinction the model successfully makes and
would make it impossible to record a roster containing the one that lost. So
nothing is merged. Instead a shared folded name is treated as what it actually
is: *the name alone cannot identify this student*. Text-based signals resolve
such a reading to a set of candidates and say so; portrait-based signals resolve
it outright. :func:`fold_key` collisions are still detected -- only the
conclusion drawn from them changed.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from importlib.resources import files
from pathlib import Path
from typing import Mapping

from ..name_normalization import fold_key

PORTRAIT_PREFIX = "Skill_Portrait_"


@dataclass(frozen=True, slots=True)
class Student:
    sid: str
    name: str        # JP display name -- the matching and merging key
    name_en: str     # EN display name -- presentation only, never matched on
    dev_name: str
    path_name: str
    role: str | None = None  # striker | special, from SchaleDB SquadType

    @property
    def label(self) -> str:
        return f"{self.name} / {self.name_en}" if self.name_en else self.name


@dataclass(frozen=True, slots=True)
class PortraitResolution:
    """A portrait label mapped onto a student, with its provenance kept."""

    sid: str
    source: str


@dataclass(frozen=True, slots=True)
class NameResolution:
    """An OCR reading mapped onto the student(s) that name can refer to.

    ``sids`` holds every candidate. More than one means the reading is correct
    but insufficient -- two students really do share this name -- and the caller
    must publish all of them rather than pick, because picking is a silent wrong
    answer half the time.

    ``reading_length`` and ``matched_length`` are carried so the short-name
    attractor effect stays measurable downstream: two-character roster entries
    such as ``ケイ`` absorb garbage readings, and the only way to quantify that
    later is to have recorded how much text was thrown away at match time.
    """

    sids: tuple[str, ...]
    fold: str
    reading: str
    reading_length: int
    matched_name: str
    matched_length: int

    @property
    def ambiguous(self) -> bool:
        return len(self.sids) > 1


@dataclass(frozen=True, slots=True)
class StudentJoin:
    students: Mapping[str, Student]
    portraits: Mapping[str, PortraitResolution]
    _portraits_folded: Mapping[str, PortraitResolution]
    _sids_by_fold: Mapping[str, tuple[str, ...]]
    # Folded display name -> the students sharing it. Non-empty means those
    # students cannot be told apart by name; it does NOT mean they are the same.
    name_collisions: Mapping[str, tuple[str, ...]]
    unresolved_portraits: set[str] = field(default_factory=set)

    def name(self, sid: str | None) -> str:
        student = self.students.get(str(sid)) if sid is not None else None
        return student.name if student is not None else (str(sid) if sid else "")

    def name_en(self, sid: str | None) -> str:
        student = self.students.get(str(sid)) if sid is not None else None
        return student.name_en if student is not None else ""

    def path_name(self, sid: str | None) -> str:
        student = self.students.get(str(sid)) if sid is not None else None
        return student.path_name if student is not None else ""

    def role(self, sid: str | None) -> str | None:
        """Canonical team role from SchaleDB, when the catalog supplied it."""
        student = self.students.get(str(sid)) if sid is not None else None
        return student.role if student is not None else None

    def shares_name_with(self, sid: str | None) -> tuple[str, ...]:
        """Every student sharing this one's folded display name, including it.

        Length 1 for the overwhelming majority. Used to decide whether a claim
        that arrived as a bare sid was, in truth, resolved from text that could
        not have distinguished them.
        """
        student = self.students.get(str(sid)) if sid is not None else None
        if student is None or not student.name:
            return (str(sid),) if sid else ()
        return self._sids_by_fold.get(fold_key(student.name), (str(sid),))

    def sid_for_portrait(self, portrait: str) -> PortraitResolution | None:
        """Resolve a recogniser portrait label; record misses for reporting.

        Portraits are unambiguous even where names are not, which is exactly
        why the name collisions must not be collapsed: this is the evidence
        that separates them.
        """
        resolution = self.portraits.get(portrait)
        if resolution is None:
            # SchaleDB spells PathName lowercase, asset labels keep the
            # original capitalisation; the generator verifies no two students
            # collide once folded, so this is a spelling fix, not a guess.
            resolution = self._portraits_folded.get(portrait.casefold())
        if resolution is None:
            self.unresolved_portraits.add(portrait)
            return None
        return resolution

    def sid_for_reading(self, reading: str) -> NameResolution | None:
        fold = fold_key(reading)
        sids = self._sids_by_fold.get(fold)
        if not sids:
            return None
        matched = self.students[sids[0]].name
        return NameResolution(
            sids=sids,
            fold=fold,
            reading=reading,
            reading_length=len(reading),
            matched_name=matched,
            matched_length=len(matched),
        )

    def knows_reading(self, reading: str) -> bool:
        return fold_key(reading) in self._sids_by_fold


def _load_resource(name: str) -> object:
    return json.loads(
        files("kronos_analyzer").joinpath(f"data/{name}").read_text(encoding="utf-8")
    )


def load_join(
    *,
    portraits_path: str | Path | None = None,
    students_path: str | Path | None = None,
) -> StudentJoin:
    """Load the committed identity join.

    Names come from the generated resource, not from ``.cache/schaledb`` --
    that directory is gitignored, so depending on it would leave a fresh
    checkout unable to render a single student name. Regenerate with
    ``tools/build_portrait_student_join.py`` when SchaleDB changes.
    """
    payload = (
        json.loads(Path(portraits_path).read_text(encoding="utf-8"))
        if portraits_path is not None
        else _load_resource("skill_portrait_students.json")
    )
    if not isinstance(payload, dict) or "students" not in payload:
        raise ValueError(
            "skill_portrait_students.json is stale; regenerate it with "
            "tools/build_portrait_student_join.py")
    portrait_payload: dict = payload["portraits"]
    catalog: dict[str, object] = {}
    if students_path is not None:
        loaded_catalog = json.loads(Path(students_path).read_text(encoding="utf-8"))
        if not isinstance(loaded_catalog, dict):
            raise ValueError("SchaleDB students catalog must be a JSON object")
        catalog = {str(key): value for key, value in loaded_catalog.items()}

    def role_for(sid: str, row: Mapping[str, object]) -> str | None:
        catalog_row = catalog.get(sid)
        source = catalog_row if isinstance(catalog_row, dict) else row
        value = source.get("SquadType", source.get("squad_type", source.get("role")))
        if value in {"Main", "striker"}:
            return "striker"
        if value in {"Support", "special"}:
            return "special"
        return None

    students = {
        sid: Student(
            sid=sid,
            name=str(row.get("jp") or "").strip(),
            name_en=str(row.get("en") or "").strip(),
            dev_name=str(row.get("dev") or "").strip(),
            path_name=str(row.get("path") or "").strip(),
            role=role_for(str(sid), row),
        )
        for sid, row in payload["students"].items()
    }

    # Index every student under its folded JP name. Where several share one,
    # all of them are kept: the collision is a fact about the names, not about
    # the students, and discarding the losers would make them unrecordable.
    by_fold: dict[str, list[str]] = {}
    for sid, student in students.items():
        if student.name:
            by_fold.setdefault(fold_key(student.name), []).append(sid)
    sids_by_fold = {
        fold: tuple(sorted(sids, key=int)) for fold, sids in by_fold.items()
    }
    collisions = {
        fold: sids for fold, sids in sids_by_fold.items() if len(sids) > 1
    }

    portraits = {
        portrait: PortraitResolution(str(row["sid"]), str(row["source"]))
        for portrait, row in portrait_payload.items()
    }
    return StudentJoin(
        students=students,
        portraits=portraits,
        _portraits_folded={k.casefold(): v for k, v in portraits.items()},
        _sids_by_fold=sids_by_fold,
        name_collisions=collisions,
    )


__all__ = [
    "NameResolution",
    "PORTRAIT_PREFIX",
    "PortraitResolution",
    "Student",
    "StudentJoin",
    "load_join",
]
