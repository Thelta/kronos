from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class SyntheticClassificationRow:
    image_path: str
    subset: str
    mode: str
    character_id: str
    portrait_path: str | None
    attack_type: str | None
    role: str | None
    level: int | None
    star_value: int | None
    star_color: str | None
    assist: bool
    seed: int
    background_kind: str
    card_box: list[int]
    portrait_box: list[int]
    scale_jitter: float = 1.0
    star_box: list[int] | None = None
    source_split: str | None = None
    obstructions: list[dict[str, Any]] = field(default_factory=list)
    quality_policy: dict[str, Any] = field(default_factory=dict)
    global_effects: list[str] = field(default_factory=list)
    starter: bool = False
    leader: bool = False
    empty: bool = False
    identity_only: bool = False
    stars_only: bool = False
    # Rendered inside the yellow/blue star-switch crossfade: no single star
    # state is readable, so star_value/star_color are null.
    star_unknown: bool = False
    # Star-switch frames record both grades and their opacities, so training can
    # derive how readable the dominant star is instead of trusting one cut-off.
    star_yellow_value: int | None = None
    star_blue_value: int | None = None
    star_yellow_alpha: float | None = None
    star_blue_alpha: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class SkillClassificationRow:
    image_path: str
    subset: str
    mode: str
    character_id: str | None
    assist: bool
    seed: int
    background_kind: str
    card_box: list[int]
    portrait_box: list[int]
    skill_card_id: str | None = None
    portrait_path: str | None = None
    attack_type: str | None = None
    canonical_attack_type: str | None = None
    render_attack_type: str | None = None
    role: str | None = None
    level: int | None = None
    star_value: int | None = None
    star_color: str | None = None
    star_box: list[int] | None = None
    source_split: str | None = None
    obstructions: list[dict[str, Any]] = field(default_factory=list)
    quality_policy: dict[str, Any] = field(default_factory=dict)
    global_effects: list[str] = field(default_factory=list)
    starter: bool = False
    leader: bool = False
    empty: bool = False
    render_mode: str | None = None
    card_source: str | None = None
    costume_group_id: int | None = None

    native_state: str | None = None
    native_copy_state: bool | None = None

    def __post_init__(self) -> None:
        from .skill_state import NATIVE_SKILL_STATES
        if self.native_state is not None and self.native_state not in NATIVE_SKILL_STATES:
            raise ValueError(f"Unknown native_state {self.native_state!r}; expected {NATIVE_SKILL_STATES}")
        if self.native_copy_state is not None and type(self.native_copy_state) is not bool:
            raise ValueError("native_copy_state must be a boolean or null")
        if type(self.empty) is not bool:
            raise ValueError("empty must be a boolean")
        ids = [value.strip().lower() for value in (self.skill_card_id, self.character_id) if value]
        if (self.empty or "empty" in ids) and any(value != "empty" for value in ids):
            raise ValueError("empty skill row cannot carry a nonempty identity")
        identity_empty = self.identity_key.strip().lower() == "empty"
        if self.empty and not identity_empty:
            raise ValueError("empty skill row cannot carry a nonempty identity")
        is_empty = self.empty or identity_empty
        if self.native_state is not None and (self.native_state == "empty") != is_empty:
            raise ValueError("native_state contradicts empty/identity labels")
        if is_empty:
            if self.native_copy_state is True:
                raise ValueError("empty skill row cannot have native_copy_state=true")
            # Emptiness fully determines the native state, so empty rows always
            # supervise the state head (it is the runtime's only empty signal).
            self.native_state = "empty"
            self.native_copy_state = False

    @property
    def identity_key(self) -> str:
        return self.skill_card_id or self.character_id or "empty"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _normalize_payload(payload: dict[str, Any]) -> dict[str, Any]:
    normalized = dict(payload)
    if "subset" not in normalized:
        normalized["subset"] = str(normalized.get("split", ""))
    if "source_split" not in normalized and "split" in normalized:
        normalized["source_split"] = str(normalized["split"])
    normalized.setdefault("leader", False)
    normalized.setdefault("starter", False)
    normalized.setdefault("assist", False)
    normalized.setdefault("empty", False)
    normalized.pop("split", None)
    return normalized


def _filter_payload(cls: type[Any], payload: dict[str, Any]) -> dict[str, Any]:
    allowed = {item.name for item in fields(cls)}
    return {key: value for key, value in payload.items() if key in allowed}


def synthetic_row_from_dict(payload: dict[str, Any]) -> SyntheticClassificationRow:
    normalized = _filter_payload(SyntheticClassificationRow, _normalize_payload(payload))
    return SyntheticClassificationRow(**normalized)


def skill_row_from_dict(payload: dict[str, Any]) -> SkillClassificationRow:
    normalized = _filter_payload(SkillClassificationRow, _normalize_payload(payload))
    return SkillClassificationRow(**normalized)


def load_synthetic_rows(path: Path) -> list[SyntheticClassificationRow]:
    rows: list[SyntheticClassificationRow] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(synthetic_row_from_dict(json.loads(line)))
    return rows


def load_skill_rows(path: Path) -> list[SkillClassificationRow]:
    rows: list[SkillClassificationRow] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(skill_row_from_dict(json.loads(line)))
    return rows


def save_synthetic_rows(path: Path, rows: list[SyntheticClassificationRow]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row.to_dict(), ensure_ascii=False) + "\n")


def save_skill_rows(path: Path, rows: list[SkillClassificationRow]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row.to_dict(), ensure_ascii=False) + "\n")
