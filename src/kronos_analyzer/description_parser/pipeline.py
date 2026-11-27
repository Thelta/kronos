from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from difflib import SequenceMatcher
import json
import re
import unicodedata
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from . import extract
from .config import ParserConfig
from .errors import ExtractionError
from .inference import generate_json as _generate_json
from .resolver import resolve_student_span


LineLabel = Literal["team_begin", "member_start", "member_continuation", "irrelevant"]
PresenceStatus = Literal["present", "uncertain", "not_present"]
FieldClass = Literal[
    "student_name",
    "level",
    "star",
    "exclusive_weapon_level",
    "equipment_levels",
    "skill_levels",
    "affection",
    "bonus_stats",
    "assist",
    "note",
]
ValueSource = Literal["exact", "interpreted"]
REPAIR_THINKING_MIN_MAX_TOKENS = 32768

PARSER_VERSION = "line_hybrid_v5"
LINE_CLASSIFIER_PROMPT_VERSION = "line-labeler-v5"
MEMBER_REPAIR_PROMPT_VERSION = "member-repair-v3"
LINE_CLASSIFIER_SHAPE_RULES = """
JSON shape rules:
- Top-level keys must be exactly: status, lines, warnings.
- status must be exactly one of: present, uncertain, not_present.
- Each lines item must have exactly these keys: line_id, label, team_hint.
- label must be exactly one of: team_begin, member_start, member_continuation.
- List only lines with one of those labels. Every unlisted line is irrelevant.
- Do not emit extra keys such as reason, confidence, explanation, notes, comment, or metadata.
""".strip()
FIELD_DRAFT_SHAPE_RULES = """
JSON shape rules:
- Do not write null values in fields. Omit missing fields entirely.
- Field keys must be exactly: field_class, raw_text, value, value_source, note.
- field_class must be exactly one of: student_name, level, star, exclusive_weapon_level, equipment_levels, skill_levels, affection, bonus_stats, assist, note.
- value_source must be exactly one of: exact, interpreted.
- Do not emit extra field keys such as student, name, raw, confidence, issues, or status.
""".strip()


@dataclass(frozen=True, slots=True)
class SourceLine:
    line_id: str
    text: str
    raw: str
    line_number: int


@dataclass(frozen=True, slots=True)
class MemberGroup:
    line_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class TeamDraft:
    team_index: int
    header: str
    header_line_id: str | None
    member_groups: tuple[MemberGroup, ...]
    line_ids: tuple[str, ...]


class LineClassification(BaseModel):
    model_config = ConfigDict(extra="forbid")

    line_id: str
    label: LineLabel
    team_hint: int | None = Field(default=None, ge=1)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    reason: str = ""


class LineClassificationResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: PresenceStatus
    lines: list[LineClassification]
    warnings: list[str] = Field(default_factory=list)


class ParsedMemberDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")

    slot_index: int | None = Field(default=None, ge=1, le=99)
    source_line_ids: list[str]
    source_text: str
    fields: list["ParsedFieldDraft"]
    notes: list[str] = Field(default_factory=list)


class ParsedFieldDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")

    field_class: FieldClass
    raw_text: str
    value: str
    value_source: ValueSource = "exact"
    note: str = ""


class ModelSchemaValidationError(ExtractionError):
    def __init__(
        self,
        *,
        stage: str,
        call_name: str,
        raw_response: dict[str, Any],
        normalized_response_text: str,
        validation_errors: list[dict[str, Any]],
    ) -> None:
        super().__init__(f"{stage} response validation failed")
        self.stage = stage
        self.call_name = call_name
        self.raw_response = raw_response
        self.normalized_response_text = normalized_response_text
        self.validation_errors = validation_errors


def parse_team_compositions(
    text: str,
    config: ParserConfig,
    *,
    student_alias_index: dict[str, str] | None = None,
    student_roles_by_name: dict[str, str] | None = None,
    student_ids_by_name: dict[str, str] | None = None,
) -> tuple[extract.TeamCompositionParseResult, dict[str, Any]]:
    lines = _source_lines(text)
    trace: dict[str, Any] = {
        "parser": PARSER_VERSION,
        "model": config.model_alias,
        "line_count": len(lines),
        "request_count": 0,
        "line_classification": None,
        "grouped_teams": [],
        "team_parse_calls": [],
        "warnings": [],
    }
    if not any(line.text for line in lines):
        result = extract.TeamCompositionParseResult(status="not_present", teams=[], warnings=())
        return result, trace

    try:
        classification, raw_classification = classify_lines(lines, config)
    except ModelSchemaValidationError as exc:
        trace["request_count"] = trace["request_count"] + 1
        trace["line_classification"] = _schema_validation_trace(exc, prompt_version=LINE_CLASSIFIER_PROMPT_VERSION)
        result = extract.TeamCompositionParseResult(
            status="uncertain",
            teams=[],
            warnings=("invalid_schema:line_classification",),
        )
        trace["warnings"] = list(result.warnings)
        return result, trace
    else:
        trace["request_count"] = trace["request_count"] + 1
        trace["line_classification"] = {
            "prompt_version": LINE_CLASSIFIER_PROMPT_VERSION,
            "raw_response": raw_classification,
            "parsed": classification.model_dump(),
        }

    teams = group_classified_lines(lines, classification)
    trace["grouped_teams"] = [asdict(team) for team in teams]
    line_by_id = {line.line_id: line for line in lines}

    parsed_teams: list[extract.TeamComposition] = []
    warnings: list[str] = [*classification.warnings]
    for team in teams:
        team_trace = {
            "team_index": team.team_index,
            "prompt_version": "legacy-team-parser-1",
            "input": _team_source_payload(team, line_by_id),
            "raw_response": {},
            "parsed": {"team_index": team.team_index, "header": team.header, "members": [], "warnings": []},
            "validation": [],
            "repairs": [],
        }
        members: list[extract.TeamMember] = []
        used_slots: set[int] = set()
        for index, group in enumerate(team.member_groups, start=1):
            member, validation, draft_member, repair_trace = parse_member_group_hybrid(
                group,
                team=team,
                fallback_slot=index,
                line_by_id=line_by_id,
                config=config,
                student_alias_index=student_alias_index,
                student_roles_by_name=student_roles_by_name,
                student_ids_by_name=student_ids_by_name,
            )
            if repair_trace is not None:
                trace["request_count"] = trace["request_count"] + 1
                team_trace["repairs"].append(repair_trace)
                if repair_trace.get("invalid_schema"):
                    warnings.append(str(repair_trace["warning"]))
            team_trace["validation"].append(validation)
            team_trace["parsed"]["members"].append(draft_member.model_dump())
            if member is None:
                continue
            extract.normalize_member_slot(member, members, used_slots)
            members.append(member)
            for issue in member.issues:
                if issue.startswith("validation_") or issue in {
                    "unknown_student",
                    "ambiguous_student",
                    "special_in_striker_slot",
                    "striker_in_special_slot",
                }:
                    warnings.append(f"team_{team.team_index}:{issue}:{member.student}:{member.slot_index}")

        if members:
            penalties = extract.team_penalties(team.header, members)
            parsed_teams.append(
                extract.TeamComposition(
                    team_index=team.team_index,
                    header=team.header,
                    members=members,
                    penalties=tuple(penalties),
                )
            )
            warnings.extend(f"team_{team.team_index}:{penalty}" for penalty in penalties)
        else:
            warnings.append(f"team_{team.team_index}:no_members")
        trace["team_parse_calls"].append(team_trace)

    if not parsed_teams:
        status: PresenceStatus = "uncertain" if classification.status != "not_present" else "not_present"
        result = extract.TeamCompositionParseResult(
            status=status,
            teams=[],
            warnings=tuple(dict.fromkeys(warnings)),
        )
        trace["warnings"] = list(result.warnings)
        return result, trace

    warnings.extend(extract.global_structure_warnings(parsed_teams))
    status = _final_status(classification.status, parsed_teams)
    result = extract.TeamCompositionParseResult(
        status=status,
        teams=parsed_teams,
        warnings=tuple(dict.fromkeys(warnings)),
    )
    trace["warnings"] = list(result.warnings)
    return result, trace


def classify_lines(
    lines: list[SourceLine],
    config: ParserConfig,
) -> tuple[LineClassificationResponse, dict[str, Any]]:
    call_name = "line_classification"
    prompt = _build_line_classifier_prompt(lines)
    response_text, raw = _generate_json(
        call_name,
        prompt,
        LineClassificationResponse.model_json_schema(),
        _classification_config(config),
    )
    response_text = _coerce_json_text(response_text)
    try:
        response_text = _normalize_line_classification_json(response_text)
        parsed = LineClassificationResponse.model_validate_json(response_text)
    except ValidationError as exc:
        raise ModelSchemaValidationError(
            stage="line_classification",
            call_name=call_name,
            raw_response=raw,
            normalized_response_text=response_text,
            validation_errors=exc.errors(include_url=False),
        ) from exc
    return _complete_classifications(parsed, lines), raw


def parse_member_group_hybrid(
    group: MemberGroup,
    *,
    team: TeamDraft,
    fallback_slot: int,
    line_by_id: dict[str, SourceLine],
    config: ParserConfig,
    student_alias_index: dict[str, str] | None,
    student_roles_by_name: dict[str, str] | None,
    student_ids_by_name: dict[str, str] | None,
) -> tuple[extract.TeamMember | None, dict[str, Any], ParsedMemberDraft, dict[str, Any] | None]:
    legacy_member, legacy_validation, legacy_draft = parse_member_group_legacy(
        group,
        team=team,
        fallback_slot=fallback_slot,
        line_by_id=line_by_id,
        student_alias_index=student_alias_index,
        student_roles_by_name=student_roles_by_name,
        student_ids_by_name=student_ids_by_name,
    )
    if legacy_member is not None and not _member_needs_model_repair(legacy_member):
        return legacy_member, legacy_validation, legacy_draft, None

    try:
        repaired_draft, raw_response = repair_member_group_with_model(
            group,
            team=team,
            fallback_slot=fallback_slot,
            line_by_id=line_by_id,
            legacy_member=legacy_member,
            legacy_validation=legacy_validation,
            config=config,
            student_alias_index=student_alias_index,
        )
    except ModelSchemaValidationError as exc:
        warning = f"invalid_schema:{exc.call_name}"
        validation = _validation_with_issue(legacy_validation, warning)
        repair_trace = {
            "member_group": asdict(group),
            "prompt_version": MEMBER_REPAIR_PROMPT_VERSION,
            "reason": "legacy_no_parse" if legacy_member is None else "legacy_issues",
            "legacy": {
                "member": _member_trace_payload(legacy_member),
                "validation": legacy_validation,
                "draft": legacy_draft.model_dump(),
            },
            **_schema_validation_trace(exc, prompt_version=MEMBER_REPAIR_PROMPT_VERSION),
            "parsed": None,
            "validation": validation,
            "accepted": False,
            "warning": warning,
        }
        if legacy_member is not None:
            legacy_member.issues = tuple(dict.fromkeys((*legacy_member.issues, warning)))
            return legacy_member, validation, legacy_draft, repair_trace
        return None, validation, legacy_draft, repair_trace
    repaired_member, repaired_validation = _draft_member_to_member(
        repaired_draft,
        team=team,
        fallback_slot=fallback_slot,
        line_by_id=line_by_id,
        student_alias_index=student_alias_index,
        student_roles_by_name=student_roles_by_name,
        student_ids_by_name=student_ids_by_name,
    )
    repair_trace = {
        "member_group": asdict(group),
        "prompt_version": MEMBER_REPAIR_PROMPT_VERSION,
        "reason": "legacy_no_parse" if legacy_member is None else "legacy_issues",
        "legacy": {
            "member": _member_trace_payload(legacy_member),
            "validation": legacy_validation,
            "draft": legacy_draft.model_dump(),
        },
        "raw_response": raw_response,
        "parsed": repaired_draft.model_dump(),
        "validation": repaired_validation,
        "accepted": True,
    }
    return repaired_member, repaired_validation, repaired_draft, repair_trace


def _member_needs_model_repair(member: extract.TeamMember) -> bool:
    # "unresolved_student" means no student catalog was supplied; there is
    # nothing for the model to resolve against, so it must not trigger repair.
    ignored_issues = {
        "special_in_striker_slot",
        "striker_in_special_slot",
        "slot_reassigned",
        "unresolved_student",
    }
    return any(issue not in ignored_issues for issue in member.issues)


def parse_member_group_legacy(
    group: MemberGroup,
    *,
    team: TeamDraft,
    fallback_slot: int,
    line_by_id: dict[str, SourceLine],
    student_alias_index: dict[str, str] | None,
    student_roles_by_name: dict[str, str] | None,
    student_ids_by_name: dict[str, str] | None,
) -> tuple[extract.TeamMember | None, dict[str, Any], ParsedMemberDraft]:
    source_text = _member_group_source_text(group, line_by_id)
    parse_line = _member_group_parse_line(group, line_by_id)
    member = extract.parse_member_line(
        # Fullwidth build tokens (★４, ＭＭＭＭ, Ｔ１０) only match the token
        # regexes after NFKC; name resolution already normalizes on its own.
        unicodedata.normalize("NFKC", parse_line),
        fallback_slot,
        student_alias_index=student_alias_index,
        use_style_aliases=True,
    )
    if member is None:
        draft = _legacy_draft_from_source(group, fallback_slot=fallback_slot, line_by_id=line_by_id)
        return None, _legacy_validation(group, draft, None, ["legacy_no_parse"]), draft

    member.raw_line = source_text
    sid = student_ids_by_name.get(member.student) if student_ids_by_name else None
    member.sid = sid
    issues = list(member.issues)
    role_issue = _slot_role_issue(member.slot_index, member.student, student_roles_by_name)
    if role_issue is not None:
        issues.append(role_issue)
    if any(str(value).startswith("愛用品") for value in member.bonus_stats or ()):
        issues.append("legacy_unique_item_needs_model_repair")
    member.issues = tuple(dict.fromkeys(issues))

    draft = _legacy_draft_from_member(group, member, fallback_slot=fallback_slot, line_by_id=line_by_id)
    validation = _legacy_validation(group, draft, member, list(member.issues))
    return member, validation, draft


def repair_member_group_with_model(
    group: MemberGroup,
    *,
    team: TeamDraft,
    fallback_slot: int,
    line_by_id: dict[str, SourceLine],
    legacy_member: extract.TeamMember | None,
    legacy_validation: dict[str, Any],
    config: ParserConfig,
    student_alias_index: dict[str, str] | None,
) -> tuple[ParsedMemberDraft, dict[str, Any]]:
    call_name = f"member_repair_t{team.team_index}_s{fallback_slot}"
    prompt = _build_member_repair_prompt(
        group,
        team=team,
        fallback_slot=fallback_slot,
        line_by_id=line_by_id,
        legacy_member=legacy_member,
        legacy_validation=legacy_validation,
        student_alias_index=student_alias_index,
    )
    response_text, raw = _generate_json(
        call_name,
        prompt,
        ParsedMemberDraft.model_json_schema(),
        _member_repair_config(config),
    )
    response_text = _coerce_json_text(response_text)
    try:
        response_text = _normalize_member_repair_json(response_text, group, line_by_id, fallback_slot)
        parsed = ParsedMemberDraft.model_validate_json(response_text)
    except ValidationError as exc:
        raise ModelSchemaValidationError(
            stage="member_repair",
            call_name=call_name,
            raw_response=raw,
            normalized_response_text=response_text,
            validation_errors=exc.errors(include_url=False),
        ) from exc
    return parsed, raw


def _schema_validation_trace(exc: ModelSchemaValidationError, *, prompt_version: str) -> dict[str, Any]:
    return {
        "prompt_version": prompt_version,
        "invalid_schema": True,
        "stage": exc.stage,
        "call_name": exc.call_name,
        "raw_response": exc.raw_response,
        "normalized_response_text": exc.normalized_response_text,
        "validation_errors": exc.validation_errors,
    }


def _validation_with_issue(validation: dict[str, Any], issue: str) -> dict[str, Any]:
    result = dict(validation)
    issues = [str(item) for item in result.get("issues") or []]
    issues.append(issue)
    result["issues"] = list(dict.fromkeys(issues))
    return result


def group_classified_lines(lines: list[SourceLine], classification: LineClassificationResponse) -> list[TeamDraft]:
    class_by_id = {item.line_id: item for item in classification.lines}
    teams: list[TeamDraft] = []
    current_index = 1
    current_header = ""
    current_header_id: str | None = None
    current_members: list[MemberGroup] = []
    current_line_ids: list[str] = []
    next_implicit_index = 1
    # Line number of the open header or of the last member line; a jump means
    # blank or non-roster lines sit in between (empty lines are not SourceLines).
    anchor_line_number: int | None = None

    def flush() -> None:
        nonlocal current_index, current_header, current_header_id, current_members, current_line_ids, next_implicit_index
        if current_members:
            header = current_header or f"{current_index}凸目"
            teams.append(
                TeamDraft(
                    team_index=current_index,
                    header=header,
                    header_line_id=current_header_id,
                    member_groups=tuple(current_members),
                    line_ids=tuple(current_line_ids),
                )
            )
            next_implicit_index = max(next_implicit_index, current_index + 1)
        current_index = next_implicit_index
        current_header = ""
        current_header_id = None
        current_members = []
        current_line_ids = []

    for line in lines:
        item = class_by_id.get(line.line_id)
        label: LineLabel = item.label if item is not None else "irrelevant"
        if label == "team_begin":
            flush()
            current_index = item.team_hint if item is not None and item.team_hint is not None else next_implicit_index
            current_header = line.text
            current_header_id = line.line_id
            current_line_ids = [line.line_id]
            anchor_line_number = line.line_number
            continue
        if label == "member_start":
            hint = item.team_hint if item is not None else None
            detached = anchor_line_number is not None and line.line_number - anchor_line_number > 1
            if hint is not None and hint != current_index and detached and (current_header or current_members):
                # A separated member row whose team hint disagrees with the open
                # team starts a new team. This covers chapter lists such as
                # "0:00 1凸目 / 2:24 2凸目" labeled team_begin: the last chapter
                # entry would otherwise swallow every roster below it.
                if current_members:
                    flush()
                current_header = ""
                current_header_id = None
                current_line_ids = []
            if not current_header and not current_members:
                current_index = hint if hint is not None else next_implicit_index
                current_header = f"{current_index}凸目"
            current_members.append(MemberGroup(line_ids=(line.line_id,)))
            current_line_ids.append(line.line_id)
            anchor_line_number = line.line_number
            continue
        if label == "member_continuation":
            if current_members:
                previous = current_members[-1]
                current_members[-1] = MemberGroup(line_ids=(*previous.line_ids, line.line_id))
                current_line_ids.append(line.line_id)
                anchor_line_number = line.line_number
            continue
        if label == "irrelevant" and current_members and _is_hard_gap(line.text):
            flush()
    flush()
    return teams


def _source_lines(text: str) -> list[SourceLine]:
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    normalized = normalized.replace("\u200b", "").replace("\ufeff", "")
    return [
        SourceLine(
            line_id=f"L{line_number:04d}",
            text=line.strip(),
            raw=raw_line,
            line_number=line_number,
        )
        for line_number, raw_line in enumerate(normalized.splitlines(), start=1)
        if (line := raw_line.strip()) or raw_line
    ]


def _build_line_classifier_prompt(lines: list[SourceLine]) -> str:
    source = "\n".join(_classifier_prompt_lines(lines))
    return f"""
Label the team-roster lines of a Blue Archive raid video description.

{LINE_CLASSIFIER_SHAPE_RULES}

Labels:
- team_begin: a header that introduces member rows, such as 1凸目, 2部隊目, TEAM 3, 編成1.
- member_start: a line that starts one team member row.
- member_continuation: a line that adds build fields to the immediately previous member row.
- Everything else is irrelevant and is not listed: commentary, URLs, tags, credits, score notes, chapter lists, rotations.

Rules:
- Descriptions may be Japanese, Chinese, Korean, or English; apply the same rules.
- Lines with only a line_id are blank lines. Blank lines separate blocks.
- team_begin requires member rows after it: the next non-blank lines (a score/damage line in between is fine) must include member_start rows before any other header-like line.
- Header-like lines ("1凸目", "TEAM 2", "2部隊目 3:47", "0:00 1凸目") followed by another header-like line, a URL, commentary, or rotation lines are chapter/section references: irrelevant.
- Timestamps (3:45) and score ranges (1.1億～1.2億, 5000万) on a header line are neutral; they neither make nor break team_begin.
- team_hint is the 1-based team index when known, otherwise null. Do not use 0. Member rows take the team_hint of their roster block.
- A run of more than 6 member rows split by blank lines is several teams: give each block its own team_hint.
- A member row starts with a student name and has build tokens: Lv, 星/★/☆, 固有, UE, a four-character skill string (MMMM, 5MMM, M777, 4714), equipment (T10/10/10), WB, 絆, HP, 攻撃, 治癒. A name plus any one build token is member_start.
- Assist/borrowed students (助っ人, フレ, assist) may be member rows with few or no build tokens.
- Owned-student lists (育成状況, 所持, 編成候補) are not teams: irrelevant.
- Before the first team_begin, require stronger evidence for member_start: several build tokens, or several adjacent member-like rows.
- Student names in commentary are irrelevant.
- Rotation/timeline lines are irrelevant unless they carry build tokens: cost/time + student ("9.9 ネル", "6 コタマ"), arrows ("キサキ→コタマ→リオ"), timing notes ("ネル(ns後)", "3:00までに"), 〆.
- member_continuation adds build fields to the immediately previous member row; it never contains a new student name and is never rotation or commentary.
- Do not parse fields here. Only assign line labels.

Lines:
{source}

Return JSON in exactly this shape (status is not_present when no lines are listed):
{{
  "status": "present",
  "lines": [
    {{"line_id": "L0004", "label": "team_begin", "team_hint": 1}},
    {{"line_id": "L0005", "label": "member_start", "team_hint": 1}},
    {{"line_id": "L0006", "label": "member_continuation", "team_hint": 1}}
  ],
  "warnings": []
}}
""".strip()


def _classifier_prompt_lines(lines: list[SourceLine]) -> list[str]:
    # Empty lines are not SourceLines, but the classifier needs them to see
    # block boundaries, so render line-number gaps as bare line ids.
    rendered: list[str] = []
    previous_number: int | None = None
    for line in lines:
        if previous_number is not None:
            rendered.extend(f"L{number:04d}:" for number in range(previous_number + 1, line.line_number))
        rendered.append(f"{line.line_id}: {line.text}" if line.text else f"{line.line_id}:")
        previous_number = line.line_number
    return rendered


def _build_member_repair_prompt(
    group: MemberGroup,
    *,
    team: TeamDraft,
    fallback_slot: int,
    line_by_id: dict[str, SourceLine],
    legacy_member: extract.TeamMember | None,
    legacy_validation: dict[str, Any],
    student_alias_index: dict[str, str] | None,
) -> str:
    source_text = _member_group_source_text(group, line_by_id)
    name_candidates = _repair_name_candidates(group, line_by_id, legacy_member, legacy_validation, student_alias_index)
    legacy_issues = [str(issue) for issue in legacy_validation.get("issues") or []]
    return f"""
Parse one Blue Archive team member.

{FIELD_DRAFT_SHAPE_RULES}

Rules:
- Return exactly one member object, not a team.
- slot_index should be {fallback_slot} unless the source has an explicit slot marker such as 1番, ①, or slot 1.
- raw_text must be copied exactly from the source text. Never translate it.
- value_source="exact" means value is raw_text or a pure format normalization of it (as described below); otherwise "interpreted".
- Missing values are omitted, never invented.
- student_name is only the name span; it never includes Lv, 固有, UE, skills, equipment, 絆, HP, 攻撃, 治癒, or WB.
- student_name: if value equals raw_text, value_source="exact". If value is a canonical name from the candidate list, value_source="interpreted" and note explains the mapping. Never use a name that is neither in the source nor in the candidate list.
- star is only explicit 星/★/☆; do not infer it from 固有/UE (except 完凸, below).
- exclusive_weapon_level value is the weapon star 1-5: "固有2" → "2". UE levels map UE30→"1", UE40→"2", UE50→"3", UE60→"4". Never output 30/40/50/60.
- 完凸 means the student is fully upgraded: emit star "5" and exclusive_weapon_level "4" with value_source="interpreted" and note "完凸". Do not infer skill_levels or equipment_levels from 完凸 unless the source spells them out.
- skill_levels value is exactly four characters from 1-9 and M: "MMMM", "5MM7"; "スキルMAX"/"MAX" → "MMMM"; "M/M/7/M" → "MM7M". It is not equipment.
- equipment_levels value is 3 or 4 numbers joined by "/" (the 4th is 愛用品/unique item): "T8T10T8" → "8/10/8"; "装備MAX" → "10/10/10".
- An unlabeled triple of 0/25 values after the equipment ("T10/T10/T10 0/25/0") is WB → bonus_stats, not equipment.
- affection value is the bond levels joined by "/": "絆36-35" → "36/35"; "絆全50"/"ALL50" → "50/50/50".
- bonus_stats is WB/HP/攻撃/治癒 bonus levels only ("WB25-0-25", "攻撃25"). Raw stat totals ("攻撃力10154") and commentary go to note.
- assist marks a borrowed student (助っ人, フレ, レンタル, assist); value is the marker text.

Team context: team_index={team.team_index}, header={team.header}

Closest student-name candidates for naming repair:
{json.dumps(name_candidates, ensure_ascii=False, indent=2)}

Legacy parser issues: {json.dumps(legacy_issues, ensure_ascii=False)}

Source text:
{source_text}

Return JSON in exactly this shape (example for source "ハレキャン△/☆5固有2/lv90/5MM7/T8T10T8"):
{{
  "slot_index": {fallback_slot},
  "fields": [
    {{"field_class": "student_name", "raw_text": "ハレキャン△", "value": "Hare (Camp)", "value_source": "interpreted", "note": "raw_text is a nickname/abbreviation for Hare (Camp)"}},
    {{"field_class": "star", "raw_text": "☆5", "value": "5", "value_source": "exact", "note": ""}},
    {{"field_class": "exclusive_weapon_level", "raw_text": "固有2", "value": "2", "value_source": "exact", "note": ""}},
    {{"field_class": "level", "raw_text": "lv90", "value": "90", "value_source": "exact", "note": ""}},
    {{"field_class": "skill_levels", "raw_text": "5MM7", "value": "5MM7", "value_source": "exact", "note": ""}},
    {{"field_class": "equipment_levels", "raw_text": "T8T10T8", "value": "8/10/8", "value_source": "exact", "note": ""}}
  ],
  "notes": []
}}
""".strip()


def _repair_name_candidates(
    group: MemberGroup,
    line_by_id: dict[str, SourceLine],
    legacy_member: extract.TeamMember | None,
    legacy_validation: dict[str, Any],
    student_alias_index: dict[str, str] | None,
) -> list[dict[str, object]]:
    if not _is_name_related_repair(legacy_member, legacy_validation):
        return []
    query = ""
    if legacy_member is not None:
        query = legacy_member.student
    if not query:
        query = extract.extract_student_name(_member_group_parse_line(group, line_by_id))
    return _closest_student_name_candidates(query, student_alias_index)


def _is_name_related_repair(
    legacy_member: extract.TeamMember | None,
    legacy_validation: dict[str, Any],
) -> bool:
    issues = set(legacy_member.issues if legacy_member is not None else ())
    issues.update(str(issue) for issue in legacy_validation.get("issues") or [])
    return bool(
        legacy_member is None
        or "unknown_student" in issues
        or "ambiguous_student" in issues
        or "legacy_no_parse" in issues
        or any(str(issue).startswith("validation_student_name") for issue in issues)
    )


def _closest_student_name_candidates(
    query: str,
    student_alias_index: dict[str, str] | None,
    *,
    limit: int = 5,
) -> list[dict[str, object]]:
    if not query.strip() or not student_alias_index:
        return []
    normalized_query = extract.normalize_student_key(query)
    grouped: dict[str, dict[str, object]] = {}
    for alias_key, canonical in student_alias_index.items():
        canonical_key = extract.normalize_student_key(canonical)
        score = max(
            SequenceMatcher(None, normalized_query, alias_key).ratio(),
            SequenceMatcher(None, normalized_query, canonical_key).ratio(),
        )
        entry = grouped.setdefault(
            canonical,
            {"student_name": canonical, "score": 0.0, "nicknames": []},
        )
        if score > float(entry["score"]):
            entry["score"] = score
        nicknames = entry["nicknames"]
        if isinstance(nicknames, list):
            nicknames.append({"text": alias_key, "score": score})

    ranked_all = sorted(grouped.values(), key=lambda item: float(item["score"]), reverse=True)
    ranked = [item for item in ranked_all if float(item["score"]) >= 0.7][:3]
    if not ranked:
        ranked = ranked_all[: min(limit, 2)]
    else:
        ranked = ranked[: min(limit, 3)]
    prompt_candidates: list[dict[str, object]] = []
    for index, item in enumerate(ranked):
        nicknames = item.get("nicknames")
        best_nicknames: list[object] = []
        if isinstance(nicknames, list):
            best = sorted(nicknames, key=lambda nick: float(nick["score"]), reverse=True)[:3]
            best_nicknames = [nick["text"] for nick in best]
        candidate = {
            "student_name": item["student_name"],
            "nicknames": best_nicknames,
        }
        if index == 0:
            candidate["best_match"] = True
        prompt_candidates.append(candidate)
    return prompt_candidates


def _member_group_source_text(group: MemberGroup, line_by_id: dict[str, SourceLine]) -> str:
    return "\n".join(line_by_id[line_id].text for line_id in group.line_ids if line_id in line_by_id)


def _member_group_parse_line(group: MemberGroup, line_by_id: dict[str, SourceLine]) -> str:
    return " ".join(line_by_id[line_id].text for line_id in group.line_ids if line_id in line_by_id)


def _legacy_draft_from_source(
    group: MemberGroup,
    *,
    fallback_slot: int,
    line_by_id: dict[str, SourceLine],
) -> ParsedMemberDraft:
    source_text = _member_group_source_text(group, line_by_id)
    student_raw = extract.extract_student_name(_member_group_parse_line(group, line_by_id))
    fields = []
    if student_raw:
        fields.append(
            ParsedFieldDraft(
                field_class="student_name",
                raw_text=student_raw,
                value=student_raw,
                value_source="exact",
            )
        )
    return ParsedMemberDraft(
        slot_index=fallback_slot,
        source_line_ids=list(group.line_ids),
        source_text=source_text,
        fields=fields,
        notes=["legacy_no_parse"],
    )


def _legacy_draft_from_member(
    group: MemberGroup,
    member: extract.TeamMember,
    *,
    fallback_slot: int,
    line_by_id: dict[str, SourceLine],
) -> ParsedMemberDraft:
    source_text = _member_group_source_text(group, line_by_id)
    parse_line = _member_group_parse_line(group, line_by_id)
    fields: list[ParsedFieldDraft] = []
    student_raw = extract.extract_student_name(parse_line) or member.student
    fields.append(
        ParsedFieldDraft(
            field_class="student_name",
            raw_text=student_raw,
            value=student_raw,
            value_source="exact" if student_raw in source_text else "interpreted",
            note="" if student_raw in source_text else "legacy resolved name",
        )
    )
    level_raw = _first_match_text(extract.LEVEL_RE, parse_line)
    if member.level is not None and level_raw:
        fields.append(ParsedFieldDraft(field_class="level", raw_text=level_raw, value=str(member.level)))
    star_raw = _first_match_text(extract.STAR_RE, parse_line)
    if member.star is not None and star_raw:
        fields.append(ParsedFieldDraft(field_class="star", raw_text=star_raw, value=str(member.star)))
    weapon_raw = _first_match_text(extract.WEAPON_STAR_RE, parse_line)
    if member.weapon_star is not None and weapon_raw:
        fields.append(ParsedFieldDraft(field_class="exclusive_weapon_level", raw_text=weapon_raw, value=str(member.weapon_star)))
    skill_raw = member.skill_levels if member.skill_levels and member.skill_levels in parse_line else ""
    if member.skill_levels is not None:
        fields.append(
            ParsedFieldDraft(
                field_class="skill_levels",
                raw_text=skill_raw or member.skill_levels,
                value=member.skill_levels,
                value_source="exact",
            )
        )
    equipment_raw = _first_match_text(extract.EQUIPMENT_RE, parse_line)
    if member.equipment_levels is not None:
        fields.append(
            ParsedFieldDraft(
                field_class="equipment_levels",
                raw_text=equipment_raw or "/".join(_format_optional_ints(member.equipment_levels)),
                value="/".join(_format_optional_ints(member.equipment_levels)),
                value_source="exact" if equipment_raw else "interpreted",
                note="" if equipment_raw else "legacy normalized compact equipment",
            )
        )
    for value in member.affection or ():
        fields.append(ParsedFieldDraft(field_class="affection", raw_text=value, value=value))
    for value in member.bonus_stats or ():
        fields.append(ParsedFieldDraft(field_class="bonus_stats", raw_text=value, value=value))
    return ParsedMemberDraft(
        slot_index=member.slot_index or fallback_slot,
        source_line_ids=list(group.line_ids),
        source_text=source_text,
        fields=fields,
        notes=list(member.issues),
    )


def _legacy_validation(
    group: MemberGroup,
    draft: ParsedMemberDraft,
    member: extract.TeamMember | None,
    issues: list[str],
) -> dict[str, Any]:
    return {
        "source_line_ids": list(group.line_ids),
        "expected_source_text": draft.source_text,
        "model_source_text": draft.source_text,
        "derived_values": _member_trace_payload(member) if member is not None else {},
        "issues": issues,
        "parser": "legacy",
    }


def _member_trace_payload(member: extract.TeamMember | None) -> dict[str, Any] | None:
    if member is None:
        return None
    return {
        "sid": member.sid,
        "student": member.student,
        "slot_index": member.slot_index,
        "level": member.level,
        "star": member.star,
        "weapon_star": member.weapon_star,
        "equipment_levels": list(member.equipment_levels) if member.equipment_levels is not None else None,
        "skill_levels": member.skill_levels,
        "affection": list(member.affection) if member.affection is not None else None,
        "bonus_stats": list(member.bonus_stats) if member.bonus_stats is not None else None,
        "issues": list(member.issues),
        "raw_line": member.raw_line,
    }


def _first_match_text(pattern: re.Pattern[str], text: str) -> str:
    match = pattern.search(text)
    return match.group(0).strip() if match else ""


def _format_optional_ints(values: tuple[int | None, ...]) -> list[str]:
    return [str(value) if value is not None else "?" for value in values]


def _coerce_json_text(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", stripped, flags=re.IGNORECASE)
        stripped = re.sub(r"\s*```$", "", stripped)
        stripped = stripped.strip()
    if stripped.startswith("{") or stripped.startswith("["):
        end = _find_json_end(stripped)
        if end is not None:
            return stripped[:end]
    start_candidates = [pos for pos in (stripped.find("{"), stripped.find("[")) if pos >= 0]
    if not start_candidates:
        return stripped
    start = min(start_candidates)
    end = _find_json_end(stripped[start:])
    if end is None:
        return stripped
    return stripped[start : start + end]


def _normalize_line_classification_json(response_text: str) -> str:
    try:
        payload = json.loads(response_text)
    except json.JSONDecodeError:
        return response_text
    if isinstance(payload, dict) and "status" in payload and "lines" in payload:
        normalized = dict(payload)
        normalized["lines"] = [_normalize_line_classification_item(item) for item in normalized.get("lines") or []]
        return json.dumps(normalized, ensure_ascii=False)
    if isinstance(payload, dict) and payload and all(_looks_like_line_id(key) for key in payload):
        return json.dumps(
            {
                "status": "present" if any(value != "irrelevant" for value in payload.values()) else "not_present",
                "lines": [
                    {
                        "line_id": str(line_id),
                        "label": str(label),
                        "team_hint": None,
                        "confidence": 1.0,
                        "reason": "classifier_returned_line_id_mapping",
                    }
                    for line_id, label in payload.items()
                ],
                "warnings": ["classifier_returned_line_id_mapping"],
            },
            ensure_ascii=False,
        )
    if isinstance(payload, list):
        return json.dumps(
            {
                "status": "present" if payload else "not_present",
                "lines": [_normalize_line_classification_item(item) for item in payload],
                "warnings": ["classifier_returned_bare_list"],
            },
            ensure_ascii=False,
        )
    return response_text


def _normalize_line_classification_item(item: object) -> object:
    if not isinstance(item, dict):
        return item
    result = dict(item)
    if "label" not in result and "classification" in result:
        result["label"] = result.pop("classification")
    if "label" not in result and "class" in result:
        result["label"] = result.pop("class")
    if _is_empty_team_hint(result.get("team_hint")):
        result["team_hint"] = None
    return result


def _is_empty_team_hint(value: object) -> bool:
    if value is None:
        return False
    if isinstance(value, bool):
        return False
    if isinstance(value, int | float):
        return value <= 0
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return True
        try:
            return float(stripped) <= 0
        except ValueError:
            return False
    return False


def _looks_like_line_id(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch(r"L\d{4,}", value) is not None


def _normalize_member_repair_json(
    response_text: str,
    group: MemberGroup,
    line_by_id: dict[str, SourceLine],
    fallback_slot: int,
) -> str:
    try:
        payload = json.loads(response_text)
    except json.JSONDecodeError:
        return response_text
    if not isinstance(payload, dict):
        return response_text
    if "fields" in payload:
        # The prompt no longer asks the model to echo source ids/text; the
        # group is authoritative either way.
        normalized = {
            "slot_index": payload.get("slot_index") or payload.get("slot") or fallback_slot,
            "source_line_ids": list(group.line_ids),
            "source_text": _member_group_source_text(group, line_by_id),
            "fields": [_normalize_repair_field(field) for field in payload.get("fields") or []],
            "notes": _normalize_notes(payload, None),
        }
        return json.dumps(normalized, ensure_ascii=False)

    source_text = _member_group_source_text(group, line_by_id)
    fields: list[dict[str, str]] = []
    _append_repair_field(fields, "student_name", payload, "student", "raw_text")
    _append_repair_field(fields, "level", payload, "level")
    _append_repair_field(fields, "star", payload, "star")
    _append_repair_field(fields, "exclusive_weapon_level", payload, "exclusive_weapon_level")
    _append_repair_field(fields, "equipment_levels", payload, "equipment_levels", "equipment")
    _append_repair_field(fields, "skill_levels", payload, "skill_levels", "skills")
    for key in ("affection", "bond"):
        value = payload.get(key)
        if value is not None:
            fields.append(_repair_field("affection", str(value), str(value)))
            break
    for value in payload.get("bonus_stats") or []:
        fields.append(_repair_field("bonus_stats", str(value), str(value)))

    normalized = {
        "slot_index": payload.get("slot_index") or payload.get("slot") or fallback_slot,
        "source_line_ids": list(group.line_ids),
        "source_text": source_text or str(payload.get("raw_text") or ""),
        "fields": fields,
        "notes": _normalize_notes(payload, "repair_returned_flat_member_object"),
    }
    return json.dumps(normalized, ensure_ascii=False)


def _normalize_repair_field(field: object) -> object:
    if not isinstance(field, dict):
        return field
    raw_field_class = str(field.get("field_class") or "note")
    field_class = _normalize_repair_field_class(raw_field_class)
    value = field.get("value")
    raw_text = field.get("raw_text", field.get("raw", value))
    note = field.get("note", field.get("notes", ""))
    return {
        "field_class": field_class,
        "raw_text": "" if raw_text is None else str(raw_text),
        "value": "" if value is None else str(value),
        "value_source": str(field.get("value_source") or "exact"),
        "note": _translated_field_note(raw_field_class, field_class, note),
    }


def _normalize_repair_field_class(value: object) -> FieldClass:
    raw = str(value or "note")
    if raw in {
        "student_name",
        "level",
        "star",
        "exclusive_weapon_level",
        "equipment_levels",
        "skill_levels",
        "affection",
        "bonus_stats",
        "assist",
        "note",
    }:
        return raw  # type: ignore[return-value]
    return "note"


def _translated_field_note(raw_field_class: str, field_class: FieldClass, note: object) -> str:
    parts: list[str] = []
    if note:
        parts.append(str(note))
    if raw_field_class != field_class:
        parts.append(f"translated field_class from {raw_field_class}")
    return "; ".join(parts)


def _normalize_notes(payload: dict[str, object], marker: str | None) -> list[str]:
    notes: list[str] = []
    for key in ("notes", "issues"):
        value = payload.get(key)
        if isinstance(value, list):
            notes.extend(str(item) for item in value)
        elif value:
            notes.append(str(value))
    if marker is not None:
        notes.append(marker)
    return notes


def _append_repair_field(fields: list[dict[str, str]], field_class: FieldClass, payload: dict[str, object], *keys: str) -> None:
    for key in keys:
        value = payload.get(key)
        if value is None or value == "":
            continue
        if isinstance(value, (list, tuple)):
            text = "-".join("?" if item is None else str(item) for item in value)
        else:
            text = str(value)
        fields.append(_repair_field(field_class, text, text))
        return


def _repair_field(field_class: FieldClass, raw_text: str, value: str) -> dict[str, str]:
    return {
        "field_class": field_class,
        "raw_text": raw_text,
        "value": value,
        "value_source": "exact",
        "note": "",
    }


def _find_json_end(text: str) -> int | None:
    opener = text[0] if text else ""
    pairs = {"{": "}", "[": "]"}
    if opener not in pairs:
        return None
    stack = [pairs[opener]]
    in_string = False
    escaped = False
    for index, char in enumerate(text[1:], start=1):
        if escaped:
            escaped = False
            continue
        if char == "\\" and in_string:
            escaped = True
            continue
        if char == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if char in pairs:
            stack.append(pairs[char])
            continue
        if stack and char == stack[-1]:
            stack.pop()
            if not stack:
                return index + 1
    return None


def _complete_classifications(
    parsed: LineClassificationResponse,
    lines: list[SourceLine],
) -> LineClassificationResponse:
    seen: dict[str, LineClassification] = {}
    for item in parsed.lines:
        seen.setdefault(item.line_id, item)
    completed = [
        seen.get(line.line_id)
        or LineClassification(
            line_id=line.line_id,
            label="irrelevant",
            reason="unlisted",
        )
        for line in lines
    ]
    return LineClassificationResponse(
        status=parsed.status,
        lines=completed,
        warnings=list(parsed.warnings),
    )


def _draft_member_to_member(
    draft: ParsedMemberDraft,
    *,
    team: TeamDraft,
    fallback_slot: int,
    line_by_id: dict[str, SourceLine],
    student_alias_index: dict[str, str] | None,
    student_roles_by_name: dict[str, str] | None,
    student_ids_by_name: dict[str, str] | None,
) -> tuple[extract.TeamMember, dict[str, Any]]:
    values = _member_values_from_fields(draft)
    validation = _unvalidated_model_member_trace(draft, values)
    student_name = str(values.get("student_name") or "")
    resolution = resolve_student_span(student_name, student_alias_index)
    issues = list(validation["issues"])
    if resolution.ambiguous:
        issues.append("ambiguous_student")

    equipment = tuple(values["equipment_levels"]) if values.get("equipment_levels") else None
    affection = tuple(values["affection"]) if values.get("affection") else None
    bonus_stats = tuple(values["bonus_stats"]) if values.get("bonus_stats") else None
    issues.extend(
        extract.member_issues(
            student=resolution.name,
            known_student=resolution.known,
            level=values.get("level"),
            star=values.get("star"),
            weapon_star=values.get("weapon_star"),
            equipment_levels=equipment,
            skill_levels=values.get("skill_levels"),
            affection=affection,
            bonus_stats=bonus_stats,
            catalog_available=bool(student_alias_index),
        )
    )
    slot = draft.slot_index if draft.slot_index is not None else fallback_slot
    sid = student_ids_by_name.get(resolution.name) if student_ids_by_name else None

    role_issue = _slot_role_issue(slot, resolution.name, student_roles_by_name)
    if role_issue is not None:
        issues.append(role_issue)

    return (
        extract.TeamMember(
            sid=sid,
            student=resolution.name or student_name,
            slot_index=slot,
            level=values.get("level"),
            star=values.get("star"),
            weapon_star=values.get("weapon_star"),
            equipment_levels=equipment,
            affection=affection,
            bonus_stats=bonus_stats,
            skill_levels=values.get("skill_levels"),
            issues=tuple(dict.fromkeys(issues)),
            raw_line=draft.source_text,
        ),
        validation,
    )


def _unvalidated_model_member_trace(draft: ParsedMemberDraft, values: dict[str, Any]) -> dict[str, Any]:
    return {
        "source_line_ids": draft.source_line_ids,
        "expected_source_text": None,
        "model_source_text": draft.source_text,
        "derived_values": values,
        "issues": [],
        "parser": "model_repair_unvalidated",
    }


def _member_values_from_fields(draft: ParsedMemberDraft) -> dict[str, Any]:
    values: dict[str, Any] = {
        "student_name": "",
        "level": None,
        "star": None,
        "weapon_star": None,
        "equipment_levels": None,
        "skill_levels": None,
        "affection": [],
        "bonus_stats": [],
    }
    source = draft.source_text
    for field in draft.fields:
        raw_text = field.raw_text.strip()
        text_value = field.value.strip()
        if field.value_source == "exact" and text_value and text_value not in source and raw_text in source:
            # An "exact" value missing from the source is distrusted, but a
            # reformatted build value ("T8T10T8" -> "8/10/8", "ＭＭＭＭ" ->
            # "MMMM") keeps the same digits and parses better than the raw
            # text, so only fall back there when the numbers changed.
            if field.field_class not in _REFORMATTABLE_FIELDS or _digits(text_value) != _digits(raw_text):
                text_value = raw_text
        if field.field_class == "student_name" and not values["student_name"]:
            values["student_name"] = text_value or raw_text
        elif field.field_class == "level" and values["level"] is None:
            values["level"] = _first_int(text_value) or _first_int(raw_text)
        elif field.field_class == "star" and values["star"] is None:
            values["star"] = _first_int(text_value) or _first_int(raw_text)
        elif field.field_class == "exclusive_weapon_level" and values["weapon_star"] is None:
            values["weapon_star"] = _weapon_value(text_value) or _weapon_value(raw_text)
        elif field.field_class == "equipment_levels" and values["equipment_levels"] is None:
            values["equipment_levels"] = _equipment_value(text_value) or _equipment_value(raw_text)
        elif field.field_class == "skill_levels" and values["skill_levels"] is None:
            values["skill_levels"] = text_value or raw_text
        elif field.field_class == "affection":
            value = text_value or raw_text
            if value:
                values["affection"].append(value)
        elif field.field_class == "bonus_stats":
            value = text_value or raw_text
            if value:
                values["bonus_stats"].append(value)
    if not values["affection"]:
        values["affection"] = None
    if not values["bonus_stats"]:
        values["bonus_stats"] = None
    return values


_REFORMATTABLE_FIELDS = frozenset({"equipment_levels", "skill_levels"})


def _digits(value: str) -> str:
    return "".join(char for char in unicodedata.normalize("NFKC", value) if char.isdigit())


def _first_int(value: str) -> int | None:
    match = re.search(r"\d+", value)
    if not match:
        return None
    return int(match.group(0))


def _weapon_value(value: str) -> int | None:
    match = re.search(r"(?:固有(?:武器)?|固)\s*[☆★]?\s*([1-5])", value)
    if match:
        return int(match.group(1))
    match = re.search(r"UE\s*([1-5])(?:\s*/\s*[3-6]0)?", value, re.IGNORECASE)
    if match:
        return int(match.group(1))
    match = re.search(r"UE\s*([3-6])0", value, re.IGNORECASE)
    if match:
        return max(int(match.group(1)) - 2, 1)
    return _first_int(value)


def _equipment_value(value: str) -> list[int | None] | None:
    text = value.strip()
    if not text:
        return None
    text = re.sub(r"^[Tt]", "", text)
    parts = re.split(r"\s*[/-]\s*|\s+", text)
    result: list[int | None] = []
    for part in parts:
        if not part:
            continue
        parsed = _equipment_part_value(part)
        if parsed is not None or part in {"?", "？", "_"}:
            result.append(parsed)
    return result or None


def _equipment_part_value(value: str) -> int | None:
    normalized = re.sub(r"[０-９]", lambda match: str(ord(match.group(0)) - ord("０")), value.strip())
    if normalized in {"?", "？", "_"}:
        return None
    match = re.search(r"\d+", normalized)
    return int(match.group(0)) if match else None


def _slot_role_issue(
    slot: int,
    student: str,
    student_roles_by_name: dict[str, str] | None,
) -> str | None:
    if not student_roles_by_name:
        return None
    role = student_roles_by_name.get(student)
    if role == "special" and 1 <= slot <= 4:
        return "special_in_striker_slot"
    if role == "striker" and slot >= 5:
        return "striker_in_special_slot"
    return None


def _team_source_payload(team: TeamDraft, line_by_id: dict[str, SourceLine]) -> list[dict[str, object]]:
    return [
        {"line_id": line_id, "text": line_by_id[line_id].text}
        for line_id in team.line_ids
        if line_id in line_by_id
    ]


def _final_status(
    model_status: PresenceStatus,
    teams: list[extract.TeamComposition],
) -> PresenceStatus:
    # Explicit presence predicate replacing the old confidence-threshold logic.
    # The member-count and known-ratio thresholds are provisional and should be
    # revisited once a labeled gold set exists.
    if not teams:
        return "not_present" if model_status == "not_present" else "uncertain"

    classifier_saw_teams = model_status != "not_present"
    has_plausible_full_team = any(len(team.members) >= 4 for team in teams)
    members = [member for team in teams for member in team.members]
    known_members = [
        member
        for member in members
        if "unknown_student" not in member.issues and "unresolved_student" not in member.issues
    ]
    most_members_known = bool(members) and len(known_members) * 2 >= len(members)
    no_oversized_team = all("too_many_members" not in team.penalties for team in teams)

    if classifier_saw_teams and has_plausible_full_team and most_members_known and no_oversized_team:
        return "present"
    return "uncertain"


def _is_hard_gap(text: str) -> bool:
    stripped = text.strip()
    return not stripped or stripped.startswith(("http://", "https://", "#"))


def _member_repair_config(config: ParserConfig) -> ParserConfig:
    if not config.include_thoughts:
        return config
    return replace(config, max_tokens=max(config.max_tokens, REPAIR_THINKING_MIN_MAX_TOKENS))


def _classification_config(config: ParserConfig) -> ParserConfig:
    return replace(config, include_thoughts=False, thinking_budget=None, thinking_level=None)
