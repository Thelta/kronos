"""Deterministic member-row extraction for Blue Archive team compositions.

This module is the live subset of the original root-level ``team_comp_parser.py``:
field regexes, member-line parsing, slot normalization, student-name resolution,
and issue/penalty flagging. The pre-LLM team segmentation half and the numeric
confidence scoring system were removed; issues, penalties, and warnings carry
the same uncertainty signals as flags instead of arithmetic.
"""

from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher
import re
from typing import Literal, Sequence
import unicodedata


PresenceStatus = Literal["present", "uncertain", "not_present"]

LEVEL_RE = re.compile(
    r"(?:(?<![A-Za-z0-9])L[Vv]\.?[,，]?\s*(?P<level>\d{1,3})|(?<!\d)(?P<level_rev>\d{1,3})\s*L[Vv]\.?)"
)
STAR_RE = re.compile(r"(?:(?:星|[☆★])\s*(?P<star>[1-5])|(?<![A-Za-z0-9])(?P<star_suffix>[1-5])\s*\*(?![A-Za-z0-9]))")
WEAPON_STAR_RE = re.compile(
    r"(?:(?:固有(?:武器)?|固)\s*[☆★]?\s*(?P<weapon>[1-5])|(?<![A-Za-z0-9])U[Ee]\s*(?P<weapon_ue>[3-6]0)(?![A-Za-z0-9])|(?<![A-Za-z0-9])U[Ee]\s*(?P<weapon_rank>[1-5])\s*/\s*[3-6]0(?![A-Za-z0-9]))"
)
EQUIPMENT_RE = re.compile(
    r"(?:\bT\s*|装備\s*)(?P<equip>[0-9０-９?？]+(?:(?:\s*[/-]\s*|\s+)[0-9０-９?？]+){0,3})(?=$|[\s　]|WB|絆)",
    re.IGNORECASE,
)
SKILL_RE = re.compile(r"(?:^|[\s　])(?P<skill>[MｍmＭ0-9０-９?？]{4})(?=$|[\s　])")
LABELED_SKILL_RE = re.compile(r"スキル\s*(?P<skill>[MｍmＭ0-9０-９?？]{4})")
SLOT_MARKER_RE = re.compile(r"[（(]\s*(?P<slot>[1-6])\s*番\s*[）)]")
SLOT_SUFFIX_RE = re.compile(r"(?P<slot>[1-6])\s*番\s*$")
SLOT_SUFFIX_SYMBOL_RE = re.compile(r"(?P<slot>[1-6])[＿_]+\s*$")
CIRCLED_SLOT_SUFFIX_RE = re.compile(
    r"(?P<slot>[①②③④⑤⑥❶❷❸❹❺❻⑴⑵⑶⑷⑸⑹])(?:[＿_、，,・|/]+)?\s*$"
)
CORE_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9])L[Vv]\.?[,，]?\s*\d{1,3}|(?<!\d)\d{1,3}\s*L[Vv]\.?|(?:星|[☆★])\s*[1-5]|(?<![A-Za-z0-9])[1-5]\s*\*(?![A-Za-z0-9])|(?:固有(?:武器)?|固)\s*[☆★]?\s*[1-5]|(?<![A-Za-z0-9])U[Ee]\s*(?:[3-6]0|[1-5]\s*/\s*[3-6]0)(?![A-Za-z0-9])|(?:\bT\s*|装備\s*)[0-9０-９?？]+(?:[/-][0-9０-９?？]+){0,3}|スキル\s*[MｍmＭ0-9０-９?？]{4}|(?:^|[\s　])[MｍmＭ0-9０-９?？]{4}(?=$|[\s　])"
)

AFFECTION_PATTERNS = (
    re.compile(r"絆\s*\d+(?:\s*/\s*\d+)*"),
)

BONUS_STAT_PATTERNS = (
    re.compile(r"能力\s*\d+\s+\d+\s+\d+"),
    re.compile(r"愛用品\s*T?\s*\d+"),
    re.compile(r"\bWB[^\s]*\d+"),
    re.compile(r"(?:HP|攻撃|治癒|体)\s*/\s*(?:HP|攻撃|治癒|体)\s*\d+"),
    re.compile(r"(?:HP|攻撃|治癒|体)\s*\d+"),
)

STYLE_PREFIXES = (
    "水着",
    "アイドル",
    "臨戦",
    "制服",
    "パジャマ",
    "キャンプ",
    "体操服",
    "ドレス",
    "メイド",
    "バニーガール",
    "バニー",
    "正月",
    "温泉",
    "クリスマス",
    "応援団",
    "ライディング",
    "チーパオ",
    "私服",
    "ガイド",
    "通常",
    "幼女",
    "アルバイト",
)

IGNORE_LINE_PREFIXES = (
    "http://",
    "https://",
    "#",
    "※",
    "⇒",
    "->",
    "→",
    "VoicePeak",
    "ご視聴",
    "チャンネル登録",
    "Twitter",
)

IGNORE_LINE_CONTAINS = (
    "ブルアカwiki",
    "チャプター",
    "参考にさせていただいた動画",
)

SUPPORT_STAT_LINE_RE = re.compile(r"^(?:H|HP|攻|攻撃|防|防御|治|治癒)\s*\d+\s*$", re.IGNORECASE)
TRAILING_NAME_DECORATION_RE = re.compile(r"[＿_、，,・|/\\:：;\-~〜。･]+\s*$")
LEADING_ASSIST_MARKER_RE = re.compile(
    r"^(?:[（(]\s*[AaＡａ]\s*[）)]|助っ?人[:：\s　]*|レンタル[:：\s　]*|借り[:：\s　]*)"
)
ATTACHED_COMPACT_SKILL_SUFFIX_RE = re.compile(r"(?P<name>.+?)(?P<skill>[MｍmＭ０-９0-9?？]{4})$")
ATTACHED_COMPACT_SKILL_TOKEN_RE = re.compile(
    r"^[\s　\-*・※⇒→]*[^\s　:：]+?(?P<skill>[MｍmＭ０-９0-9?？]{4})(?=[\s　]|$|固|星|[☆★]|[Tt]|L[Vv]|\d{1,3}\s*L[Vv])"
)
ATTACHED_LEVEL_SUFFIX_RE = re.compile(
    r"(?P<name>.+?)(?:L[Vv]\.?[,，]?\s*[0-9０-９]{1,3}|[0-9０-９]{1,3}\s*L[Vv]\.?)$"
)
ATTACHED_STAR_SUFFIX_RE = re.compile(r"(?P<name>.+?)(?:星|[☆★])\s*[1-5１-５]$")
ATTACHED_WEAPON_SUFFIX_RE = re.compile(
    r"(?P<name>.+?)(?:(?:固有(?:武器)?|固)\s*[☆★]?\s*[1-5１-５]|U[Ee]\s*[1-5]\s*/\s*[3-6]0|U[Ee]\s*[3-6]0)$"
)
ATTACHED_EQUIPMENT_SUFFIX_RE = re.compile(
    r"(?P<name>.+?)(?:[Tt]|装備)\s*[0-9０-９?？]+(?:(?:[/-])\s*[0-9０-９?？]+){0,3}$"
)
LEADING_LEVEL_TOKEN_RE = re.compile(
    r"^(?:L[Vv]\.?[,，]?\s*\d{1,3}|\d{1,3}\s*L[Vv]\.?)(?:[\s　,，/・|:：]+)?"
)
LEADING_STAR_TOKEN_RE = re.compile(r"^(?:星|[☆★])\s*[1-5](?:[\s　,，/・|:：]+)?")
LEADING_WEAPON_TOKEN_RE = re.compile(
    r"^(?:(?:固有(?:武器)?|固)\s*[☆★]?\s*[1-5]|U[Ee]\s*(?:[3-6]0|[1-5]\s*/\s*[3-6]0))(?:[\s　,，/・|:：]+)?"
)
LEADING_SKILL_TOKEN_RE = re.compile(r"^[MｍmＭ０-９0-9?？]{4}(?:[\s　,，/・|:：]+)?")
LEADING_EQUIPMENT_TOKEN_RE = re.compile(
    r"^(?:[Tt]|装備)\s*[0-9０-９?？]+(?:(?:[/-])\s*[0-9０-９?？]+){0,3}(?:[\s　,，/・|:：]+)?"
)

CIRCLED_SLOT_TO_INDEX = {
    "①": 1,
    "②": 2,
    "③": 3,
    "④": 4,
    "⑤": 5,
    "⑥": 6,
    "❶": 1,
    "❷": 2,
    "❸": 3,
    "❹": 4,
    "❺": 5,
    "❻": 6,
    "⑴": 1,
    "⑵": 2,
    "⑶": 3,
    "⑷": 4,
    "⑸": 5,
    "⑹": 6,
}


@dataclass(slots=True)
class TeamMember:
    sid: str | None
    student: str
    slot_index: int
    level: int | None
    star: int | None
    weapon_star: int | None
    equipment_levels: tuple[int | None, ...] | None
    affection: tuple[str, ...] | None
    bonus_stats: tuple[str, ...] | None
    skill_levels: str | None
    explicit_slot: bool = False
    issues: tuple[str, ...] = ()
    raw_line: str = ""

    @property
    def talent_unlock(self) -> tuple[str, ...] | None:
        return self.affection


@dataclass(slots=True)
class TeamComposition:
    team_index: int
    header: str
    members: list[TeamMember]
    penalties: tuple[str, ...] = ()


@dataclass(slots=True)
class TeamCompositionParseResult:
    status: PresenceStatus
    teams: list[TeamComposition]
    warnings: tuple[str, ...] = ()


def normalize_description(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text)
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
    # Remove zero-width characters often copied from YouTube descriptions.
    normalized = normalized.replace("\u200b", "").replace("\ufeff", "")
    return normalized


def build_student_alias_index(
    student_names: Sequence[str],
    *,
    search_tags_by_name: dict[str, Sequence[str]] | None = None,
) -> dict[str, str]:
    canonical_by_normalized: dict[str, str] = {}
    for name in student_names:
        canonical_name = name.strip()
        if not canonical_name:
            continue
        normalized_name = normalize_student_key(canonical_name)
        if not normalized_name:
            continue
        canonical_by_normalized.setdefault(normalized_name, canonical_name)
        for canonical_form in _canonical_student_forms(
            canonical_name,
            use_style_aliases=True,
        ):
            canonical_by_normalized.setdefault(canonical_form, canonical_name)

    if search_tags_by_name:
        for canonical_name_raw, raw_tags in search_tags_by_name.items():
            canonical_name = canonical_name_raw.strip()
            if not canonical_name:
                continue
            normalized_canonical = normalize_student_key(canonical_name)
            if normalized_canonical:
                canonical_by_normalized.setdefault(normalized_canonical, canonical_name)
            for raw_tag in raw_tags:
                tag = str(raw_tag).strip()
                if not tag:
                    continue
                normalized_tag = normalize_student_key(tag)
                if not normalized_tag:
                    continue
                canonical_by_normalized.setdefault(normalized_tag, canonical_name)
    return canonical_by_normalized


def _has_core_token(line: str) -> bool:
    return CORE_TOKEN_RE.search(line) is not None or ATTACHED_COMPACT_SKILL_TOKEN_RE.search(line) is not None


def parse_member_line(
    line: str,
    slot_index: int,
    *,
    student_alias_index: dict[str, str] | None,
    use_style_aliases: bool,
) -> TeamMember | None:
    if _should_skip_line(line):
        return None
    has_core_token = _has_core_token(line)
    raw_student = extract_student_name(line)
    if (not raw_student or not _looks_like_member_prefix(raw_student)) and has_core_token:
        from_trailing_tokens = _extract_student_name_after_leading_tokens(line)
        if from_trailing_tokens:
            raw_student = from_trailing_tokens
    if not raw_student and not has_core_token:
        raw_student = _extract_student_name_without_tokens(line)
    if not raw_student:
        return None
    if not has_core_token:
        if student_alias_index is None:
            return None
        if not _looks_like_tokenless_member_line(line):
            return None
    if not _looks_like_member_prefix(raw_student):
        return None
    explicit_slot = _extract_explicit_slot_index(line, raw_student)
    cleaned_student = _remove_slot_marker(raw_student)
    student, known_student = resolve_student_name(
        cleaned_student,
        student_alias_index,
        use_style_aliases=use_style_aliases,
    )
    if not has_core_token and not known_student:
        return None

    level = _extract_level(line)
    star = _extract_int(STAR_RE, line, "star")
    weapon_star = _extract_int(WEAPON_STAR_RE, line, "weapon")
    equipment_levels = _extract_equipment_levels(line)
    skill_levels = _extract_skill_levels(line)
    affection = _extract_affection(line)
    bonus_stats = _extract_bonus_stats(line)

    issues = member_issues(
        student=student,
        known_student=known_student,
        level=level,
        star=star,
        weapon_star=weapon_star,
        equipment_levels=equipment_levels,
        skill_levels=skill_levels,
        affection=affection,
        bonus_stats=bonus_stats,
        catalog_available=bool(student_alias_index),
    )
    if not has_core_token:
        issues.append("tokenless_member_line")
        if _looks_like_support_member_line(line):
            issues.append("support_member")

    return TeamMember(
        sid=None,
        student=student,
        slot_index=explicit_slot if explicit_slot is not None else slot_index,
        level=level,
        star=star,
        weapon_star=weapon_star,
        equipment_levels=equipment_levels,
        affection=affection,
        bonus_stats=bonus_stats,
        skill_levels=skill_levels,
        explicit_slot=explicit_slot is not None,
        issues=tuple(issues),
        raw_line=line,
    )


def normalize_member_slot(
    member: TeamMember,
    existing_members: Sequence[TeamMember],
    used_slots: set[int],
) -> None:
    slot = member.slot_index
    if 1 <= slot <= 6 and slot not in used_slots:
        used_slots.add(slot)
        return

    if 1 <= slot <= 6 and slot in used_slots and member.explicit_slot:
        reassigned = _reassign_non_explicit_occupant(
            target_slot=slot,
            existing_members=existing_members,
            used_slots=used_slots,
        )
        if reassigned:
            used_slots.add(slot)
            return

    replacement = _next_available_slot(used_slots)
    if replacement is None:
        replacement = max(used_slots, default=0) + 1

    if replacement != slot:
        _apply_slot_reassignment(member, replacement)
    used_slots.add(member.slot_index)


def _next_available_slot(used_slots: set[int]) -> int | None:
    for slot in range(1, 7):
        if slot not in used_slots:
            return slot
    return None


def _reassign_non_explicit_occupant(
    *,
    target_slot: int,
    existing_members: Sequence[TeamMember],
    used_slots: set[int],
) -> bool:
    for existing in reversed(existing_members):
        if existing.slot_index != target_slot:
            continue
        if existing.explicit_slot:
            return False

        replacement = _next_available_slot(used_slots)
        if replacement is None:
            replacement = max(used_slots, default=0) + 1

        _apply_slot_reassignment(existing, replacement)
        used_slots.add(existing.slot_index)
        return True
    return False


def _apply_slot_reassignment(member: TeamMember, replacement: int) -> None:
    member.slot_index = replacement
    member.issues = tuple((*member.issues, "slot_reassigned"))


def extract_student_name(line: str) -> str:
    table_student = _extract_student_name_from_table_row(line)
    if table_student:
        return table_student

    token_starts: list[int] = []
    for regex in (LEVEL_RE, STAR_RE, WEAPON_STAR_RE, EQUIPMENT_RE, LABELED_SKILL_RE, SKILL_RE):
        match = regex.search(line)
        if match:
            token_starts.append(match.start())
    attached_skill_match = ATTACHED_COMPACT_SKILL_TOKEN_RE.search(line)
    if attached_skill_match:
        token_starts.append(attached_skill_match.start("skill"))

    if not token_starts:
        return ""

    first_start = min(token_starts)
    prefix = line[:first_start]
    prefix = re.sub(r"^[\s\-*・※⇒→\d.()]+", "", prefix)
    prefix = prefix.strip(" \t:：　-")
    prefix = prefix.removesuffix("：").removesuffix(":").strip()
    return _strip_attached_stat_suffixes(prefix)


def _extract_student_name_without_tokens(line: str) -> str:
    stripped = line.strip()
    if not stripped:
        return ""
    stripped = re.sub(r"^[\s\-*・※⇒→\d.]+", "", stripped).strip()
    if not stripped:
        return ""
    first = re.split(r"[\s　:：]", stripped, maxsplit=1)[0]
    return _strip_attached_stat_suffixes(first.strip(" \t:：　-"))


def _extract_student_name_after_leading_tokens(line: str) -> str:
    stripped = line.strip()
    if not stripped:
        return ""
    stripped = re.sub(r"^[\s\-*・※⇒→]+", "", stripped).strip()
    if not stripped:
        return ""
    trimmed = _trim_leading_stat_tokens(stripped)
    if not trimmed or trimmed == stripped:
        return ""
    student = extract_student_name(trimmed)
    if student:
        return student
    return _extract_student_name_without_tokens(trimmed)


def _trim_leading_stat_tokens(text: str) -> str:
    current = text
    patterns = (
        LEADING_LEVEL_TOKEN_RE,
        LEADING_STAR_TOKEN_RE,
        LEADING_WEAPON_TOKEN_RE,
        LEADING_SKILL_TOKEN_RE,
        LEADING_EQUIPMENT_TOKEN_RE,
    )
    while True:
        updated = current
        for pattern in patterns:
            match = pattern.match(current)
            if not match:
                continue
            updated = current[match.end() :].lstrip(" \t　,，/・|:：")
            break
        if updated == current:
            return current
        current = updated


def _looks_like_tokenless_member_line(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return False
    if len(stripped) > 40:
        return False
    if "http" in stripped.lower():
        return False
    if any(token in stripped for token in ("参考", "動画", "配信", "攻略", "目標", "チャプター", "再生")):
        return False
    return True


def _looks_like_support_member_line(line: str) -> bool:
    stripped = unicodedata.normalize("NFKC", line).strip()
    return bool(re.search(r"(?:助っ?人|レンタル|借り|完全体|(?:^|[\s　])A[ァ-ヶ一-龯A-Za-z])", stripped))


def _extract_explicit_slot_index(line: str, raw_student: str) -> int | None:
    match = SLOT_MARKER_RE.search(line)
    if not match:
        student_match = SLOT_SUFFIX_RE.search(raw_student.strip())
        if student_match:
            return int(student_match.group("slot"))
        symbol_match = SLOT_SUFFIX_SYMBOL_RE.search(raw_student.strip())
        if symbol_match:
            return int(symbol_match.group("slot"))
        circled_match = CIRCLED_SLOT_SUFFIX_RE.search(raw_student.strip())
        if circled_match:
            return _circled_slot_to_index(circled_match.group("slot"))
        return None
    return int(match.group("slot"))


def _remove_slot_marker(text: str) -> str:
    cleaned = SLOT_MARKER_RE.sub("", text)
    cleaned = SLOT_SUFFIX_RE.sub("", cleaned)
    cleaned = SLOT_SUFFIX_SYMBOL_RE.sub("", cleaned)
    cleaned = CIRCLED_SLOT_SUFFIX_RE.sub("", cleaned)
    return _strip_trailing_name_decoration(cleaned).strip()


def _extract_student_name_from_table_row(line: str) -> str | None:
    if "|" not in line:
        return None
    stripped = line.strip()
    if re.fullmatch(r"\|?[-\s|:]+\|?", stripped):
        return None
    parts = [part.strip() for part in stripped.strip("|").split("|")]
    if len(parts) < 3:
        return None
    name = parts[2].strip()
    if not name or name in {"名前", "Name"}:
        return None
    return name


def _should_skip_line(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return True
    lowered = stripped.lower()
    for prefix in IGNORE_LINE_PREFIXES:
        if lowered.startswith(prefix.lower()):
            return True
    for token in IGNORE_LINE_CONTAINS:
        if token in stripped:
            return True
    if re.match(r"^\d{1,2}:\d{2}", stripped):
        return True
    if SUPPORT_STAT_LINE_RE.match(stripped):
        return True
    if "|" in stripped and ("名前" in stripped or "スキル" in stripped or "装備" in stripped):
        return True
    return False


def _looks_like_member_prefix(prefix: str) -> bool:
    normalized_prefix = unicodedata.normalize("NFKC", prefix).strip()
    if len(normalized_prefix) > 30:
        return False
    if not re.search(r"[A-Za-zぁ-んァ-ヶ一-龯]", normalized_prefix):
        return False
    if len(normalized_prefix) > 10 and re.search(
        r"(?:ので|なら|ですが|ため|ように|前回|今回|動画|最後|問題|必要|厳しい|思います|ください)",
        normalized_prefix,
    ):
        return False
    if len(normalized_prefix) > 12 and re.search(r"[ぁ-ん]{2,}", normalized_prefix):
        return False
    if any(
        token in prefix
        for token in ("スキル", "装備", "絆", "治癒", "攻撃", "防御", "HP", "参照", "http")
    ):
        return False
    if prefix.startswith(("「", "『", "【", "⇒", "※")):
        return False
    return True


def normalize_student_key(name: str) -> str:
    key = unicodedata.normalize("NFKC", name).strip()
    key = key.replace("（", "(").replace("）", ")")
    key = key.replace(" ", "").replace("　", "")
    key = LEADING_ASSIST_MARKER_RE.sub("", key)
    key = re.sub(r"^[※＊*・|:：]+", "", key)
    key = SLOT_SUFFIX_RE.sub("", key)
    key = SLOT_SUFFIX_SYMBOL_RE.sub("", key)
    key = CIRCLED_SLOT_SUFFIX_RE.sub("", key)
    key = _strip_trailing_name_decoration(key)
    key = key.strip(" \t:：|")
    return key


def _strip_trailing_name_decoration(text: str) -> str:
    return TRAILING_NAME_DECORATION_RE.sub("", text)


def _circled_slot_to_index(slot: str) -> int | None:
    return CIRCLED_SLOT_TO_INDEX.get(slot)


def _looks_like_student_base(base: str) -> bool:
    if len(base.strip()) < 2:
        return False
    normalized_base = unicodedata.normalize("NFKC", base)
    return re.search(r"[A-Za-zぁ-んァ-ヶ一-龯]", normalized_base) is not None


def _strip_attached_stat_suffixes(name: str) -> str:
    stripped = name.strip()
    if not stripped:
        return ""

    suffix_patterns = (
        ATTACHED_EQUIPMENT_SUFFIX_RE,
        ATTACHED_WEAPON_SUFFIX_RE,
        ATTACHED_STAR_SUFFIX_RE,
        ATTACHED_LEVEL_SUFFIX_RE,
        ATTACHED_COMPACT_SKILL_SUFFIX_RE,
    )
    current = stripped
    while True:
        updated = current
        for pattern in suffix_patterns:
            match = pattern.fullmatch(current)
            if not match:
                continue
            base = match.group("name").strip()
            if not _looks_like_student_base(base):
                continue
            updated = base
            break
        if updated == current:
            return current
        current = updated


def _normalize_compact_skill_token(token: str) -> str | None:
    normalized = unicodedata.normalize("NFKC", token).upper()
    if not re.fullmatch(r"[M0-9?]{4}", normalized):
        return None
    return normalized


def resolve_student_name(
    raw_student: str,
    student_alias_index: dict[str, str] | None,
    *,
    use_style_aliases: bool,
) -> tuple[str, bool]:
    if not student_alias_index:
        # No catalog to resolve against: the name is kept but never "known".
        return raw_student, False

    key = normalize_student_key(raw_student)
    canonical_names = tuple(dict.fromkeys(student_alias_index.values()))
    search_keys = build_student_search_keys(key, use_style_aliases=use_style_aliases)

    for search_key in search_keys:
        alias_match = student_alias_index.get(search_key)
        if alias_match is not None:
            return alias_match, True

    for search_key in search_keys:
        alias_fuzzy = _fuzzy_alias_match(search_key, student_alias_index)
        if alias_fuzzy is not None:
            return alias_fuzzy, True

    for search_key in search_keys:
        exact = _simple_text_match(
            search_key,
            canonical_names,
            exact_only=True,
            use_style_aliases=use_style_aliases,
        )
        if exact is not None:
            return exact, True

    for search_key in search_keys:
        simple = _simple_text_match(
            search_key,
            canonical_names,
            exact_only=False,
            use_style_aliases=use_style_aliases,
        )
        if simple is not None:
            return simple, True

    for search_key in search_keys:
        fuzzy = _fuzzy_text_match(
            search_key,
            canonical_names,
            use_style_aliases=use_style_aliases,
        )
        if fuzzy is not None:
            return fuzzy, True
    return raw_student, False


def build_student_search_keys(key: str, *, use_style_aliases: bool) -> list[str]:
    keys: list[str] = [key]
    if key.startswith("A") and len(key) > 1:
        keys.append(key[1:])
    if key.endswith("(A)"):
        keys.append(key[:-3])
    if key.endswith("(助っ人)"):
        keys.append(key[: -len("(助っ人)")])
    if key.endswith("(レンタル)"):
        keys.append(key[: -len("(レンタル)")])

    if use_style_aliases:
        base, style = _extract_base_style_from_key(key)
        if style:
            keys.append(f"{style}{base}")
            keys.append(f"{base}({style})")
        elif base:
            keys.append(base)

    deduped_keys: list[str] = []
    seen: set[str] = set()
    for candidate in keys:
        if not candidate or candidate in seen:
            continue
        seen.add(candidate)
        deduped_keys.append(candidate)
    return deduped_keys


def _extract_base_style_from_key(key: str) -> tuple[str, str | None]:
    style_match = re.match(r"^(?P<base>.+?)\((?P<style>.+)\)$", key)
    if style_match:
        return style_match.group("base"), style_match.group("style")

    for style in sorted(STYLE_PREFIXES, key=len, reverse=True):
        if key.startswith(style) and len(key) > len(style):
            return key[len(style) :], style
    return key, None


def _canonical_student_forms(
    canonical_name: str,
    *,
    use_style_aliases: bool,
) -> tuple[str, ...]:
    canonical_key = normalize_student_key(canonical_name)
    if not use_style_aliases:
        return (canonical_key,) if canonical_key else ()
    base, style = _extract_base_style_from_key(canonical_key)
    forms = [canonical_key]
    if style:
        forms.append(f"{style}{base}")
        forms.append(f"{base}({style})")
        compact_style = style.removesuffix("ガール")
        if compact_style and compact_style != style:
            forms.append(f"{compact_style}{base}")
        for width in (1, 2, 3):
            if len(compact_style) >= width:
                forms.append(f"{compact_style[:width]}{base}")
        for abbreviation in _ascii_style_abbreviations(compact_style, base):
            forms.append(f"{abbreviation}{base}")
            forms.append(f"{abbreviation}.{base}")
            forms.append(f"{abbreviation}-{base}")
            forms.append(f"{abbreviation}_{base}")
    else:
        forms.append(f"通常{base}")
        forms.append(f"ノーマル{base}")
    # Do not add plain base for styled units; it creates ambiguous collisions.
    deduped: list[str] = []
    seen: set[str] = set()
    for form in forms:
        if not form or form in seen:
            continue
        seen.add(form)
        deduped.append(form)
    return tuple(deduped)


def _ascii_style_abbreviations(style: str, base: str) -> tuple[str, ...]:
    if not re.search(r"[A-Za-z]", style) or not re.search(r"[A-Za-z]", base):
        return ()
    style_words = re.findall(r"[A-Z]+(?=[A-Z][a-z]|$)|[A-Z]?[a-z]+|[0-9]+", style)
    abbreviations: list[str] = []
    if style_words:
        abbreviations.append("".join(word[0].upper() for word in style_words if word))
    abbreviations.append(style[0].upper())

    deduped: list[str] = []
    seen: set[str] = set()
    for abbreviation in abbreviations:
        if not abbreviation or abbreviation in seen:
            continue
        seen.add(abbreviation)
        deduped.append(abbreviation)
    return tuple(deduped)


def _simple_text_match(
    key: str,
    canonical_names: Sequence[str],
    *,
    exact_only: bool,
    use_style_aliases: bool,
) -> str | None:
    best_name: str | None = None
    best_score = -1.0
    tie = False

    for canonical_name in canonical_names:
        for form in _canonical_student_forms(
            canonical_name,
            use_style_aliases=use_style_aliases,
        ):
            if exact_only:
                if key != form:
                    continue
                score = 1.0
            else:
                if key == form:
                    score = 1.0
                elif key in form or form in key:
                    shorter = min(len(key), len(form))
                    longer = max(len(key), len(form))
                    score = shorter / longer
                    if shorter < 3 or score < 0.55:
                        continue
                else:
                    continue

            if score > best_score + 1e-9:
                best_name = canonical_name
                best_score = score
                tie = False
                continue
            if abs(score - best_score) <= 1e-9 and canonical_name != best_name:
                tie = True

    if best_name is None or tie:
        return None
    return best_name


def _fuzzy_text_match(
    key: str,
    canonical_names: Sequence[str],
    *,
    use_style_aliases: bool,
) -> str | None:
    best_name: str | None = None
    best_score = 0.0
    second_score = 0.0

    for canonical_name in canonical_names:
        forms = _canonical_student_forms(canonical_name, use_style_aliases=use_style_aliases)
        if not forms:
            continue
        form_score = max(_fuzzy_ratio(key, form) for form in forms)
        if form_score > best_score:
            second_score = best_score
            best_score = form_score
            best_name = canonical_name
            continue
        if form_score > second_score:
            second_score = form_score

    if best_name is None:
        return None

    if best_score >= 0.74 and (best_score - second_score) >= 0.06:
        return best_name
    return None


def _fuzzy_alias_match(key: str, alias_index: dict[str, str]) -> str | None:
    if len(key) < 4:
        return None

    best_by_canonical: dict[str, float] = {}
    for alias_key, canonical_name in alias_index.items():
        if not alias_key:
            continue
        score = _fuzzy_ratio(key, alias_key)
        previous = best_by_canonical.get(canonical_name)
        if previous is None or score > previous:
            best_by_canonical[canonical_name] = score

    if not best_by_canonical:
        return None

    ranked = sorted(best_by_canonical.items(), key=lambda item: item[1], reverse=True)
    best_name, best_score = ranked[0]
    second_score = ranked[1][1] if len(ranked) > 1 else 0.0
    if best_score >= 0.86 and (best_score - second_score) >= 0.05:
        return best_name
    return None


def _fuzzy_ratio(left: str, right: str) -> float:
    if not left or not right:
        return 0.0
    return SequenceMatcher(a=left, b=right).ratio()


def _extract_int(regex: re.Pattern[str], line: str, group_name: str) -> int | None:
    match = regex.search(line)
    if not match:
        return None
    value = match.groupdict().get(group_name)
    if value is None:
        value = match.groupdict().get(f"{group_name}_suffix")
    if value is None:
        value = match.groupdict().get(f"{group_name}_ue")
    if value is None:
        value = match.groupdict().get(f"{group_name}_rank")
    if value is None:
        return None
    parsed = int(value)
    if group_name == "weapon" and parsed >= 30:
        return (parsed // 10) - 2
    return parsed


def _extract_level(line: str) -> int | None:
    match = LEVEL_RE.search(line)
    if not match:
        return None
    level = match.group("level")
    if level is None:
        level = match.group("level_rev")
    if level is None:
        return None
    return int(level)


def _extract_equipment_levels(line: str) -> tuple[int | None, ...] | None:
    match = EQUIPMENT_RE.search(line)
    if not match:
        return None
    token = match.group("equip").strip()
    return _parse_equipment_token(token)


def _parse_equipment_token(token: str) -> tuple[int | None, ...] | None:
    if not token:
        return None

    normalized = unicodedata.normalize("NFKC", token.strip())
    normalized = re.sub(r"\s*[-/]\s*", "/", normalized)
    normalized = re.sub(r"\s+", "/", normalized)
    if "/" in normalized:
        parts = normalized.split("/")
        parsed_parts: list[int | None] = []
        for part in parts:
            parsed_parts.append(_parse_equipment_part(part))
        return tuple(parsed_parts)

    if "?" in normalized:
        return tuple(None for _ in normalized)

    if not normalized.isdigit():
        return None

    for target_parts in (3, 4):
        segmented = _segment_equipment_digits(normalized, target_parts)
        if segmented is not None:
            return segmented
    return tuple(int(ch) for ch in normalized)


def _parse_equipment_part(part: str) -> int | None:
    normalized = part.strip()
    if not normalized:
        return None
    if "?" in normalized:
        return None
    if not normalized.isdigit():
        return None
    return int(normalized)


def _segment_equipment_digits(digits: str, target_parts: int) -> tuple[int, ...] | None:
    result = _segment_equipment_digits_inner(digits, target_parts, 0)
    if result is None:
        return None
    return tuple(result)


def _segment_equipment_digits_inner(
    digits: str, target_parts: int, index: int
) -> list[int] | None:
    remaining_chars = len(digits) - index
    if target_parts == 0:
        if remaining_chars == 0:
            return []
        return None
    if remaining_chars < target_parts or remaining_chars > target_parts * 2:
        return None

    # Prefer two-digit chunks first so "10109" becomes 10/10/9.
    for width in (2, 1):
        if index + width > len(digits):
            continue
        chunk = digits[index : index + width]
        if width == 2 and chunk.startswith("0"):
            continue
        value = int(chunk)
        if value > 20:
            continue
        tail = _segment_equipment_digits_inner(digits, target_parts - 1, index + width)
        if tail is not None:
            return [value, *tail]
    return None


def _extract_skill_levels(line: str) -> str | None:
    labeled_match = LABELED_SKILL_RE.search(line)
    if labeled_match:
        return _normalize_compact_skill_token(labeled_match.group("skill"))

    match = SKILL_RE.search(line)
    if not match:
        attached = ATTACHED_COMPACT_SKILL_TOKEN_RE.search(line)
        if not attached:
            return None
        return _normalize_compact_skill_token(attached.group("skill"))
    return _normalize_compact_skill_token(match.group("skill"))


def _extract_affection(line: str) -> tuple[str, ...] | None:
    return _extract_side_tokens(line, AFFECTION_PATTERNS)


def _extract_bonus_stats(line: str) -> tuple[str, ...] | None:
    return _extract_side_tokens(line, BONUS_STAT_PATTERNS)


def _extract_side_tokens(line: str, patterns: tuple[re.Pattern[str], ...]) -> tuple[str, ...] | None:
    found: list[str] = []
    seen: set[str] = set()
    for pattern in patterns:
        for match in pattern.finditer(line):
            text = match.group(0).strip()
            if text in seen:
                continue
            seen.add(text)
            found.append(text)
    if not found:
        return None
    return tuple(found)


def member_issues(
    *,
    student: str,
    known_student: bool,
    level: int | None,
    star: int | None,
    weapon_star: int | None,
    equipment_levels: tuple[int | None, ...] | None,
    skill_levels: str | None,
    affection: tuple[str, ...] | None,
    bonus_stats: tuple[str, ...] | None,
    catalog_available: bool = True,
) -> list[str]:
    """Flag member-level extraction issues.

    ``unresolved_student`` (instead of ``unknown_student``) marks names that could
    not be checked because no student catalog was supplied at all.
    """
    issues: list[str] = []

    if not known_student:
        issues.append("unknown_student" if catalog_available else "unresolved_student")

    if star is None and weapon_star is None:
        issues.append("missing_star_and_weapon")

    if star is not None and weapon_star is not None and star < 5:
        issues.append("invalid_star_weapon_combo")

    return issues


def team_penalties(header: str, members: Sequence[TeamMember]) -> list[str]:
    penalties: list[str] = []

    if len(members) < 4:
        penalties.append("too_few_members")
    elif len(members) > 6:
        penalties.append("too_many_members")

    names = [member.student for member in members]
    if len(set(names)) != len(names):
        penalties.append("duplicate_student_in_team")

    invalid_count = sum(1 for member in members if "invalid_star_weapon_combo" in member.issues)
    if invalid_count:
        penalties.append(f"invalid_star_weapon_combo:{invalid_count}")

    return penalties


def global_structure_warnings(teams: Sequence[TeamComposition]) -> list[str]:
    warnings: list[str] = []

    indices = [team.team_index for team in teams]
    if indices:
        sorted_indices = sorted(indices)
        start_index = sorted_indices[0]
        if start_index > 1:
            warnings.append("global:team_index_starts_after_one")

        expected_indices = list(range(start_index, start_index + len(sorted_indices)))
        if sorted_indices != expected_indices:
            warnings.append("global:team_index_gap")

        if indices != sorted_indices:
            warnings.append("global:team_index_out_of_order")

    for team in teams:
        slots = [member.slot_index for member in team.members]
        if not slots:
            continue

        if len(team.members) > 6:
            warnings.append(f"team_{team.team_index}:too_many_members_global")

        if any(slot < 1 or slot > 6 for slot in slots):
            warnings.append(f"team_{team.team_index}:slot_out_of_range")

        if len(set(slots)) != len(slots):
            warnings.append(f"team_{team.team_index}:duplicate_slot_index")

        if len(team.members) >= 4 and min(slots) > 1:
            warnings.append(f"team_{team.team_index}:missing_front_slot")

    return list(dict.fromkeys(warnings))
