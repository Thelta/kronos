"""Deterministic cleanup and folding for OCR'd student names.

Three distinct jobs, deliberately kept separate:

``strip_ui_chrome``
    Remove text that bled into a slot's name region from surrounding UI --
    the 出撃 button, ``Enter``/``OK`` key hints, ``NowLoading``, raid timers,
    ``Lv.`` runs. Bleed inflates a reading's length, so this has to run before
    any "prefer the more complete reading" logic or chrome wins the comparison.

``normalize_display``
    Chrome-stripped text with an unbalanced ``（`` closed. This is what gets
    stored as ``raw_name`` -- readable, still faithful to what OCR saw.

``fold_key``
    An aggressive comparison key: homoglyph kanji folded to their katakana
    lookalikes, hiragana to katakana, dakuten stripped, small kana folded to
    full size, punctuation dropped. Only ever compare a folded reading against
    a folded candidate -- folding *both* sides means the collapse cannot lose
    information, it can only create collisions between candidates, which
    ``find_fold_collisions`` reports so they can be handled explicitly.

The homoglyph table covers substitutions actually observed in the S87 corpus
(八 for ハ, 木 for ホ, 三 for ミ, 力 for カ, 才 for オ) plus the shape-identical
kanji that pair with them. Genuinely ambiguous katakana pairs -- ソ/ン, シ/ツ,
ク/ワ, ス/ヌ, チ/テ -- are deliberately *not* folded: they are single-character
substitutions that fuzzy comparison already absorbs, and folding them would
collide distinct students.
"""

from __future__ import annotations

import re
import unicodedata

# Shape-alike kanji / symbols that OCR emits in place of katakana.
_HOMOGLYPHS = {
    "八": "ハ",
    "木": "ホ",
    "三": "ミ",
    "力": "カ",
    "口": "ロ",
    "二": "ニ",
    "工": "エ",
    "夕": "タ",
    "才": "オ",
    "千": "チ",
    "卜": "ト",
    "厶": "ム",
    "又": "ヌ",
    "彳": "イ",
    "丨": "ｌ",
    "儿": "ル",
    # Kanji 'one' and assorted dashes stand in for the long-vowel mark.
    "一": "ー",
    "‐": "ー",
    "–": "ー",
    "—": "ー",
    "―": "ー",
}

# Small kana fold to full size; ヶ/ヵ are counted with their large forms.
_SMALL_KANA = {
    "ァ": "ア", "ィ": "イ", "ゥ": "ウ", "ェ": "エ", "ォ": "オ",
    "ッ": "ツ", "ャ": "ヤ", "ュ": "ユ", "ョ": "ヨ", "ヮ": "ワ",
    "ヵ": "カ", "ヶ": "ケ",
}

# UI text observed bleeding into name regions.
_CHROME_PATTERNS = (
    r"NowLoading\.?",
    r"Enter",
    r"OK",
    r"出撃",
    r"参加不可",
    r"プリセット",
    r"総力戦編成",
    r"開始スキル",
    r"部隊\s*\d",
    r"L[vV]\s*\.?\s*\d*",
    r"\d{1,2}\s*:\s*\d{2}",
    r"STRIKER",
    r"SPECIAL",
    r"絆\s*\d*",
    r"WB\s*[\d/]*",
    r"SLOT",
    # Skill-level triples ('T10/10/10') and a truncated 'Lv.90' leader.
    r"T\s*\d+(?:\s*/\s*\d+)+",
    r"[vV]\s*\.\s*\d+",
)
_CHROME_RE = re.compile("|".join(_CHROME_PATTERNS))

# Leading bleed: one or two stray CJK glyphs followed by a separator, e.g.
# the '白、' in '白、ホシノ（臨戦）'.
_LEADING_BLEED_RE = re.compile(r"^[一-鿿]{1,2}[、,。\.\s]+")

_EDGE_JUNK_RE = re.compile(r"^[\s、,。\.\-_/\\|]+|[\s、,。\-_/\\|]+$")
_NON_WORD_RE = re.compile(r"[\W_]+", re.UNICODE)


def strip_ui_chrome(text: str) -> str:
    """Remove surrounding-UI text that leaked into a name reading."""
    if not text:
        return ""
    cleaned = _CHROME_RE.sub("", unicodedata.normalize("NFKC", text))
    cleaned = _LEADING_BLEED_RE.sub("", cleaned)
    return _EDGE_JUNK_RE.sub("", cleaned)


def normalize_display(text: str) -> str:
    """Chrome-stripped reading with an unbalanced opening paren closed.

    A reading with a closing paren but no opening one -- '（水着）' losing its
    base name entirely -- is *not* repaired. It is returned as-is so callers
    can reject it via :func:`is_structurally_complete`.
    """
    cleaned = strip_ui_chrome(text)
    cleaned = cleaned.replace("(", "（").replace(")", "）")
    if cleaned.count("（") == cleaned.count("）") + 1:
        cleaned = f"{cleaned}）"
    return cleaned


def is_structurally_complete(text: str) -> bool:
    """False when a reading cannot be trusted regardless of its match score.

    Catches the case where the base name was lost and only the parenthetical
    survived, which otherwise fuzzy-matches confidently onto an arbitrary
    student sharing that costume suffix.
    """
    cleaned = normalize_display(text)
    if not cleaned:
        return False
    if cleaned.count("（") != cleaned.count("）"):
        return False
    base = cleaned.split("（", 1)[0]
    return bool(base.strip())


def fold_key(text: str) -> str:
    """Aggressive comparison key. Apply to readings *and* candidates alike."""
    cleaned = strip_ui_chrome(text)
    if not cleaned:
        return ""
    folded_chars: list[str] = []
    for char in cleaned:
        char = _HOMOGLYPHS.get(char, char)
        # Hiragana -> katakana; student names are katakana, so a hiragana
        # glyph is always an OCR artefact.
        if "ぁ" <= char <= "ゖ":
            char = chr(ord(char) + 0x60)
        # Strip dakuten / handakuten via canonical decomposition.
        decomposed = unicodedata.normalize("NFD", char)
        char = "".join(c for c in decomposed if not unicodedata.combining(c))
        folded_chars.append(_SMALL_KANA.get(char, char))
    folded = unicodedata.normalize("NFKC", "".join(folded_chars))
    return _NON_WORD_RE.sub("", folded).casefold()


def find_fold_collisions(candidates: list[str]) -> dict[str, list[str]]:
    """Candidate names that share a fold key, so folding cannot separate them.

    An empty result means :func:`fold_key` is lossless over this roster.
    """
    grouped: dict[str, list[str]] = {}
    for candidate in candidates:
        grouped.setdefault(fold_key(candidate), []).append(candidate)
    return {key: names for key, names in grouped.items() if len(names) > 1}


__all__ = [
    "find_fold_collisions",
    "fold_key",
    "is_structurally_complete",
    "normalize_display",
    "strip_ui_chrome",
]
