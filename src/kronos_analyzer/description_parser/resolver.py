from dataclasses import dataclass
from difflib import SequenceMatcher

from . import extract


@dataclass(frozen=True, slots=True)
class StudentResolution:
    name: str
    known: bool
    ambiguous: bool = False


def resolve_student_span(
    span: str | None,
    student_alias_index: dict[str, str] | None,
) -> StudentResolution:
    raw = (span or "").strip()
    if not raw:
        return StudentResolution(name="", known=False)
    if not student_alias_index:
        # No catalog to resolve against: keep the raw name but never mark it known.
        return StudentResolution(name=raw, known=False)

    exact_candidates = _exact_candidates(raw, student_alias_index)
    if len(exact_candidates) == 1:
        return StudentResolution(name=next(iter(exact_candidates)), known=True)
    if len(exact_candidates) > 1:
        return StudentResolution(name=raw, known=False, ambiguous=True)

    resolved, known = extract.resolve_student_name(
        raw,
        student_alias_index,
        use_style_aliases=True,
    )
    if not known:
        return StudentResolution(name=raw, known=False)

    if _is_fuzzy_ambiguous(raw, resolved, student_alias_index):
        return StudentResolution(name=raw, known=False, ambiguous=True)

    return StudentResolution(name=resolved, known=True)


resolve_student_query = resolve_student_span


def _exact_candidates(query: str, alias_index: dict[str, str]) -> set[str]:
    key = extract.normalize_student_key(query)
    keys = extract.build_student_search_keys(key, use_style_aliases=True)
    candidates: set[str] = set()
    for search_key in keys:
        match = alias_index.get(search_key)
        if match is not None:
            candidates.add(match)
    return candidates


def _is_fuzzy_ambiguous(
    query: str,
    resolved_name: str,
    alias_index: dict[str, str],
) -> bool:
    key = extract.normalize_student_key(query)
    if len(key) < 4:
        return False

    scores: dict[str, float] = {}
    for alias_key, canonical in alias_index.items():
        if not alias_key:
            continue
        score = SequenceMatcher(a=key, b=alias_key).ratio()
        if score < 0.86:
            continue
        previous = scores.get(canonical)
        if previous is None or score > previous:
            scores[canonical] = score

    if len(scores) < 2:
        return False
    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    best_name, best_score = ranked[0]
    second_score = ranked[1][1]
    return best_name == resolved_name and (best_score - second_score) < 0.05
