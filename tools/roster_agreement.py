"""Score roster signals against each other over an analysis corpus.

Membership in the student roster is only an upper bound on correctness -- a
reading can name a real student and still name the wrong one. Independent
signals agreeing is stronger evidence, because an OCR misread and an ArcFace
misrecognition have no mechanism that would make them fail identically.

This harness is deliberately generic over the set of signals. Each provider
takes one team segment and returns the set of student ids (schaledb numeric
``Id``, as a string) it believes were on that team, or ``None`` if it has no
opinion. Adding a signal means appending to ``PROVIDERS``; nothing else changes.

Read-only. Every input already exists in the analysis artifacts, so no
re-decoding or model inference happens here.

    uv run python tools/roster_agreement.py --join student_join.json \
        --corpus "outputs/youtube/S87/analysis/*.duckdb"
"""

from __future__ import annotations

import argparse
import glob
import json
import re
import statistics
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

import duckdb

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from kronos_analyzer.name_normalization import fold_key  # noqa: E402

_TRAILING_VARIANT = re.compile(r"_\d+$")


@dataclass(frozen=True)
class Segment:
    """One team segment plus the raw evidence any provider might need."""

    source: str
    attempt_index: int
    team_index: int
    start_frame: int
    end_frame: int
    roster_json: str | None
    card_counts: Counter[str]          # portrait id -> detections in range
    slot_readings: dict[int, Counter[str]]  # slot -> raw reading -> frames


@dataclass
class Join:
    """schaledb-derived lookups shared by every provider."""

    sid_by_portrait: dict[str, str]
    sid_by_folded_name: dict[str, str]
    name_by_sid: dict[str, str]
    variant_fallbacks: Counter[str]

    def sid_for_portrait(self, portrait: str) -> tuple[str, bool] | None:
        """Resolve a portrait to a student id, plus whether a fallback was used.

        Alternate-form portraits ('..._01') are absent from the costume index,
        so we fall back to the base id. Collapsing a trailing _<digits> is NOT
        universally correct, so callers must report reliance on it -- but only
        for portraits that actually make it into a roster. Counting every
        *lookup* here overstates the reliance by an order of magnitude, since
        most such detections are later dropped by the frequency floor.
        """
        sid = self.sid_by_portrait.get(portrait)
        if sid is not None:
            return sid, False
        base = _TRAILING_VARIANT.sub("", portrait)
        if base != portrait:
            sid = self.sid_by_portrait.get(base)
            if sid is not None:
                return sid, True
        return None

    def note_fallback(self, portrait: str) -> None:
        self.variant_fallbacks[portrait] += 1

    def sid_for_reading(self, reading: str) -> str | None:
        return self.sid_by_folded_name.get(fold_key(reading))


def load_join(path: Path) -> Join:
    table = json.loads(path.read_text(encoding="utf-8"))
    sid_by_portrait: dict[str, str] = {}
    sid_by_folded: dict[str, str] = {}
    name_by_sid: dict[str, str] = {}
    for sid, row in table.items():
        sid_by_portrait.setdefault(row["portrait"], sid)
        sid_by_folded.setdefault(fold_key(row["name"]), sid)
        name_by_sid[sid] = row["name"]
    return Join(sid_by_portrait, sid_by_folded, name_by_sid, Counter())


# --------------------------------------------------------------------------
# signal providers
# --------------------------------------------------------------------------

def cards_signal(segment: Segment, join: Join, *, floor: float) -> set[str] | None:
    """Students whose EX skill cards were recognised during the segment.

    High precision, incomplete recall: a student whose cards were rarely used
    falls under the frequency floor, so this set can be a strict subset of the
    real team. It is never a candidate *set* -- only positive evidence.

    ``segment.card_counts`` is already margin-filtered by :func:`read_segments`.
    The frequency floor alone is *not* sufficient: CH0230 recognitions average
    0.49 similarity / 0.09 margin and scatter across 130 of 147 videos at
    0.2-0.6% each, which a share-of-segment threshold happily admits. Confidence
    is the discriminator; frequency only removes the residual flicker.
    """
    if not segment.card_counts:
        return None
    by_sid: Counter[str] = Counter()
    fallback_portraits: dict[str, set[str]] = defaultdict(set)
    for portrait, count in segment.card_counts.items():
        resolved = join.sid_for_portrait(portrait)
        if resolved is None:
            continue
        sid, used_fallback = resolved
        by_sid[sid] += count
        if used_fallback:
            fallback_portraits[sid].add(portrait)
    if not by_sid:
        return None
    total = sum(by_sid.values())
    admitted = {sid for sid, count in by_sid.items() if count / total >= floor}
    for sid in admitted:
        for portrait in fallback_portraits.get(sid, ()):
            join.note_fallback(portrait)
    return admitted


def character_select_signal(segment: Segment, join: Join) -> set[str] | None:
    """Students read off the formation screen.

    Per slot: cluster readings by fold key, prefer a cluster that resolves to a
    real student, and use frequency only to break ties among equally-valid
    clusters. A frequent reading that is not a student loses to a rare one that
    is -- majority-over-raw-text is what makes the current pipeline wrong.
    """
    if not segment.slot_readings:
        return None
    resolved: set[str] = set()
    for readings in segment.slot_readings.values():
        clusters: dict[str, int] = defaultdict(int)
        for reading, count in readings.items():
            clusters[fold_key(reading)] += count
        best = max(
            clusters,
            key=lambda key: (key in join.sid_by_folded_name, clusters[key], key),
        )
        sid = join.sid_by_folded_name.get(best)
        if sid is not None:
            resolved.add(sid)
    return resolved or None


PROVIDERS: dict[str, Callable[[Segment, Join], set[str] | None]] = {}


def register_providers(*, card_floor: float) -> None:
    PROVIDERS.clear()
    PROVIDERS["cards"] = lambda seg, join: cards_signal(seg, join, floor=card_floor)
    PROVIDERS["character_select"] = character_select_signal
    # Register additional signals here; the scoring below is arity-agnostic.


# --------------------------------------------------------------------------
# corpus reading
# --------------------------------------------------------------------------

def _episodes(frames: list[int]) -> list[list[int]]:
    if not frames:
        return []
    gaps = [b - a for a, b in zip(frames, frames[1:])]
    modal = statistics.median(gaps) if gaps else 1
    limit = max(modal * 5, modal + 2)
    grouped, current = [], [frames[0]]
    for previous, following in zip(frames, frames[1:]):
        if following - previous > limit:
            grouped.append(current)
            current = []
        current.append(following)
    grouped.append(current)
    return grouped


def read_segments(path: str, *, card_margin: float = 0.0) -> Iterable[Segment]:
    try:
        con = duckdb.connect(path, read_only=True)
    except Exception:
        return
    try:
        tables = {r[0] for r in con.execute(
            "select table_name from information_schema.tables").fetchall()}
        if "raid_team_segments" not in tables:
            return
        has_cards = "skill_detections" in tables

        payloads: dict[int, dict] = {}
        for frame_index, raw in con.execute(
            "select frame_index, scene_payload_json from frame_events "
            "where scene = 'character_select' and scene_payload_json is not null "
            "order by frame_index").fetchall():
            try:
                payloads[int(frame_index)] = json.loads(raw)
            except Exception:
                continue

        # Roster frames belong to the team that starts after them, so keep the
        # last contiguous episode preceding each segment rather than pooling
        # every formation visit into one vote.
        episode_bounds = [(ep[0], ep[-1]) for ep in _episodes(sorted(payloads))]

        for row in con.execute(
            "select attempt_index, team_index, started_frame_index, "
            "ended_frame_index, roster_json from raid_team_segments "
            "order by attempt_index, team_index").fetchall():
            attempt, team, start, end, roster_json = row
            cards: Counter[str] = Counter()
            if has_cards:
                for portrait, count in con.execute(
                    "select character_id, count(*) from skill_detections "
                    "where frame_index between ? and ? "
                    "  and character_id is not null "
                    "  and coalesce(empty_flag, false) = false "
                    "  and coalesce(similarity_margin, 0) >= ? "
                    "group by character_id", [start, end, card_margin]).fetchall():
                    cards[portrait] = int(count)

            chosen = [b for b in episode_bounds if b[1] <= start]
            slot_readings: dict[int, Counter[str]] = defaultdict(Counter)
            if chosen:
                first, last = chosen[-1]
                for frame_index in range(first, last + 1):
                    payload = payloads.get(frame_index)
                    if not payload:
                        continue
                    for student in (payload.get("students") or []):
                        raw_name = (student.get("raw_name") or "").strip()
                        if raw_name:
                            slot_readings[student.get("slot_index")][raw_name] += 1

            yield Segment(
                source=Path(path).name,
                attempt_index=int(attempt),
                team_index=int(team),
                start_frame=int(start),
                end_frame=int(end),
                roster_json=roster_json,
                card_counts=cards,
                slot_readings=dict(slot_readings),
            )
    finally:
        con.close()


# --------------------------------------------------------------------------
# scoring
# --------------------------------------------------------------------------

def classify(claims: dict[str, set[str]]) -> str:
    present = {name: sids for name, sids in claims.items() if sids}
    if not present:
        return "no_signal"
    if len(present) == 1:
        return f"only_{next(iter(present))}"
    sets = list(present.values())
    intersection = set.intersection(*sets)
    union = set.union(*sets)
    if not intersection:
        return "disjoint"
    if all(s == union for s in sets):
        return "exact_agreement"
    if any(s < union for s in sets) and intersection == min(sets, key=len):
        return "subset_agreement"
    return "partial_conflict"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--join", type=Path, required=True,
                        help="sid -> {name, portrait} table")
    parser.add_argument("--corpus", required=True,
                        help="glob of analysis .duckdb artifacts")
    parser.add_argument("--card-floor", type=float, default=0.02,
                        help="min share of segment detections for a card id")
    parser.add_argument("--card-margin", type=float, default=0.0,
                        help="min ArcFace similarity_margin per detection; the "
                             "primary confidence gate (frequency is secondary)")
    parser.add_argument("--examples", type=int, default=10)
    args = parser.parse_args(argv)

    join = load_join(args.join)
    register_providers(card_floor=args.card_floor)

    statuses: Counter[str] = Counter()
    jaccards: list[float] = []
    sizes: Counter[tuple[int, int]] = Counter()
    conflict_examples: list[str] = []

    for path in sorted(glob.glob(args.corpus)):
        for segment in read_segments(path, card_margin=args.card_margin):
            claims = {
                name: (provider(segment, join) or set())
                for name, provider in PROVIDERS.items()
            }
            status = classify(claims)
            statuses[status] += 1

            cards = claims.get("cards", set())
            selects = claims.get("character_select", set())
            if cards and selects:
                jaccards.append(len(cards & selects) / len(cards | selects))
                sizes[(len(cards), len(selects))] += 1
                if status in {"disjoint", "partial_conflict"} and \
                        len(conflict_examples) < args.examples:
                    only_cards = sorted(join.name_by_sid.get(s, s)
                                        for s in cards - selects)
                    only_select = sorted(join.name_by_sid.get(s, s)
                                         for s in selects - cards)
                    conflict_examples.append(
                        f"  {segment.source} a{segment.attempt_index}"
                        f"t{segment.team_index}  [{status}]\n"
                        f"      cards only : {only_cards}\n"
                        f"      select only: {only_select}")

    total = sum(statuses.values())
    print(f"team segments scored : {total}")
    print(f"signals              : {', '.join(PROVIDERS)}\n")
    for status, count in statuses.most_common():
        print(f"  {status:22s} {count:>5} ({100 * count / max(1, total):5.1f}%)")

    if jaccards:
        both = len(jaccards)
        exact = sum(1 for j in jaccards if j == 1.0)
        print(f"\nsegments with both signals: {both}")
        print(f"  identical rosters       : {exact} "
              f"({100 * exact / both:5.1f}%)")
        print(f"  mean jaccard            : {statistics.mean(jaccards):.3f}")
        print(f"  median jaccard          : {statistics.median(jaccards):.3f}")
        print("\n  (cards, select) size pairs, most common:")
        for (a, b), count in sizes.most_common(8):
            flag = "" if a == b else "   <- size mismatch"
            print(f"    cards={a} select={b}  {count}{flag}")

    if join.variant_fallbacks:
        print(f"\nportraits resolved via trailing-_N fallback "
              f"({len(join.variant_fallbacks)} distinct) -- verify each:")
        for portrait, count in join.variant_fallbacks.most_common(10):
            print(f"    {portrait}  ({count} segments)")

    if conflict_examples:
        print("\nconflicts:")
        for example in conflict_examples:
            print(example)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
