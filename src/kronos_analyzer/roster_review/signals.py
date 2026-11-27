"""Pluggable roster signals.

A signal is a ``name``, a ``scope`` and a function from evidence to a claim.
Adding a fifth signal is one :func:`register` call -- ingest, storage and the
review page are all arity-agnostic, and none of them names a specific signal.

Scope is load-bearing rather than cosmetic. A ``segment`` signal asserts *this
team was on the field for these frames*. A ``video`` signal only narrows the
candidate pool for the whole video; treating a thumbnail as a segment roster
would invent agreement that the evidence never supported.

Returning ``None`` means *no opinion* and is not the same as returning an empty
claim, which means *looked, found nobody*. Both are recorded, because a
deviation report has to distinguish a signal that was silent from a signal that
was wrong.
"""

from __future__ import annotations

import json
import sqlite3
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Literal

from ..name_normalization import fold_key
from ..thumbnail_analysis import ThumbnailAnalysisTeam
from ..thumbnail_analysis_store import (
    load_thumbnail_analysis,
    load_thumbnail_team_assignments,
)
from .evidence import SegmentEvidence, VideoEvidence
from .join import StudentJoin

Scope = Literal["segment", "video"]

DEFAULT_CARD_FLOOR = 0.02


@dataclass(frozen=True, slots=True)
class ClaimMember:
    sid: str
    rank: int
    confidence: float | None
    evidence: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Claim:
    members: tuple[ClaimMember, ...]
    evidence: dict[str, Any] = field(default_factory=dict)

    @property
    def sids(self) -> set[str]:
        return {member.sid for member in self.members}


@dataclass(frozen=True, slots=True)
class SignalContext:
    join: StudentJoin
    video: VideoEvidence
    segment: SegmentEvidence | None
    sources: "ExternalSources"
    card_floor: float = DEFAULT_CARD_FLOOR


@dataclass(frozen=True, slots=True)
class SignalProvider:
    """``scope`` is the declared, usual scope; it is documentation, not control.

    Ingest offers every provider both a per-segment and a per-video invocation
    and stores whichever produced a claim, so a signal whose scope depends on
    the video (``description``) needs no special case and no third scope value.
    """

    name: str
    scope: Scope
    fn: Callable[[SignalContext], Claim | None]
    description: str = ""


REGISTRY: dict[str, SignalProvider] = {}


def register(provider: SignalProvider) -> SignalProvider:
    REGISTRY[provider.name] = provider
    return provider


# ---------------------------------------------------------------------------
# external artifact access
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class ExternalSources:
    """Artifacts produced outside L1 that signals read.

    Only the description store lives here now. Thumbnail evidence used to be a
    sibling -- a ``--thumbnail-dir`` of per-video ``result.json`` debug dumps --
    and is not, because ``analyze-thumbnail`` writes it into the L1 artifact
    itself; see :func:`thumbnail_signal`.

    ``description_db`` is optional: a corpus can be ingested without it, and the
    signal then abstains rather than silently claiming nothing.
    """

    description_db: Path | None = None
    _description_cache: dict[str, list[dict[str, Any]]] | None = field(
        default=None, repr=False)
    # Read-through cache, not an external source: ingest invokes every provider
    # once per video plus once per segment, and reopening the L1 artifact ~360
    # extra times to re-read the same thumbnail rows is pure waste. Lifetime is
    # the ingest run, so it cannot go stale against a re-analysis.
    _thumbnail_cache: dict[str, "ThumbnailReading | None"] = field(
        default_factory=dict, repr=False)
    # Same reason: the description -> segment match is one decision per video,
    # and every segment invocation needs it.
    _description_match_cache: dict[str, "DescriptionMatch"] = field(
        default_factory=dict, repr=False)

    def description_match(self, video: VideoEvidence, teams: list[dict[str, Any]],
                          join: StudentJoin) -> "DescriptionMatch":
        """This video's description teams matched onto its segments by roster."""
        if video.video_id not in self._description_match_cache:
            self._description_match_cache[video.video_id] = _match_description(video, teams, join)
        return self._description_match_cache[video.video_id]

    def description_teams(self, video_id: str) -> list[dict[str, Any]] | None:
        """Latest terminal parse for a video, as ``[{header, members: [...]}]``."""
        if self.description_db is None:
            return None
        if self._description_cache is None:
            self._description_cache = _load_description_teams(self.description_db)
        return self._description_cache.get(video_id)

    def thumbnail(self, video: VideoEvidence) -> "ThumbnailReading | None":
        """This video's L1 thumbnail evidence, translated onto segment keys."""
        if video.video_id not in self._thumbnail_cache:
            self._thumbnail_cache[video.video_id] = _read_thumbnail(video)
        return self._thumbnail_cache[video.video_id]


# ---------------------------------------------------------------------------
# thumbnail evidence: L1 ordinals -> stable frame-bounds segment keys
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ThumbnailReading:
    """One video's L1 thumbnail evidence, translated onto review's segment keys.

    ``by_segment`` is keyed by ``(video_id, start_frame, end_frame)`` because
    that is the only key L2 trusts. ``problems`` records every assignment that
    could not be translated; it is deliberately *not* empty-by-omission, since a
    silently dropped assignment and a correctly absent one look identical
    downstream otherwise.
    """

    analysis_id: str
    association_status: str
    teams: tuple[ThumbnailAnalysisTeam, ...]
    by_segment: dict[tuple[str, int, int], ThumbnailAnalysisTeam]
    problems: tuple[dict[str, Any], ...]
    # L1's per-segment association decision (overlap, margin, reason, order
    # flag), keyed by L1's ``(attempt_index, team_index_in_attempt)``. Read,
    # never recomputed here.
    decisions: dict[tuple[int, int], dict[str, Any]] = field(default_factory=dict)
    # L1 found the order teams were played in differs from the thumbnail's
    # reading order (row, then column) somewhere in this video.
    order_mismatch: bool = False


def _translate_assignments(
    video: VideoEvidence,
    assignments: dict[tuple[int, int], ThumbnailAnalysisTeam],
) -> tuple[dict[tuple[str, int, int], ThumbnailAnalysisTeam], tuple[dict[str, Any], ...]]:
    """Map L1's ``(attempt_index, team_index)`` assignments onto frame bounds.

    L1 keys assignments on ordinals derived from ``raid_team_segments``; L2 keys
    on frame bounds precisely because those ordinals move whenever segmentation
    is re-derived (see :mod:`.reattach`). The two are only interchangeable while
    the artifact the assignment was written against is the artifact being read,
    so the translation is a lookup that must *find* its segment -- never a
    positional zip, which would silently re-point a whole video's thumbnails one
    team to the left after a re-analysis.

    Mirrors reattach's contract: a confident match or a flag, never a guess.
    """
    by_ordinal: dict[tuple[int, int], list[SegmentEvidence]] = defaultdict(list)
    for segment in video.segments:
        by_ordinal[(segment.attempt_seen, segment.team_seen)].append(segment)

    translated: dict[tuple[str, int, int], ThumbnailAnalysisTeam] = {}
    problems: list[dict[str, Any]] = []
    for (attempt, team_in_attempt), team in sorted(assignments.items()):
        candidates = by_ordinal.get((attempt, team_in_attempt), [])
        if not candidates:
            # The artifact was re-segmented after `analyze-thumbnail` ran, so the
            # assignment names a team that no longer exists. Abstaining loses one
            # segment's thumbnail; guessing would attach the wrong roster.
            problems.append({
                "reason": "no_segment_with_ordinal",
                "attempt_index": attempt,
                "team_index_in_attempt": team_in_attempt,
                "thumbnail_team_index": team.team_index,
            })
            continue
        if len(candidates) > 1:
            problems.append({
                "reason": "ordinal_matches_multiple_segments",
                "attempt_index": attempt,
                "team_index_in_attempt": team_in_attempt,
                "thumbnail_team_index": team.team_index,
                "segments": [[s.start_frame, s.end_frame] for s in candidates],
            })
            continue
        translated[candidates[0].key] = team
    return translated, tuple(problems)


def _read_thumbnail(video: VideoEvidence) -> ThumbnailReading | None:
    """Load and translate one video's thumbnail evidence, or ``None`` if absent."""
    if not video.artifact_path:
        return None
    summary = load_thumbnail_analysis(video.artifact_path)
    if summary is None:
        return None
    by_segment, problems = _translate_assignments(
        video, load_thumbnail_team_assignments(video.artifact_path))
    return ThumbnailReading(
        analysis_id=summary.analysis_id,
        association_status=summary.association_status,
        teams=summary.teams,
        by_segment=by_segment,
        problems=problems,
        decisions={
            (int(decision["attempt_index"]), int(decision["team_index_in_attempt"])): decision
            for decision in summary.association.get("segments", ())
            if isinstance(decision, dict) and "attempt_index" in decision
        },
        order_mismatch=bool(summary.association.get("order_mismatch")),
    )


def _thumbnail_members(
    teams: Iterable[ThumbnailAnalysisTeam],
    join: StudentJoin,
) -> tuple[list[ClaimMember], list[dict[str, Any]]]:
    """Recognised, identity-resolved slots as claim members, first sighting wins.

    A slot is a member only when L1 both recognised a portrait *and* resolved it
    to a numeric student id. ``unresolved``/``missing`` slots are reported rather
    than dropped: they are why a team is ``partial``, and a reviewer looking at a
    four-member thumbnail claim needs to see that two slots failed, not infer it.
    """
    members: list[ClaimMember] = []
    unresolved: list[dict[str, Any]] = []
    seen: set[str] = set()
    for team in teams:
        for slot in team.slots:
            sid = str(slot.student_id) if slot.student_id is not None else None
            if slot.state != "recognized" or sid is None or sid not in join.students:
                if slot.state != "empty":
                    unresolved.append({
                        "team_index": team.team_index,
                        "slot_index": slot.slot_index,
                        "state": slot.state,
                        "character_id": slot.character_id,
                        "identity_resolution_status": slot.identity_resolution_status,
                        "rejection_reason": slot.rejection_reason,
                    })
                continue
            if sid in seen:
                continue
            seen.add(sid)
            members.append(ClaimMember(
                sid=sid,
                # Slot order within the team, 1-based to match the other
                # signals' ranks. L1's raw 0-based index travels in evidence.
                rank=slot.slot_index + 1,
                confidence=slot.similarity,
                evidence={
                    "team_index": team.team_index,
                    "row_index": team.row_index,
                    "column_index": team.column_index,
                    "slot_index": slot.slot_index,
                    "character_id": slot.character_id,
                    "identity_resolution_method": slot.identity_resolution_method,
                    "similarity": slot.similarity,
                    "similarity_margin": slot.similarity_margin,
                    "yolo_confidence": slot.yolo_confidence,
                    "star_value": slot.star_value,
                    "star_color": slot.star_color,
                    "star_confidence": slot.star_confidence,
                },
            ))
    return members, unresolved


def _load_description_teams(path: Path) -> dict[str, list[dict[str, Any]]]:
    if not path.is_file():
        return {}
    connection = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    try:
        # One parse per video: the newest row wins, matching the store's own
        # ``existing_terminal_parse`` ordering.
        parses = {
            str(row["video_id"]): int(row["id"])
            for row in connection.execute(
                "SELECT video_id, MAX(id) AS id FROM description_parses "
                "WHERE error IS NULL GROUP BY video_id")
        }
        teams_by_parse: dict[int, dict[int, dict[str, Any]]] = defaultdict(dict)
        for row in connection.execute(
            "SELECT id, parse_id, team_index, header FROM description_teams "
            "ORDER BY parse_id, team_index"):
            teams_by_parse[int(row["parse_id"])][int(row["id"])] = {
                "team_index": int(row["team_index"]),
                "header": row["header"],
                "members": [],
            }
        members_by_team: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for row in connection.execute(
            "SELECT team_id, slot_index, student_id, student_en_name, "
            "student_jp_name, level, star, weapon_star, explicit_slot, raw_line "
            "FROM description_team_members ORDER BY team_id, slot_index"):
            members_by_team[int(row["team_id"])].append(dict(row))

        result: dict[str, list[dict[str, Any]]] = {}
        for video_id, parse_id in parses.items():
            teams = []
            for team_id, team in sorted(
                    teams_by_parse.get(parse_id, {}).items(),
                    key=lambda item: item[1]["team_index"]):
                team = dict(team)
                team["members"] = members_by_team.get(team_id, [])
                teams.append(team)
            result[video_id] = teams
        return result
    finally:
        connection.close()


# ---------------------------------------------------------------------------
# signals
# ---------------------------------------------------------------------------


def cards_signal(context: SignalContext) -> Claim | None:
    """Students whose EX skill cards were recognised during the segment.

    High precision, incomplete recall -- a student whose cards were rarely used
    falls under the frequency floor, so this is positive evidence only and never
    a candidate set. It cannot be read as "the team was exactly these".
    """
    segment = context.segment
    if segment is None or not segment.card_counts:
        return None

    by_sid: Counter[str] = Counter()
    portraits: dict[str, set[str]] = defaultdict(set)
    sources: dict[str, set[str]] = defaultdict(set)
    similarity: dict[str, float] = {}
    unresolved: list[str] = []
    for portrait, count in segment.card_counts.items():
        resolution = context.join.sid_for_portrait(portrait)
        if resolution is None:
            unresolved.append(portrait)
            continue
        by_sid[resolution.sid] += count
        portraits[resolution.sid].add(portrait)
        sources[resolution.sid].add(resolution.source)
        similarity[resolution.sid] = max(
            similarity.get(resolution.sid, 0.0),
            segment.card_confidence.get(portrait, 0.0),
        )
    if not by_sid:
        return None

    total = sum(by_sid.values())
    members: list[ClaimMember] = []
    # Ties broken by sid: `card_counts` comes from an unordered GROUP BY, so
    # `most_common()` alone ranked equal counts differently on every ingest.
    ranked = sorted(by_sid.items(), key=lambda item: (-item[1], item[0]))
    for rank, (sid, count) in enumerate(ranked, start=1):
        share = count / total
        if share < context.card_floor:
            continue
        members.append(ClaimMember(
            sid=sid,
            rank=rank,
            confidence=similarity.get(sid),
            evidence={
                "detections": count,
                "share": round(share, 4),
                "portraits": sorted(portraits[sid]),
                "join_sources": sorted(sources[sid]),
            },
        ))
    return Claim(
        members=tuple(members),
        evidence={
            "detection_total": total,
            "floor": context.card_floor,
            "distinct_portraits": len(segment.card_counts),
            "unresolved_portraits": sorted(unresolved),
            "dropped_below_floor": len(by_sid) - len(members),
        },
    )


def character_select_signal(context: SignalContext) -> Claim | None:
    """Students read off the formation screen preceding the segment.

    Per slot the readings are clustered by :func:`fold_key`, a cluster that
    names a real student is preferred, and frequency only breaks ties between
    equally-valid clusters. Plain majority-over-raw-text is the current defect:
    a frequent reading that is not a student beats a rare one that is.

    Roster membership is an upper bound on correctness, not correctness -- a
    reading can name a real student and still name the wrong one -- so every
    losing cluster and the reading/matched-name lengths are recorded for review.
    """
    segment = context.segment
    if segment is None or not segment.slot_readings:
        return None

    members: list[ClaimMember] = []
    unresolved_slots: list[dict[str, Any]] = []
    for slot in sorted(segment.slot_readings):
        readings = segment.slot_readings[slot]
        clusters: dict[str, int] = defaultdict(int)
        exemplar: dict[str, str] = {}
        for reading, count in readings.items():
            key = fold_key(reading)
            clusters[key] += count
            # Keep the longest raw spelling as the cluster's face; it is the
            # one a reviewer can most easily check against the frame.
            if key not in exemplar or len(reading) > len(exemplar[key]):
                exemplar[key] = reading
        total = sum(clusters.values())
        ranked = sorted(
            clusters,
            key=lambda key: (context.join.knows_reading(exemplar[key]), clusters[key], key),
            reverse=True,
        )
        best = ranked[0]
        resolution = context.join.sid_for_reading(exemplar[best])
        alternatives = [
            {
                "reading": exemplar[key],
                "frames": clusters[key],
                "in_roster": context.join.knows_reading(exemplar[key]),
            }
            for key in ranked[1:5]
        ]
        if resolution is None:
            unresolved_slots.append({
                "slot_index": slot,
                "reading": exemplar[best],
                "frames": clusters[best],
                "frames_total": total,
                "alternatives": alternatives,
            })
            continue
        # A reading that names two students -- ホシノ（臨戦）is both Armed Tank
        # and Armed Dealer -- is correct but insufficient. Publishing one of
        # them would be a silent coin flip, so every candidate is emitted,
        # sharing the slot's rank. Two members at one rank IS the ambiguity:
        # it reads as a superset downstream rather than as a wrong answer, and
        # the portrait-based signals are what settle it.
        for candidate in resolution.sids:
            members.append(ClaimMember(
                sid=candidate,
                rank=slot,
                confidence=clusters[best] / total if total else None,
                evidence={
                    "slot_index": slot,
                    "reading": resolution.reading,
                    "matched_name": resolution.matched_name,
                    "ambiguous": resolution.ambiguous,
                    "ambiguous_with": [
                        other for other in resolution.sids if other != candidate
                    ],
                    # Short roster entries act as attractors: a two-character
                    # name absorbs a long garbage reading. Keeping both lengths
                    # is what makes that measurable later.
                    "reading_length": resolution.reading_length,
                    "matched_length": resolution.matched_length,
                    "frames": clusters[best],
                    "frames_total": total,
                    # Share of the formation episode on which this slot existed
                    # at all. Well under 1.0 marks a probable artefact slot.
                    "slot_frame_share": round(
                        total / segment.select_frame_count, 3
                    ) if segment.select_frame_count else None,
                    "cluster_count": len(clusters),
                    "won_on_roster_membership": (
                        len(ranked) > 1 and clusters[ranked[1]] >= clusters[best]
                    ),
                    "alternatives": alternatives,
                },
            ))
    return Claim(
        members=tuple(members),
        evidence={
            "episode_frames": list(segment.select_episode or ()),
            "episode_ms": list(segment.select_episode_ms or ()),
            "episode_frame_count": segment.select_frame_count,
            # Deployed-run frames dropped whole because a slot showed 参加不可.
            "ineligible_frame_count": segment.ineligible_select_frames,
            # Episode frames outside the last continuous run of the deployed
            # 部隊 tab (other squads browsed, roster before an edit).
            "outside_run_frame_count": segment.outside_run_select_frames,
            "deployed_squad": segment.deployed_squad,
            # The game cannot deploy a squad holding a used student: badges
            # inside the tab-selected run mean a tab or badge misread.
            "badge_in_deployed_run": (
                segment.deployed_squad is not None and segment.ineligible_select_frames > 0
            ),
            "slots_seen": len(segment.slot_readings),
            "slots_unresolved": unresolved_slots,
        },
    )


@dataclass(frozen=True, slots=True)
class DescriptionMatch:
    """Description teams matched onto segments, keyed by segment frame bounds.

    ``by_segment`` maps a segment key to ``(team position, decision)``, where
    the decision is :class:`~kronos_analyzer.roster_matching.SegmentDecision`.
    """

    by_segment: dict[tuple[str, int, int], tuple[int, Any]]
    order_mismatch: bool
    decisions: tuple[Any, ...] = ()


def _match_description(video: VideoEvidence, teams: list[dict[str, Any]],
                       join: StudentJoin) -> DescriptionMatch:
    """Give each segment the description team closest to its observed roster.

    The same rule L1 uses for the thumbnail (:mod:`..roster_matching`): per
    segment, abstaining when the overlap is weak or a second team comes close.
    The author's listing order is only compared, never trusted.
    """
    from ..roster_matching import match_teams_to_segments, segment_rosters

    team_students = {
        index: frozenset(str(member["student_id"]) for member in team["members"]
                         if member.get("student_id") is not None
                         and str(member["student_id"]) in join.students)
        for index, team in enumerate(teams)
    }
    rosters = segment_rosters(video, join=join)
    result = match_teams_to_segments(team_students, [roster.students for roster in rosters])
    by_segment = {
        video.segments[decision.segment].key: (decision.team, decision)
        for decision in result.segments if decision.team is not None
    }
    return DescriptionMatch(by_segment=by_segment, order_mismatch=result.order_mismatch,
                            decisions=result.segments)


def description_signal(context: SignalContext) -> Claim | None:
    """Team compositions the uploader wrote in the video description.

    The whole parse is always recorded once for the video, as a candidate pool.
    A segment additionally gets the one team whose students best match what L1
    observed for it (``roster_overlap``, the same rule as the thumbnail), so
    the author's listing order and team count do not matter, and one team may
    cover several segments. Where the played order differs from the listed
    order, the segment claim says so (``order_mismatch``); that is information
    for review, not a reason to doubt the match.
    """
    teams = context.sources.description_teams(context.video.video_id)
    if not teams:
        return None

    match = context.sources.description_match(context.video, teams, context.join)
    alignment: dict[str, Any]
    if context.segment is not None:
        hit = match.by_segment.get(context.segment.key)
        if hit is None:
            return None
        index, decision = hit
        selected = [teams[index]]
        basis = "roster_overlap"
        alignment = {
            "description_team_index": index,
            "alignment_overlap": decision.overlap,
            "alignment_margin": decision.margin,
            "reading_rank": decision.reading_rank,
            "play_rank": decision.play_rank,
            "order_mismatch": decision.order_mismatch,
        }
    else:
        selected = teams
        basis = "video"
        alignment = {
            "segments_assigned": len(match.by_segment),
            "order_mismatch": match.order_mismatch,
            "segment_reasons": [decision.reason for decision in match.decisions],
        }

    members: list[ClaimMember] = []
    seen: set[str] = set()
    unresolved: list[dict[str, Any]] = []
    for team in selected:
        for member in team["members"]:
            raw_sid = member.get("student_id")
            sid = str(raw_sid) if raw_sid is not None else None
            if sid is None or sid not in context.join.students:
                unresolved.append({
                    "student": member.get("student_en_name"),
                    "student_id": member.get("student_id"),
                    "header": team["header"],
                })
                continue
            if sid in seen:
                continue
            seen.add(sid)
            members.append(ClaimMember(
                sid=sid,
                rank=int(member.get("slot_index") or len(members) + 1),
                confidence=None,
                evidence={
                    "header": team["header"],
                    "slot_index": member.get("slot_index"),
                    "explicit_slot": bool(member.get("explicit_slot")),
                    "student_en_name": member.get("student_en_name"),
                    "student_jp_name": member.get("student_jp_name"),
                    "level": member.get("level"),
                    "star": member.get("star"),
                    # The unique-weapon star; the blue half of the badge. Without
                    # it `star` alone cannot say which colour it is.
                    "weapon_star": member.get("weapon_star"),
                    "raw_line": member.get("raw_line"),
                },
            ))
    return Claim(
        members=tuple(members),
        evidence={
            "alignment": basis,
            "parsed_team_count": len(teams),
            "segment_count": len(context.video.segments),
            "headers": [team["header"] for team in selected],
            "unresolved_members": unresolved,
            **alignment,
        },
    )


def l1_roster_signal(context: SignalContext) -> Claim | None:
    """The roster the current pipeline already wrote into L1.

    Registered because it is the claim under review: deviations of this signal
    from human truth are exactly the training and evaluation signal the tool
    exists to produce. It is also the proof that adding a signal is one
    :func:`register` call.
    """
    segment = context.segment
    if segment is None or not segment.roster_json:
        return None
    try:
        roster = json.loads(segment.roster_json)
    except Exception:  # noqa: BLE001 - malformed L1 payload is an abstention
        return None
    if not isinstance(roster, list):
        return None

    members: list[ClaimMember] = []
    seen: set[str] = set()
    unresolved: list[dict[str, Any]] = []
    for entry in roster:
        if not isinstance(entry, dict):
            continue
        name = str(entry.get("name") or entry.get("raw_name") or "").strip()
        resolution = context.join.sid_for_reading(name) if name else None
        if resolution is None:
            unresolved.append({
                "slot_index": entry.get("slot_index"),
                "name": name,
                "raw_name": entry.get("raw_name"),
            })
            continue
        # Same ambiguity as character_select, and for the same reason: this
        # roster was itself resolved from text, so a name shared by two units
        # names both. Emit every candidate at the slot's rank rather than
        # picking one; see the note in character_select_signal.
        rank = int(entry.get("slot_index") or len(members) + 1)
        for candidate in resolution.sids:
            if candidate in seen:
                continue
            seen.add(candidate)
            members.append(ClaimMember(
                sid=candidate,
                rank=rank,
                confidence=None,
                evidence={
                    "slot_index": entry.get("slot_index"),
                    "name": name,
                    "raw_name": entry.get("raw_name"),
                    "level": entry.get("level"),
                    "star_blue": entry.get("star_blue"),
                    "star_yellow": entry.get("star_yellow"),
                    "ambiguous": resolution.ambiguous,
                    "ambiguous_with": [
                        other for other in resolution.sids if other != candidate
                    ],
                    "reading_length": resolution.reading_length,
                    "matched_length": resolution.matched_length,
                },
            ))
    return Claim(
        members=tuple(members),
        evidence={"entries": len(roster), "unresolved_members": unresolved},
    )


def thumbnail_signal(context: SignalContext) -> Claim | None:
    """Students recognised on the video thumbnail, as recorded in L1.

    The evidence and the thumbnail-team -> segment alignment are both produced
    by ``analyze-thumbnail`` and stored in the L1 artifact. This provider only
    reads and translates; it deliberately computes no alignment of its own, so
    there is exactly one place in the codebase that decides which thumbnail team
    belongs to which segment, and it is the place that can see the thumbnail.

    L1's rule is ``roster_overlap``: each segment takes the thumbnail team that
    shares the most students with its L1-observed roster (skill cards plus
    character select), abstaining when that overlap is weak or a second team
    comes within a margin. One team may cover several segments (a restart, or a
    team segmentation split in two). Layout and reading order play no part in
    the choice; where the played order disagrees with the thumbnail's reading
    order, L1 flags it and the flag travels here as ``order_mismatch``. There is
    no "one segment so it must be this one" shortcut -- a segment with no roster
    evidence stays unassigned.

    Scope is decided per invocation. A segment gets a claim only when L1 attached
    a team to it. The video always gets one when any team was reconstructed, as a
    *candidate pool*: it is the only signal that can name a student no
    segment-level signal saw, and that stays true when alignment fails.
    """
    reading = context.sources.thumbnail(context.video)
    if reading is None:
        return None

    if context.segment is not None:
        team = reading.by_segment.get(context.segment.key)
        if team is None:
            # No assignment, or one that failed translation. Abstain: this
            # provider's declared scope is `video`, so the abstention is not
            # recorded against the segment (it would read as six `missing`
            # rows in `deviation`), and the reason is carried on the video
            # claim below instead, which is a row that does get stored.
            return None
        members, unresolved = _thumbnail_members((team,), context.join)
        decision = reading.decisions.get(
            (context.segment.attempt_seen, context.segment.team_seen), {})
        return Claim(
            members=tuple(members),
            evidence={
                "source": "l1",
                # L1's vocabulary, not an inline name of this module's own.
                "alignment": reading.association_status,
                # How clearly L1's roster overlap chose this pairing.
                "alignment_overlap": decision.get("overlap"),
                "alignment_margin": decision.get("margin"),
                # 0-based positions among the teams L1 placed: where this team
                # sits in thumbnail reading order, and when it was first played.
                "reading_rank": decision.get("reading_rank"),
                "play_rank": decision.get("play_rank"),
                "order_mismatch": bool(decision.get("order_mismatch")),
                "analysis_id": reading.analysis_id,
                "team_index": team.team_index,
                "row_index": team.row_index,
                "column_index": team.column_index,
                "team_status": team.status,
                "attempt_seen": context.segment.attempt_seen,
                "team_seen": context.segment.team_seen,
                "thumbnail_team_count": len(reading.teams),
                "segment_count": len(context.video.segments),
                "unresolved_slots": unresolved,
            },
        )

    if not reading.teams:
        return None
    members, unresolved = _thumbnail_members(reading.teams, context.join)
    return Claim(
        members=tuple(members),
        evidence={
            "source": "l1",
            "alignment": reading.association_status,
            "analysis_id": reading.analysis_id,
            # Says plainly what this claim is and is not: a pool of students
            # seen somewhere in the video, never a roster for any one segment.
            "basis": "video_candidate_pool",
            "thumbnail_team_count": len(reading.teams),
            "segment_count": len(context.video.segments),
            "segments_assigned": len(reading.by_segment),
            "order_mismatch": reading.order_mismatch,
            "team_status": [team.status for team in reading.teams],
            # Empty unless an assignment could not be tied to a segment; see
            # `_translate_assignments`. Non-empty means L1 and L2 disagree about
            # what the segments are, which is a re-analysis, not a recognition
            # problem.
            "translation_problems": list(reading.problems),
            "unresolved_slots": unresolved,
        },
    )


def register_defaults() -> None:
    REGISTRY.clear()
    register(SignalProvider("cards", "segment", cards_signal,
                            "EX skill cards recognised during the segment"))
    register(SignalProvider("character_select", "segment", character_select_signal,
                            "formation screen OCR preceding the segment"))
    register(SignalProvider("description", "segment", description_signal,
                            "team compositions parsed from the description"))
    register(SignalProvider("l1_roster", "segment", l1_roster_signal,
                            "roster the analysis pipeline already recorded"))
    register(SignalProvider("thumbnail", "video", thumbnail_signal,
                            "students recognised on the thumbnail, aligned in L1"))


def _as_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


register_defaults()

__all__ = [
    "Claim",
    "ClaimMember",
    "ExternalSources",
    "REGISTRY",
    "SignalContext",
    "SignalProvider",
    "ThumbnailReading",
    "register",
    "register_defaults",
]
