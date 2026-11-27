"""Attach externally listed teams to gameplay segments by roster overlap.

Two sources list a video's teams without saying which segment each one is: the
thumbnail (L1, ``thumbnail_analysis_store``) and the uploader's description
(L2, the ``description`` signal). Neither order can be trusted -- thumbnails
run row-first on some layouts and down columns on others, authors list teams
however they like -- and either count can disagree with segmentation. So the
link is decided by *who* is on each team, never by where it is listed: each
segment takes the listed team whose students overlap most with the roster L1
observed for it (skill-card portraits plus character-select readings).

The question is asked per segment, not as a one-to-one pairing. A team that
fields twice (a restart, a retry, or one team split into two segments by bad
segmentation) is the right answer for both segments. Within one raid a student
cannot field on two teams (the 参加不可 rule), so listed teams are disjoint and
the correct team wins a segment by a wide margin. Anything less clear-cut
abstains: a best team below ``min_overlap``, or one within ``min_margin`` of the
runner-up -- which, when both are strong, usually means segmentation merged two
teams into one segment.

The listed order (thumbnail reading order, or description order) is recorded
but never used to decide. Where the order teams were played in disagrees with
it, the segments involved are flagged, because that is exactly the case an
ordinal rule gets wrong and a reviewer should know.

:func:`match_teams_to_segments` is pure. :func:`segment_rosters` turns the L1
evidence roster review already reads into per-segment student sets, and
:func:`read_segment_rosters` does the same straight from an L1 connection.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from .config import ROSTER_ASSOCIATION_CONFIG, RosterAssociationConfig

METHOD = "roster_overlap"


@dataclass(frozen=True, slots=True)
class SegmentRoster:
    """Students L1 observed for one segment, keyed by L1's segment ordinals."""

    attempt_index: int
    team_index: int
    card_students: frozenset[str]
    select_students: frozenset[str]

    @property
    def students(self) -> frozenset[str]:
        return self.card_students | self.select_students


@dataclass(frozen=True, slots=True)
class SegmentDecision:
    """Outcome for one segment, by its position in the segment list.

    ``team`` is the chosen thumbnail team index, or ``None`` when abstaining.
    ``candidates`` lists every team reaching ``min_overlap``, best first, so an
    abstention says which teams it could not choose between. ``order_mismatch``
    is set when the chosen team's thumbnail reading position differs from the
    order teams were first played in.
    """

    segment: int
    team: int | None
    overlap: int
    margin: int | None
    reason: str
    candidates: tuple[tuple[int, int], ...] = ()
    reading_rank: int | None = None
    play_rank: int | None = None
    order_mismatch: bool = False


@dataclass(frozen=True, slots=True)
class MatchResult:
    segments: tuple[SegmentDecision, ...]
    overlaps: tuple[tuple[int, ...], ...]

    @property
    def assigned(self) -> dict[int, int]:
        """Segment position -> thumbnail team index."""
        return {d.segment: d.team for d in self.segments if d.team is not None}

    @property
    def order_mismatch(self) -> bool:
        return any(d.order_mismatch for d in self.segments)


def match_teams_to_segments(
    team_students: Mapping[int, frozenset[str]],
    segment_students: Sequence[frozenset[str]],
    config: RosterAssociationConfig = ROSTER_ASSOCIATION_CONFIG,
    *,
    reading_order: Sequence[int] | None = None,
) -> MatchResult:
    """Give each segment its closest thumbnail team, abstaining where unclear.

    ``reading_order`` lists team indexes in thumbnail reading order (row, then
    column); it only feeds the order flag. Without it, ascending team index is
    taken as the reading order.
    """
    team_ids = sorted(team_students)
    overlaps = tuple(
        tuple(len(team_students[team] & students) for students in segment_students)
        for team in team_ids
    )
    decisions: list[SegmentDecision] = []
    for column, students in enumerate(segment_students):
        ranked = sorted(((overlaps[row][column], team) for row, team in enumerate(team_ids)),
                        key=lambda item: (-item[0], item[1]))
        candidates = tuple((team, score) for score, team in ranked if score >= config.min_overlap)
        best, team = ranked[0] if ranked else (0, None)
        runner_up = ranked[1][0] if len(ranked) > 1 else 0
        if not students:
            decisions.append(SegmentDecision(column, None, 0, None, "no_roster_evidence"))
        elif best < config.min_overlap:
            decisions.append(SegmentDecision(column, None, best, None, "below_min_overlap"))
        elif best - runner_up < config.min_margin:
            # Two strong candidates is a merged segment more often than a
            # recognition problem; the reason says so for review.
            reason = "multiple_teams" if len(candidates) > 1 and runner_up >= config.min_overlap else "ambiguous"
            decisions.append(SegmentDecision(column, None, best, best - runner_up, reason, candidates))
        else:
            decisions.append(SegmentDecision(column, team, best, best - runner_up, "assigned", candidates))
    return MatchResult(segments=_flag_order(decisions, reading_order or team_ids), overlaps=overlaps)


def _flag_order(decisions: list[SegmentDecision], reading_order: Sequence[int]) -> tuple[SegmentDecision, ...]:
    """Compare the order teams were first played in with thumbnail reading order.

    Both ranks are taken over the *assigned* teams only, so a team the matcher
    could not place, or one missing from the thumbnail, does not shift every
    later team out of order.
    """
    played: list[int] = []
    for decision in decisions:
        if decision.team is not None and decision.team not in played:
            played.append(decision.team)
    reading = [team for team in reading_order if team in played]
    play_rank = {team: index for index, team in enumerate(played)}
    reading_rank = {team: index for index, team in enumerate(reading)}
    flagged = []
    for decision in decisions:
        if decision.team is None:
            flagged.append(decision)
            continue
        flagged.append(SegmentDecision(
            decision.segment, decision.team, decision.overlap, decision.margin, decision.reason,
            decision.candidates, reading_rank[decision.team], play_rank[decision.team],
            reading_rank[decision.team] != play_rank[decision.team],
        ))
    return tuple(flagged)


def read_segment_rosters(
    connection: Any,
    config: RosterAssociationConfig = ROSTER_ASSOCIATION_CONFIG,
    *,
    join: Any = None,
) -> tuple[SegmentRoster, ...]:
    """Per-segment observed students from an open L1 connection, in frame order.

    Uses the same L1 evidence reader roster review does, so both layers agree
    on which formation episode and which card detections belong to a segment.
    """
    from .roster_review.evidence import read_connection

    video = read_connection(connection, "", card_margin=config.card_min_similarity_margin)
    return () if video is None else segment_rosters(video, config, join=join)


def segment_rosters(
    video: Any,
    config: RosterAssociationConfig = ROSTER_ASSOCIATION_CONFIG,
    *,
    join: Any = None,
) -> tuple[SegmentRoster, ...]:
    """Per-segment observed students from L1 evidence (``VideoEvidence``).

    Student ids come from the committed portrait/name join, which is the id
    space thumbnail slots and parsed descriptions both resolve into.

    A formation screen counts only for the first segment after it. When a later
    team's formation was never captured, the evidence reader falls back to the
    last earlier one, which names the *previous* team; counting it again would
    make that team match every following segment.
    """
    from .name_normalization import fold_key
    from .roster_review.join import load_join

    join = join if join is not None else load_join()
    rosters = []
    claimed_episodes: set[tuple[int, int]] = set()
    for segment in video.segments:
        card_counts: Counter[str] = Counter()
        for portrait, count in segment.card_counts.items():
            resolution = join.sid_for_portrait(portrait)
            if resolution is not None:
                card_counts[resolution.sid] += count
        total = sum(card_counts.values())
        cards = frozenset(sid for sid, count in card_counts.items()
                          if total and count / total >= config.card_min_share)
        selected: set[str] = set()
        episode = segment.select_episode
        if episode is not None and episode not in claimed_episodes:
            claimed_episodes.add(episode)
            for readings in segment.slot_readings.values():
                # Same preference as the character-select signal: a cluster
                # naming a real student beats a more frequent one naming nobody.
                clusters: dict[str, int] = defaultdict(int)
                exemplar: dict[str, str] = {}
                for reading, count in readings.items():
                    key = fold_key(reading)
                    clusters[key] += count
                    if key not in exemplar or len(reading) > len(exemplar[key]):
                        exemplar[key] = reading
                best = max(clusters, key=lambda key: (join.knows_reading(exemplar[key]), clusters[key], key))
                resolution = join.sid_for_reading(exemplar[best])
                if resolution is not None:
                    # A shared display name yields every candidate; at most one
                    # of them can sit on a listed team, so overlap is not inflated.
                    selected.update(resolution.sids)
        rosters.append(SegmentRoster(segment.attempt_seen, segment.team_seen, cards, frozenset(selected)))
    return tuple(rosters)


__all__ = ["METHOD", "MatchResult", "SegmentDecision", "SegmentRoster", "match_teams_to_segments",
           "read_segment_rosters", "segment_rosters"]
