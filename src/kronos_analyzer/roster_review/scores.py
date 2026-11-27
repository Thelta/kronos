"""Ranking-point evidence for the review page: title, result screens, calculation.

The release export publishes a video's score only when the full score in its
title agrees with every main-sequence result screen
(:func:`kronos_analyzer.reviewed_export._insert_release_video`), unless a
reviewer recorded a score decision. This module reproduces that comparison for
one video so the reviewer sees the disagreement before an export drops the
score, with three independent sources side by side:

* the title's full score;
* each result screen's ranking point, with the per-frame readings behind it;
* the score calculated from the first main run's battle times
  (:mod:`kronos_analyzer.raid_score`), counted only once every team in that run
  has a confirmed verdict -- an unreviewed segment may be a mis-split or a
  missing team, and either changes the summed time.

Read from the L1 artifact directly instead of re-aggregating it: aggregation
costs several seconds per video, while the result frames are one small query.
Each result screen is voted exactly as the analysis does
(:func:`kronos_analyzer.phase_normalization._vote_result_number`) over the
frames read after the team's last raid frame up to its result frame.
"""

from __future__ import annotations

import json
import sqlite3
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from ..phase_normalization import _vote_result_number
from ..raid_score import cleared_score, difficulty_for
from ..result import ResultSceneResult

# Verdicts that settle a segment as a real team. `corrected` is a confirmed team
# whose roster the reviewer fixed; the battle time does not depend on roster.
CONFIRMED_STATUSES = ("confirmed", "corrected")


@dataclass(frozen=True, slots=True)
class ResultScore:
    """One team's result screen: the voted values and every reading behind them."""

    start_frame: int
    end_frame: int
    result_frame: int
    result_ms: int | None
    outcome: str | None
    value: int | None
    # (reading, frame count), most frequent first. More than one entry means
    # the frames of this one result screen disagreed with each other.
    readings: tuple[tuple[int, int], ...]
    battle_time_ms: int | None


@dataclass(frozen=True, slots=True)
class ResultEvidence:
    results: tuple[ResultScore, ...]
    raid_boss: str | None
    timer_seconds: int | None
    boss_total_hp: int | None


@dataclass(frozen=True, slots=True)
class SegmentContext:
    """What the review store says about one segment."""

    start_frame: int
    end_frame: int
    sequence_id: str
    sequence_kind: str
    verdict: str | None


@dataclass(frozen=True, slots=True)
class CalculatedScore:
    sequence_id: str | None
    difficulty: str | None
    team_count: int
    total_battle_ms: int | None
    value: int | None
    # Why there is no value; None when there is one.
    issue: str | None


@dataclass(frozen=True, slots=True)
class ScoreComparison:
    title: str | None
    title_score: int | None
    results: tuple[ResultScore, ...]
    main_bounds: frozenset[tuple[int, int]]
    calculated: CalculatedScore

    @property
    def main_scores(self) -> list[int]:
        return sorted({result.value for result in self.results
                       if result.value is not None
                       and (result.start_frame, result.end_frame) in self.main_bounds})

    @property
    def status(self) -> str:
        """``agree``, ``conflict``, ``no_title_score`` or ``unverified``.

        Same rule as the export without a decision: a conflict publishes no
        score at all, an unverified title score (no main result read) is still
        published.
        """
        if self.title_score is None:
            return "no_title_score"
        if not self.main_scores:
            return "unverified"
        return "agree" if self.main_scores == [self.title_score] else "conflict"

    @property
    def published_score(self) -> int | None:
        return None if self.status == "conflict" else self.title_score


def compare_scores(analysis_path: str | Path | None, video_id: str,
                   discovery_db: Path | None,
                   segments: list[SegmentContext]) -> ScoreComparison:
    """Never raises: missing evidence degrades to an empty side of the comparison."""
    from ..export_metadata import DEFAULT_DISCOVERY_PATH
    from ..video_discovery import extract_title_points

    title = _title(Path(discovery_db or DEFAULT_DISCOVERY_PATH), video_id)
    points = extract_title_points(title) if title else None
    evidence = _result_evidence(analysis_path) if analysis_path else None
    results = evidence.results if evidence else ()
    kinds = {(item.start_frame, item.end_frame): item.sequence_kind for item in segments}
    main = frozenset((result.start_frame, result.end_frame) for result in results
                     if kinds.get((result.start_frame, result.end_frame), "main") == "main")
    return ScoreComparison(title, int(points) if points is not None else None, results, main,
                           _calculate(evidence, segments))


def _calculate(evidence: ResultEvidence | None, segments: list[SegmentContext]) -> CalculatedScore:
    """Score of the first main run from its battle times, once every team is confirmed."""
    def missing(issue: str, **known: Any) -> CalculatedScore:
        values = {"sequence_id": None, "difficulty": None, "team_count": 0,
                  "total_battle_ms": None, "value": None, "issue": issue}
        values.update(known)
        return CalculatedScore(**values)

    if evidence is None:
        return missing("analysis artifact unreadable")
    difficulty = difficulty_for(evidence.raid_boss, evidence.boss_total_hp)
    if difficulty is None:
        return missing(f"boss HP {evidence.boss_total_hp!r} of {evidence.raid_boss!r} "
                       "is not in raid_scores.json")
    main = sorted((item for item in segments if item.sequence_kind == "main"),
                  key=lambda item: item.start_frame)
    if not main:
        return missing("no main sequence", difficulty=difficulty)
    sequence_id = main[0].sequence_id
    teams = [item for item in main
             if item.sequence_id == sequence_id and item.verdict != "not_a_team"]
    known = {"sequence_id": sequence_id, "difficulty": difficulty, "team_count": len(teams)}
    unconfirmed = [item for item in teams if item.verdict not in CONFIRMED_STATUSES]
    if unconfirmed:
        return missing(f"{len(unconfirmed)} of {len(teams)} teams in {sequence_id} not confirmed",
                       **known)
    results = {(item.start_frame, item.end_frame): item for item in evidence.results}
    times = [getattr(results.get((item.start_frame, item.end_frame)), "battle_time_ms", None)
             for item in teams]
    untimed = [f"{item.start_frame}–{item.end_frame}"
               for item, time in zip(teams, times) if time is None]
    if untimed:
        # Usually a segment with no result screen at all: a mis-split that a
        # not_a_team verdict removes from the run, or a team the video cut.
        return missing("no battle time read for frames " + ", ".join(untimed), **known)
    last = results.get((teams[-1].start_frame, teams[-1].end_frame))
    if last is None or last.outcome != "victory":
        return missing(f"{sequence_id} does not end in a victory", **known)
    total = sum(times)
    value = cleared_score(difficulty, evidence.timer_seconds or 0, total)
    if value is None:
        return missing(f"no score table for a {evidence.timer_seconds}s raid", **known)
    return CalculatedScore(sequence_id, difficulty, len(teams), total, value, None)


def _title(path: Path, video_id: str) -> str | None:
    try:
        stat = path.stat()
        return _titles(str(path), stat.st_mtime_ns).get(video_id)
    except Exception:  # noqa: BLE001 - metadata is evidence, never critical
        return None


@lru_cache(maxsize=4)
def _titles(path: str, _mtime_ns: int) -> dict[str, str]:
    with sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True) as connection:
        return {str(video): str(title or "")
                for video, title in connection.execute("SELECT video_id, title FROM videos")}


def _result_evidence(analysis_path: str | Path) -> ResultEvidence | None:
    path = Path(analysis_path)
    try:
        return _cached_result_evidence(str(path), path.stat().st_mtime_ns)
    except Exception:  # noqa: BLE001 - a half-written artifact must not break the page
        return None


@lru_cache(maxsize=256)
def _cached_result_evidence(path: str, _mtime_ns: int) -> ResultEvidence:
    import duckdb

    with duckdb.connect(path, read_only=True) as connection:
        teams = connection.execute(
            "SELECT started_frame_index, ended_frame_index, result_frame_index, "
            "result_video_time_ms, result_outcome FROM raid_team_segments "
            "WHERE result_frame_index IS NOT NULL "
            "ORDER BY started_frame_index").fetchall()
        frames = connection.execute(
            "SELECT frame_index, scene_payload_json FROM frame_events "
            "WHERE scene = 'result' ORDER BY frame_index").fetchall()
        run = connection.execute(
            "SELECT raid_boss, raid_timer_max_ms FROM analysis_run LIMIT 1").fetchone()
        # The boss's full HP as read on raid frames; the most common reading
        # is the canonical one, exactly the number the release's total_hp holds.
        boss_hp = connection.execute(
            "SELECT TRY_CAST(json_extract_string(scene_payload_json, '$.boss_total_hp') AS BIGINT) "
            "AS hp FROM frame_events WHERE scene = 'raid' AND hp IS NOT NULL "
            "GROUP BY hp ORDER BY count(*) DESC, hp LIMIT 1").fetchone()
    payloads: list[tuple[int, dict[str, Any]]] = []
    for frame_index, raw in frames:
        try:
            payload = json.loads(raw) if raw else None
        except ValueError:
            continue
        if isinstance(payload, dict):
            payloads.append((int(frame_index), payload))

    scores: list[ResultScore] = []
    for start, end, result_frame, result_ms, outcome in teams:
        start, end, result_frame = int(start), int(end), int(result_frame)
        episode = [ResultSceneResult(outcome=payload.get("outcome") or "unknown",
                                     ranking_point=_int(payload.get("ranking_point")),
                                     battle_time_ms=_int(payload.get("battle_time_ms")))
                   for frame_index, payload in payloads if end < frame_index <= result_frame]
        readings = Counter(item.ranking_point for item in episode if item.ranking_point is not None)
        scores.append(ResultScore(
            start_frame=start, end_frame=end, result_frame=result_frame,
            result_ms=int(result_ms) if result_ms is not None else None,
            outcome=str(outcome) if outcome is not None else None,
            value=_vote_result_number(episode, "ranking_point", "", []),
            readings=tuple(readings.most_common()),
            battle_time_ms=_vote_result_number(episode, "battle_time_ms", "", []),
        ))
    timer_ms = run[1] if run else None
    return ResultEvidence(
        results=tuple(scores),
        raid_boss=str(run[0]) if run and run[0] is not None else None,
        timer_seconds=int(timer_ms) // 1000 if timer_ms else None,
        boss_total_hp=int(boss_hp[0]) if boss_hp else None,
    )


def _int(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


__all__ = ["CONFIRMED_STATUSES", "CalculatedScore", "ResultScore", "ScoreComparison",
           "SegmentContext", "compare_scores"]
