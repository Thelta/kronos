"""The review page's score evidence: title, result screens, calculated score, decision."""

from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path

import duckdb
import pytest

from kronos_analyzer.raid_score import cleared_score, difficulty_for
from kronos_analyzer.roster_review.join import load_join
from kronos_analyzer.roster_review.schema import DDL, VIEWS
from kronos_analyzer.roster_review.score_decision import current_score_decisions, set_score_decision
from kronos_analyzer.roster_review.scores import SegmentContext, compare_scores
from kronos_analyzer.roster_review.truth import TruthMember, write_truth
from kronos_analyzer.roster_review.web import (
    ReviewData,
    _submit_score_decision,
    render_index,
    render_video,
)

HIERONYMUS = "Communio Sanctorum: Hieronymus"
DEFEAT = (0, 100, 110)
VICTORY = (200, 300, 340)
# Torment: 40,348,000 - 2.4 * (240,000 + 157,700)
CALCULATED = 39_393_520


def _artifact(tmp_path: Path, victory_readings: list[int | None], *,
              victory_time: int | None = 157_700) -> Path:
    path = tmp_path / "video.analysis.duckdb"
    with duckdb.connect(str(path)) as connection:
        connection.execute("CREATE TABLE analysis_run (raid_boss VARCHAR, raid_timer_max_ms BIGINT)")
        connection.execute("INSERT INTO analysis_run VALUES (?, 240000)", [HIERONYMUS])
        connection.execute(
            "CREATE TABLE raid_team_segments (started_frame_index BIGINT, ended_frame_index BIGINT, "
            "result_frame_index BIGINT, result_video_time_ms BIGINT, result_outcome VARCHAR)")
        connection.execute("CREATE TABLE frame_events (frame_index BIGINT, scene VARCHAR, "
                           "scene_payload_json VARCHAR)")
        connection.execute("INSERT INTO raid_team_segments VALUES (?, ?, ?, 11000, 'defeat')", list(DEFEAT))
        connection.execute("INSERT INTO raid_team_segments VALUES (?, ?, ?, 34000, 'victory')", list(VICTORY))
        for frame in (10, 20, 210):
            connection.execute("INSERT INTO frame_events VALUES (?, 'raid', ?)",
                               [frame, json.dumps({"boss_total_hp": 42_000_000})])
        connection.execute("INSERT INTO frame_events VALUES (110, 'result', ?)", [json.dumps(
            {"outcome": "defeat", "ranking_point": None, "battle_time_ms": 240_000})])
        # A raid frame and an earlier team's result must not leak into the vote.
        connection.execute("INSERT INTO frame_events VALUES (250, 'result', ?)",
                           [json.dumps({"outcome": "victory", "ranking_point": 7})])
        for offset, ranking in enumerate(victory_readings):
            connection.execute("INSERT INTO frame_events VALUES (?, 'result', ?)", [301 + offset, json.dumps(
                {"outcome": "victory", "ranking_point": ranking, "battle_time_ms": victory_time})])
    return path


def _discovery(tmp_path: Path, title: str) -> Path:
    path = tmp_path / "discovery.sqlite3"
    with sqlite3.connect(path) as connection:
        connection.execute("CREATE TABLE videos(video_id,title,description,channel_id,channel_title)")
        connection.execute("INSERT INTO videos VALUES ('video',?,'','UC','Channel')", [title])
    return path


def _teams(*verdicts: str | None, kind: str = "main") -> list[SegmentContext]:
    return [SegmentContext(bounds[0], bounds[1], "attempt:1", kind, verdict)
            for bounds, verdict in zip((DEFEAT, VICTORY), verdicts)]


def test_plana_formula_reproduces_observed_scores() -> None:
    assert difficulty_for(HIERONYMUS, 280_000_000) == "Lunatic"
    assert difficulty_for(HIERONYMUS, 42_000_000) == "Torment"
    assert difficulty_for(HIERONYMUS, 41_999_999) is None
    # Ci8hw5lAp3E: seven Lunatic teams; 2.88 * 1,658,366 must not round up.
    assert cleared_score("Lunatic", 240, 1_658_366) == 49_616_905
    assert cleared_score("Torment", 240, 157_700) == 39_969_520


def test_result_screen_is_voted_and_frame_disagreement_is_kept(tmp_path: Path) -> None:
    artifact = _artifact(tmp_path, [49_616_905, 49_616_905, 49_616_905, 49])
    score = compare_scores(artifact, "video", _discovery(tmp_path, "S91 49,616,905pt"), [])
    defeat, victory = score.results
    assert defeat.value is None and defeat.readings == () and defeat.battle_time_ms == 240_000
    assert victory.value == 49_616_905
    assert victory.readings == ((49_616_905, 3), (49, 1))
    assert (score.status, score.published_score) == ("agree", 49_616_905)


def test_title_disagreement_is_a_conflict_with_no_published_score(tmp_path: Path) -> None:
    artifact = _artifact(tmp_path, [49_626_983, 49_626_983])
    score = compare_scores(artifact, "video", _discovery(tmp_path, "49,626,938pt"), [])
    assert score.main_scores == [49_626_983]
    assert (score.status, score.published_score) == ("conflict", None)


def test_non_main_results_are_excluded_like_the_export(tmp_path: Path) -> None:
    artifact = _artifact(tmp_path, [49_626_983])
    score = compare_scores(artifact, "video", _discovery(tmp_path, "49,626,938pt"),
                           _teams("confirmed", "confirmed", kind="showcase"))
    assert (score.status, score.published_score) == ("unverified", 49_626_938)


def test_calculated_score_needs_every_team_of_the_first_run_confirmed(tmp_path: Path) -> None:
    artifact = _artifact(tmp_path, [CALCULATED])
    discovery = _discovery(tmp_path, "x")
    confirmed = compare_scores(artifact, "video", discovery, _teams("confirmed", "corrected"))
    assert confirmed.calculated.value == CALCULATED
    assert (confirmed.calculated.difficulty, confirmed.calculated.total_battle_ms) == ("Torment", 397_700)
    for verdicts in (("confirmed", None), ("unverifiable", "confirmed")):
        pending = compare_scores(artifact, "video", discovery, _teams(*verdicts)).calculated
        assert pending.value is None and "1 of 2 teams in attempt:1 not confirmed" == pending.issue
    # A segment marked not_a_team is not part of the run's time.
    split = compare_scores(artifact, "video", discovery, _teams("not_a_team", "confirmed")).calculated
    assert (split.value, split.team_count) == (39_969_520, 1)


def test_calculated_score_refuses_incomplete_evidence(tmp_path: Path) -> None:
    discovery = _discovery(tmp_path, "x")
    unread = compare_scores(_artifact(tmp_path, [1], victory_time=None), "video", discovery,
                            _teams("confirmed", "confirmed")).calculated
    assert unread.value is None and unread.issue == "no battle time read for frames 200–300"
    no_main = compare_scores(tmp_path / "video.analysis.duckdb", "video", discovery,
                             _teams("confirmed", "confirmed", kind="other")).calculated
    assert no_main.issue == "no main sequence"


def test_missing_title_or_artifact_degrades_without_raising(tmp_path: Path) -> None:
    score = compare_scores(tmp_path / "missing.duckdb", "video", tmp_path / "missing.sqlite3", [])
    assert (score.results, score.title_score, score.status) == ((), None, "no_title_score")
    assert score.calculated.value is None


@pytest.fixture()
def review(tmp_path: Path):
    artifact = _artifact(tmp_path, [CALCULATED, CALCULATED, 49])
    connection = duckdb.connect(":memory:")
    connection.execute(DDL)
    connection.execute(VIEWS)
    connection.execute("INSERT INTO video VALUES ('video', ?, NULL, 'boss', NULL, 1)", [str(artifact)])
    for start, end, _result in (DEFEAT, VICTORY):
        connection.execute(
            "INSERT INTO segment (video_id, start_frame, end_frame, first_seen_run, last_seen_run, "
            "attempt_seen) VALUES ('video', ?, ?, 1, 1, 1)", [start, end])
    yield ReviewData(tmp_path / "review.duckdb", load_join(), connection, threading.Lock(),
                     discovery_db=_discovery(tmp_path, "39,393,250pt"))
    connection.close()


def _confirm_all(review: ReviewData) -> None:
    for start, end, _result in (DEFEAT, VICTORY):
        write_truth(review.connection, video_id="video", start_frame=start, end_frame=end,
                    status="confirmed", members=[TruthMember("10000")])


def test_video_page_shows_the_disagreement(review: ReviewData) -> None:
    page = render_video(review, "video")
    assert 'id="score"' in page
    assert "title and result screen disagree" in page
    assert "39,393,250" in page and "39,393,520" in page
    assert "2× 39,393,520 · 1× 49" in page and "frames disagree" in page
    assert "39,393,520 ≠ title" in page
    assert "1 defeat with no score read" in page
    assert "2 of 2 teams in attempt:1 not confirmed" in page
    # Nothing to calculate yet, so the reviewer cannot choose it.
    assert 'value="calculated:' not in page


def test_confirmed_run_offers_the_calculated_score(review: ReviewData) -> None:
    _confirm_all(review)
    page = render_video(review, "video")
    assert "Torment · 2 confirmed teams in attempt:1" in page
    assert 'value="calculated:39393520"' in page
    assert "= calculated" in page


def test_decision_publishes_and_clears_the_conflict(review: ReviewData) -> None:
    _confirm_all(review)
    location = _submit_score_decision(review, {"video_id": ["video"],
                                               "choice": ["calculated:39393520"],
                                               "note": ["title typo"]})
    assert location == "/video/video#score"
    decision = current_score_decisions(review.connection)["video"]
    assert (decision.source, decision.score, decision.note) == ("calculated", 39_393_520, "title typo")
    page = render_video(review, "video")
    assert "reviewer chose the calculated score — title typo" in page
    assert "export would publish: 39,393,520" in page
    index = render_index(review)
    assert "39,393,520 (calculated)" in index and "score conflict" not in index
    assert "decided by a reviewer" in index

    _submit_score_decision(review, {"video_id": ["video"], "choice": ["auto:"], "note": [""]})
    assert "score conflict" in render_index(review)


def test_score_panel_renders_alone_for_in_place_swaps(review: ReviewData) -> None:
    from kronos_analyzer.roster_review.web import render_score_section
    before = render_score_section(review, "video")
    assert before.startswith('<div class="seg" id="score">')
    assert 'value="calculated:' not in before
    # Confirming teams elsewhere on the page changes the panel the page refetches.
    _confirm_all(review)
    assert 'value="calculated:39393520"' in render_score_section(review, "video")
    with pytest.raises(ValueError):
        render_score_section(review, "missing")


def test_decision_validation(review: ReviewData) -> None:
    with pytest.raises(ValueError):
        _submit_score_decision(review, {"video_id": ["video"], "choice": ["guess:1"]})
    with pytest.raises(ValueError):
        set_score_decision(review.connection, video_id="video", source="title", score=None)
    with pytest.raises(ValueError):
        set_score_decision(review.connection, video_id="missing", source="none")


def test_index_counts_and_links_conflicts(review: ReviewData) -> None:
    page = render_index(review)
    assert "score conflict" in page
    assert '<a href="/video/video#score">video</a>' in page
