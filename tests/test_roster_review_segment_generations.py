"""Re-analysis leaves retired segment rows behind; they must stay inert.

Ingest never deletes a segment row, so every re-analysis that moves boundaries
leaves the previous generation in the store next to its successor. Two
generations of the same team nearly coincide, which is exactly the shape the
re-attachment planner refuses to guess on. These tests pin that the planner
only ever sees the latest generation, and that the review page shows only
current segments with the same one-hop verdict carry-over the exporter uses.
"""

from __future__ import annotations

import threading
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import duckdb
import pytest

from kronos_analyzer.roster_review.ingest import _write_segments, _write_video
from kronos_analyzer.roster_review.schema import DDL, VIEWS
from kronos_analyzer.roster_review.truth import TruthMember, write_truth
from kronos_analyzer.roster_review.web import ReviewData, _index_rows, _video_view


@pytest.fixture()
def store():
    connection = duckdb.connect(":memory:")
    connection.execute(DDL)
    connection.execute(VIEWS)
    yield connection
    connection.close()


def _ingest(connection, run_id: int, bounds: list[tuple[int, int]]) -> Counter[str]:
    video = SimpleNamespace(
        video_id="v", video_path=None, raid_boss="boss", analysis_created_at=None,
        source_path="v.analysis.duckdb",
        segments=[
            SimpleNamespace(start_frame=start, end_frame=end, attempt_seen=1,
                            team_seen=team, start_ms=None, end_ms=None,
                            result_outcome=None, transition_kind=None)
            for team, (start, end) in enumerate(bounds, start=1)
        ],
    )
    counts: Counter[str] = Counter()
    # Same order as ingest.write_video: the video row first, then segments.
    _write_video(connection, run_id, video, "v.analysis.duckdb")
    _write_segments(connection, run_id, video, counts)
    return counts


def _decisions(connection, run_id: int) -> dict[tuple[int, int], str]:
    return {
        (int(start), int(end)): decision
        for start, end, decision in connection.execute(
            "SELECT start_frame, end_frame, reattach_decision FROM segment "
            "WHERE last_seen_run = ?", [run_id]).fetchall()
    }


def test_first_ingest_is_new(store):
    assert _ingest(store, 1, [(120, 11377), (12037, 23737)]) == Counter(new=2)


def test_second_shift_reattaches_to_latest_generation_only(store):
    _ingest(store, 1, [(120, 11377), (12037, 23737)])
    _ingest(store, 2, [(72, 11461), (11977, 23929)])
    counts = _ingest(store, 3, [(78, 11455), (11983, 23923)])
    # Offered both older generations, every segment here would be flagged
    # needs_rereview: generation 1 and 2 overlap it almost equally.
    assert counts == Counter(reattached=2)
    parents = store.execute(
        "SELECT start_frame, reattach_from_start FROM segment "
        "WHERE last_seen_run = 3 ORDER BY 1").fetchall()
    assert parents == [(78, 72), (11983, 11977)]


def test_unchanged_reingest_after_a_shift_stays_unchanged(store):
    _ingest(store, 1, [(120, 11377)])
    _ingest(store, 2, [(72, 11461)])
    assert _ingest(store, 3, [(72, 11461)]) == Counter(unchanged=1)
    assert _decisions(store, 3) == {(72, 11461): "reattached"}


def _review(connection) -> ReviewData:
    return ReviewData(store=Path("unused"), join=None, connection=connection,
                      lock=threading.Lock())


def test_review_page_hides_retired_rows_and_carries_the_verdict(store):
    _ingest(store, 1, [(120, 11377)])
    write_truth(store, video_id="v", start_frame=120, end_frame=11377,
                status="confirmed", members=[TruthMember("10000")])
    _ingest(store, 2, [(72, 11461)])

    view = _video_view(_review(store), "v")
    assert [(s["start_frame"], s["end_frame"]) for s in view.segments] == [(72, 11461)]
    inherited = view.verdicts[(72, 11461)]
    assert inherited.status == "confirmed"
    # Parent bounds are kept: that is how the form tells it was carried over.
    assert (inherited.start_frame, inherited.end_frame) == (120, 11377)

    row = _index_rows(store, "v")[0]
    assert (row["segments"], row["reviewed"]) == (1, 1)


def test_direct_verdict_wins_over_the_carried_one(store):
    _ingest(store, 1, [(120, 11377)])
    write_truth(store, video_id="v", start_frame=120, end_frame=11377,
                status="not_a_team", members=[])
    _ingest(store, 2, [(72, 11461)])
    write_truth(store, video_id="v", start_frame=72, end_frame=11461,
                status="confirmed", members=[TruthMember("10000")])

    verdict = _video_view(_review(store), "v").verdicts[(72, 11461)]
    assert (verdict.status, verdict.start_frame) == ("confirmed", 72)
