"""Targeted tests for dropping a whole video from the dataset.

Each case is one where a wrong implementation still leaves a plausible-looking
store: a drop recorded on the ``video`` row survives until the next ingest and
then vanishes, a drop applied at ingest time cannot be reversed without
re-reading L1, and a drop that deletes rather than appends destroys the record
of a decision that a published dataset has to be able to explain.
"""

from __future__ import annotations

import duckdb
import pytest

from kronos_analyzer.roster_review.schema import DDL, VIEWS
from kronos_analyzer.roster_review.truth import TruthMember, write_truth
from kronos_analyzer.roster_review.video_status import (
    DISABLE_REASONS,
    current_video_status,
    disabled_reason_counts,
    set_video_status,
)


@pytest.fixture()
def store():
    connection = duckdb.connect(":memory:")
    connection.execute(DDL)
    connection.execute(VIEWS)
    for video_id in ("keep", "drop"):
        connection.execute(
            "INSERT INTO video VALUES (?, 'a.duckdb', NULL, 'boss', NULL, 1)",
            [video_id])
        connection.execute(
            "INSERT INTO segment (video_id, start_frame, end_frame, "
            "first_seen_run, last_seen_run) VALUES (?, 0, 100, 1, 1)", [video_id])
        connection.execute(
            "INSERT INTO signal_scan VALUES "
            "(1,?,0,100,'cards','segment','claimed',1,'{}')", [video_id])
        connection.execute(
            "INSERT INTO signal_claim VALUES "
            "(1,?,0,100,'cards','segment','10000',1,NULL,'{}')", [video_id])
        write_truth(connection, video_id=video_id, start_frame=0, end_frame=100,
                    status="confirmed", members=[TruthMember("10000")])
    yield connection
    connection.close()


def test_status_advances_past_restored_history(store):
    store.execute(
        "INSERT INTO video_status VALUES (2, 'keep', 'disabled', 'other', 'test', now())")
    seq = set_video_status(store, video_id="keep", status="enabled")
    assert seq == 3
    assert current_video_status(store)["keep"].status == "enabled"
    assert store.execute(
        "SELECT seq FROM video_status ORDER BY seq").fetchall() == [(2,), (3,)]


def test_an_undecided_video_is_enabled(store):
    """Absence of a row must mean enabled, never excluded.

    The opposite default would silently drop the entire corpus the first time
    anyone forgot to backfill `video_status`.
    """
    assert store.execute("SELECT count(*) FROM video_enabled").fetchone()[0] == 2
    assert current_video_status(store) == {}


def test_dropping_filters_reads_without_touching_the_evidence(store):
    set_video_status(store, video_id="drop", status="disabled",
                     reason="not_gameplay")

    def count(table: str) -> int:
        return store.execute(
            f"SELECT count(*) FROM {table} WHERE video_id = 'drop'").fetchone()[0]

    # Gone from everything the dataset is read through...
    assert count("video_enabled") == 0
    assert count("truth_export") == 0
    assert count("deviation") == 0
    # ...and untouched everywhere the decision could be revisited from.
    assert count("video") == 1
    assert count("segment") == 1
    assert count("truth") == 1
    assert count("truth_current") == 1
    assert count("signal_claim") == 1
    # The other video is unaffected: this is a filter, not a truncation.
    assert store.execute(
        "SELECT count(*) FROM truth_export WHERE video_id = 'keep'"
    ).fetchone()[0] == 1


def test_re_enabling_appends_and_keeps_the_history(store):
    first = set_video_status(store, video_id="drop", status="disabled",
                             reason="wrong_raid", note="different boss")
    second = set_video_status(store, video_id="drop", status="enabled")
    assert second > first
    history = store.execute(
        "SELECT seq, status, reason FROM video_status ORDER BY seq").fetchall()
    assert history == [(first, "disabled", "wrong_raid"), (second, "enabled", "")]
    assert current_video_status(store)["drop"].status == "enabled"
    assert store.execute(
        "SELECT count(*) FROM truth_export WHERE video_id = 'drop'"
    ).fetchone()[0] == 1


def test_the_decision_survives_a_re_ingest_of_the_video_row(store):
    """The reason this is not a column on `video`.

    Ingest rewrites the whole `video` row on every run, so a status living there
    would be erased by the next ingest with nothing to show it ever existed.
    """
    set_video_status(store, video_id="drop", status="disabled",
                     reason="duplicate")
    store.execute(
        "INSERT OR REPLACE INTO video VALUES ('drop','b.duckdb',NULL,'boss',NULL,9)")
    assert current_video_status(store)["drop"].status == "disabled"
    assert store.execute(
        "SELECT count(*) FROM video_enabled WHERE video_id = 'drop'"
    ).fetchone()[0] == 0


def test_reasons_stay_countable(store):
    set_video_status(store, video_id="drop", status="disabled",
                     reason="not_gameplay")
    set_video_status(store, video_id="keep", status="disabled",
                     reason="not_gameplay")
    assert disabled_reason_counts(store) == {"not_gameplay": 2}
    # A re-enable leaves no stale reason behind to be counted as an exclusion.
    set_video_status(store, video_id="keep", status="enabled")
    assert disabled_reason_counts(store) == {"not_gameplay": 1}


def test_free_text_alone_is_refused(store):
    """A note cannot substitute for the enum, and `other` cannot be empty."""
    with pytest.raises(ValueError, match="unknown disable reason"):
        set_video_status(store, video_id="drop", status="disabled",
                         reason="", note="it looked wrong")
    with pytest.raises(ValueError, match="requires a note"):
        set_video_status(store, video_id="drop", status="disabled",
                         reason="other")
    set_video_status(store, video_id="drop", status="disabled",
                     reason="other", note="stream VOD, teams shown out of order")
    assert disabled_reason_counts(store) == {"other": 1}
    assert store.execute("SELECT count(*) FROM video_status").fetchone()[0] == 1


def test_unknown_video_and_status_are_refused(store):
    with pytest.raises(ValueError, match="no such video"):
        set_video_status(store, video_id="ghost", status="disabled",
                         reason="wrong_raid")
    with pytest.raises(ValueError, match="unknown video status"):
        set_video_status(store, video_id="drop", status="deleted")
    assert store.execute("SELECT count(*) FROM video_status").fetchone()[0] == 0


def test_every_reason_is_accepted(store):
    for reason in DISABLE_REASONS:
        set_video_status(store, video_id="drop", status="disabled",
                         reason=reason, note="x")
    assert store.execute(
        "SELECT count(*) FROM video_status").fetchone()[0] == len(DISABLE_REASONS)
