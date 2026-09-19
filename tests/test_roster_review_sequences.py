from __future__ import annotations

import duckdb
import pytest

from kronos_analyzer.roster_review.schema import DDL, VIEWS
from kronos_analyzer.roster_review.sequences import (
    current_sequence_overrides,
    set_sequence_override,
)
from kronos_analyzer.roster_review.truth import TruthMember, write_truth
from kronos_analyzer.reviewed_export import _review_rows


def test_sequence_overrides_are_append_only_and_current_is_latest() -> None:
    store = duckdb.connect(":memory:")
    store.execute(DDL)
    store.execute(VIEWS)
    store.execute("INSERT INTO segment (video_id,start_frame,end_frame,first_seen_run,last_seen_run) VALUES ('v',1,9,1,1)")
    first = set_sequence_override(store, video_id="v", start_frame=1, end_frame=9,
                                  sequence_id="show", sequence_kind="showcase")
    second = set_sequence_override(store, video_id="v", start_frame=1, end_frame=9,
                                   sequence_id="main", sequence_kind="main")
    assert second > first
    assert store.execute("SELECT count(*) FROM sequence_override").fetchone() == (2,)
    current = current_sequence_overrides(store, "v")[(1, 9)]
    assert (current.sequence_id, current.sequence_kind) == ("main", "main")


def test_sequence_override_requires_a_real_segment_and_known_kind() -> None:
    store = duckdb.connect(":memory:")
    store.execute(DDL)
    store.execute(VIEWS)
    with pytest.raises(ValueError, match="existing segment"):
        set_sequence_override(store, video_id="v", start_frame=1, end_frame=9,
                              sequence_id="main")


def test_review_export_inherits_truth_and_sequence_on_unambiguous_reattach() -> None:
    store = duckdb.connect(":memory:")
    store.execute(DDL)
    store.execute(VIEWS)
    store.execute("INSERT INTO video VALUES ('v','a',NULL,'boss',NULL,2)")
    store.execute("INSERT INTO segment (video_id,start_frame,end_frame,first_seen_run,last_seen_run) VALUES ('v',1,9,1,1)")
    write_truth(store, video_id="v", start_frame=1, end_frame=9,
                status="corrected", members=[TruthMember("10000")])
    set_sequence_override(store, video_id="v", start_frame=1, end_frame=9,
                          sequence_id="show", sequence_kind="showcase")
    store.execute(
        "INSERT INTO segment (video_id,start_frame,end_frame,first_seen_run,last_seen_run,"
        "reattach_decision,reattach_from_start,reattach_from_end) "
        "VALUES ('v',2,10,2,2,'reattached',1,9)"
    )
    row = _review_rows(store, "v")[(2, 10)]
    assert row["status"] == "corrected"
    assert (row["sequence_id"], row["sequence_kind"]) == ("show", "showcase")
