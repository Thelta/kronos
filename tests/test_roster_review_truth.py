"""Targeted tests for the append-only verdict path.

Existing coverage misses these because phase 0 shipped with ``truth`` empty --
there was no writer to exercise. Each case below is one where a wrong
implementation still produces a plausible-looking store: an overwritten verdict
loses review history with no error, an ``unverifiable`` row carrying members
reads downstream as a real roster, and a non-canonical duplicate id sits in
truth looking like a permanent disagreement with every signal.
"""

from __future__ import annotations

import duckdb
import pytest

from kronos_analyzer.roster_review.schema import DDL, VIEWS
from kronos_analyzer.roster_review.truth import (
    MAX_ROSTER_SIZE,
    TruthMember,
    current_truth,
    prefill_members,
    resolve_status,
    write_truth,
)


@pytest.fixture()
def store():
    connection = duckdb.connect(":memory:")
    connection.execute(DDL)
    connection.execute(VIEWS)
    # `deviation` and `truth_export` join `video_enabled`, so a segment whose
    # video has no row is excluded from both. Ingest always writes the video row
    # first; the fixture has to match or every deviation assertion below would
    # pass vacuously against an empty result.
    connection.execute(
        "INSERT INTO video VALUES ('v', 'a.duckdb', NULL, 'boss', NULL, 1)")
    connection.execute(
        "INSERT INTO segment (video_id, start_frame, end_frame, first_seen_run, "
        "last_seen_run) VALUES ('v', 0, 100, 1, 1)")
    for signal, sids in (("cards", ["10000", "10001"]),
                         ("character_select", ["10000", "10002"])):
        connection.execute(
            "INSERT INTO signal_scan VALUES (1,'v',0,100,?,'segment','claimed',?,'{}')",
            [signal, len(sids)])
        for rank, sid in enumerate(sids, start=1):
            connection.execute(
                "INSERT INTO signal_claim VALUES (1,'v',0,100,?,'segment',?,?,NULL,'{}')",
                [signal, sid, rank])
    yield connection
    connection.close()


def _write(connection, status, sids, **kwargs):
    return write_truth(
        connection, video_id="v", start_frame=0, end_frame=100, status=status,
        members=[TruthMember(sid) for sid in sids], **kwargs)


def test_verdict_advances_sequence_past_restored_history(store):
    store.execute(
        "INSERT INTO truth VALUES (3, 'v', 0, 100, 'confirmed', now(), '', '')")
    seq = _write(store, "corrected", ["10001"])
    assert seq == 4
    assert current_truth(store, "v")[(0, 100)].seq == 4
    assert store.execute("SELECT seq FROM truth ORDER BY seq").fetchall() == [(3,), (4,)]
    assert _write(store, "confirmed", ["10001"]) == 5


def test_evidence_mark_advances_past_restored_history(store):
    from kronos_analyzer.roster_review.evidence_wrong import (
        segment_marks, set_evidence_wrong,
    )

    store.execute(
        "INSERT INTO evidence_wrong VALUES "
        "(2, 'v', 0, 100, 'thumbnail', '10001', TRUE, now(), '')")
    seq = set_evidence_wrong(
        store, video_id="v", start_frame=0, end_frame=100,
        signal="thumbnail", sid="10001", wrong=False)
    assert seq == 3
    assert segment_marks(store, "v", 0, 100) == set()
    assert store.execute(
        "SELECT seq FROM evidence_wrong ORDER BY seq").fetchall() == [(2,), (3,)]


def test_second_verdict_supersedes_without_deleting(store):
    first = _write(store, "confirmed", ["10000", "10001"])
    second = _write(store, "corrected", ["10000", "10002"], note="fixed")
    assert store.execute("SELECT count(*) FROM truth").fetchone()[0] == 2
    current = store.execute("SELECT seq, status FROM truth_current").fetchall()
    assert current == [(second, "corrected")]
    # The superseded verdict and its members must still be readable.
    assert store.execute(
        "SELECT count(*) FROM truth_member WHERE seq = ?", [first]).fetchone()[0] == 2


def test_video_scoped_claims_never_reach_segment_deviation(store):
    """A claim about the whole video is not an assertion about one segment.

    If it leaked in, every per-signal recall number computed downstream would
    score a working video-scoped recogniser at zero and look like a model
    regression rather than a query mistake.
    """
    store.execute(
        "INSERT INTO signal_scan VALUES "
        "(1,'v',NULL,NULL,'thumbnail','video','claimed',2,'{}')")
    for sid in ("10000", "13579"):
        store.execute(
            "INSERT INTO signal_claim VALUES "
            "(1,'v',NULL,NULL,'thumbnail','video',?,1,NULL,'{}')", [sid])
    _write(store, "corrected", ["10000", "10002"])
    signals = {row[0] for row in store.execute(
        "SELECT DISTINCT signal FROM deviation").fetchall()}
    assert "thumbnail" not in signals
    assert store.execute(
        "SELECT count(*) FROM truth_claim WHERE signal = 'thumbnail'"
    ).fetchone()[0] == 0


def test_scope_and_segment_key_cannot_disagree(store):
    """The storage layer, not a convention, is what keeps the two scopes apart."""
    with pytest.raises(duckdb.ConstraintException):
        store.execute(
            "INSERT INTO signal_claim VALUES "
            "(1,'v',0,100,'thumbnail','video','10000',1,NULL,'{}')")
    with pytest.raises(duckdb.ConstraintException):
        store.execute(
            "INSERT INTO signal_claim VALUES "
            "(1,'v',NULL,NULL,'cards','segment','10000',1,NULL,'{}')")


def test_unverifiable_cannot_carry_members(store):
    with pytest.raises(ValueError):
        _write(store, "unverifiable", ["10000"])


def test_roster_larger_than_a_team_is_refused(store):
    """A seven-member verdict is a slip, and one already happened (seq 69).

    Nothing may be written when it is: a partially-inserted verdict would leave
    a truth row whose members do not match its own claim snapshot.
    """
    sids = [str(10000 + n) for n in range(MAX_ROSTER_SIZE + 1)]
    with pytest.raises(ValueError, match="at most 6"):
        _write(store, "corrected", sids)
    assert store.execute("SELECT count(*) FROM truth").fetchone()[0] == 0
    assert store.execute("SELECT count(*) FROM truth_member").fetchone()[0] == 0


def test_roster_of_exactly_a_full_team_is_accepted(store):
    sids = [str(10000 + n) for n in range(MAX_ROSTER_SIZE)]
    seq = _write(store, "corrected", sids)
    assert store.execute(
        "SELECT count(*) FROM truth_member WHERE seq = ?", [seq]
    ).fetchone()[0] == MAX_ROSTER_SIZE


def test_the_cap_never_reaches_signal_claims(store):
    """Signals may name more than six students, and must keep being able to.

    ``character_select`` emits two members at one ``rank`` when a display name
    resolves to two real units. Capping claims to match the truth cap would
    silently drop one of the pair, so the ingest path has to stay uncapped.
    """
    store.execute(
        "INSERT INTO signal_scan VALUES "
        "(2,'v',0,100,'character_select','segment','claimed',8,'{}')")
    for rank, sid in enumerate(
            ["10091", "10092", "10093", "10094", "10095", "10098", "10099",
             "10096"], start=1):
        # 10098 and 10099 share rank 6: one ambiguous name, two real units.
        store.execute(
            "INSERT INTO signal_claim VALUES "
            "(2,'v',0,100,'character_select','segment',?,?,NULL,'{}')",
            [sid, min(rank, 6) if sid in {"10098", "10099"} else rank])
    _write(store, "corrected", ["10091", "10092", "10093", "10094", "10095",
                                "10098"])
    claimed = store.execute(
        "SELECT count(*) FROM claim_current WHERE signal = 'character_select'"
    ).fetchone()[0]
    assert claimed == 8
    # Both halves of the ambiguous pair survive into the verdict's snapshot,
    # including the one the reviewer did not pick.
    snapshot = {row[0] for row in store.execute(
        "SELECT sid FROM truth_claim WHERE signal = 'character_select'").fetchall()}
    assert {"10098", "10099"} <= snapshot


def test_unverifiable_yields_no_deviation_rows(store):
    _write(store, "unverifiable", [])
    assert store.execute("SELECT count(*) FROM deviation").fetchone()[0] == 0
    assert store.execute(
        "SELECT status FROM truth_current").fetchone()[0] == "unverifiable"


def test_deviation_classifies_against_the_snapshot(store):
    _write(store, "corrected", ["10000", "10002"])
    rows = dict(store.execute(
        "SELECT signal || ':' || kind, count(*) FROM deviation GROUP BY 1").fetchall())
    # cards claimed 10000 + 10001 against truth 10000 + 10002.
    assert rows["cards:agreed"] == 1
    assert rows["cards:extra"] == 1
    assert rows["cards:missing"] == 1
    # character_select claimed exactly the truth.
    assert rows["character_select:agreed"] == 2
    assert "character_select:extra" not in rows


def test_snapshot_survives_reingest_of_the_claims(store):
    """A verdict is a judgement about the claims shown at the time."""
    _write(store, "corrected", ["10000", "10002"])
    before = store.execute(
        "SELECT count(*) FROM deviation WHERE kind = 'agreed'").fetchone()[0]
    # A later ingest changes what cards claims; history must not be rewritten.
    store.execute(
        "INSERT INTO signal_scan VALUES (2,'v',0,100,'cards','segment','claimed',2,'{}')")
    for sid in ("10000", "10002"):
        store.execute(
            "INSERT INTO signal_claim VALUES (2,'v',0,100,'cards','segment',?,1,NULL,'{}')",
            [sid])
    after = store.execute(
        "SELECT count(*) FROM deviation WHERE kind = 'agreed'").fetchone()[0]
    assert after == before


def test_not_a_team_cannot_carry_members(store):
    with pytest.raises(ValueError, match="not_a_team"):
        _write(store, "not_a_team", ["10000"])


def test_not_a_team_yields_no_deviation_rows(store):
    """A title card has no roster, so no signal can be wrong about it.

    Scoring signals against a segment that is not a team would depress every
    recall number by however badly segmentation is behaving that week.
    """
    _write(store, "not_a_team", [])
    assert store.execute("SELECT count(*) FROM deviation").fetchone()[0] == 0
    assert store.execute("SELECT count(*) FROM truth_export").fetchone()[0] == 0


def test_not_a_team_is_never_collapsed_into_unverifiable(store):
    """The two are separate counts and must stay separately countable.

    `unverifiable` is footage we cannot read; `not_a_team` is our segmenter
    inventing a team. One is a data problem, the other a code bug, and a single
    combined "not reviewed with a roster" number would hide both.
    """
    _write(store, "unverifiable", [])
    store.execute(
        "INSERT INTO segment (video_id, start_frame, end_frame, first_seen_run, "
        "last_seen_run) VALUES ('v', 200, 300, 1, 1)")
    write_truth(store, video_id="v", start_frame=200, end_frame=300,
                status="not_a_team", members=[])
    counts = dict(store.execute(
        "SELECT status, count(*) FROM truth_current GROUP BY 1").fetchall())
    assert counts == {"unverifiable": 1, "not_a_team": 1}


def test_a_full_team_still_resolves_to_confirmed(store):
    """One click on an agreeing prefill must stay a `confirmed`, not a
    `corrected`, now that two more statuses share the write path."""
    sids = [str(10000 + n) for n in range(MAX_ROSTER_SIZE)]
    seq = _write(store, resolve_status(sids, sids), sids)
    assert store.execute(
        "SELECT status FROM truth WHERE seq = ?", [seq]).fetchone()[0] == "confirmed"


def test_resolve_status_is_order_insensitive():
    assert resolve_status(["a", "b"], ["b", "a"]) == "confirmed"
    assert resolve_status(["a", "b"], ["a", "c"]) == "corrected"
    assert resolve_status([], ["a"]) == "corrected"


def test_prefill_prefers_two_signals_agreeing_exactly():
    members, basis = prefill_members({
        "cards": ["1", "2", "3"],
        "character_select": ["1", "2", "3"],
        "l1_roster": ["1", "2", "9", "8", "7"],
    })
    assert members == ["1", "2", "3"]
    assert "agree exactly" in basis


def test_prefill_is_empty_when_nothing_claimed():
    members, basis = prefill_members({"cards": [], "character_select": []})
    assert members == []
    assert "no signal" in basis


def test_current_truth_reads_back_the_latest(store):
    _write(store, "confirmed", ["10000", "10001"])
    _write(store, "corrected", ["10002"], note="n")
    record = current_truth(store, "v")[(0, 100)]
    assert record.status == "corrected"
    assert [m.sid for m in record.members] == ["10002"]
    assert record.note == "n"
