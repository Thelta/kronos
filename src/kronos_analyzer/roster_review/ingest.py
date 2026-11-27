"""Ingest L1 artifacts and every registered signal into the L2 review store.

Read-only against L1 and append-only against L2. Nothing here decides what is
true; it records what each signal said so a human can decide later, and so the
human's later disagreement is attributable to a specific signal on a specific
segment.

Incremental, per video
----------------------
``video_source`` remembers each artifact's size, mtime and the ingest config it
was read under, so only artifacts that changed since are read again. That is
what lets ``review-serve`` own ingest: it rescans in the background and a
re-analysed video is picked up without a separate command or a second store.

The work per video is split in two. :func:`derive_video` reads L1 and runs the
signals without touching the store -- the slow half, and the half that must not
hold the review server's lock. :func:`write_video` then lands everything for
that video in one transaction, with the claim rows bulk-inserted through Arrow:
row-at-a-time inserts were ~90% of a full ingest's wall time (225 of 250 s on
186 videos), and a half-written video must never be visible to the page.
"""

from __future__ import annotations

import glob
import hashlib
import json
import os
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

from . import TOOL_VERSION
from .evidence import VideoEvidence, read_video
from .join import StudentJoin, load_join
from .reattach import plan_reattachment
from .schema import connect
from .signals import (
    DEFAULT_CARD_FLOOR,
    ExternalSources,
    REGISTRY,
    SignalContext,
)
from .video_status import disabled_reason_counts


@dataclass(frozen=True, slots=True)
class IngestSummary:
    run_id: int
    videos_read: int
    videos_unreadable: tuple[str, ...]
    segments: int
    claims_by_signal: dict[str, int]
    members_by_signal: dict[str, int]
    coverage_by_signal: dict[str, int]      # segments the signal claimed on
    video_claims_by_signal: dict[str, int]  # videos claimed at video scope
    unresolved_portraits: tuple[str, ...]
    # Folded display name -> the students sharing it. These are distinct units
    # that no text-based signal can separate, never students to be merged.
    name_collisions: dict[str, list[str]]
    reattach_counts: dict[str, int]
    # Dataset shape after the human exclusions are applied. Disabled videos are
    # still ingested (the filter is at read time), so `videos_read` counts them
    # and these two say what the dataset actually claims.
    videos_enabled: int
    videos_disabled: dict[str, int]   # reason -> videos currently disabled
    # Segments the reviewer says are not teams at all, on enabled videos. This
    # is a diagnostic on `phase_normalization`'s segmentation, not a filter
    # statistic: a handful is hand-cleanup, tens of them is a bug to fix in code
    # rather than something to re-drop by hand every season.
    not_a_team_segments: int
    # Artifacts left alone because nothing about them changed since they were
    # last ingested under the same config.
    videos_unchanged: int = 0

    def as_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "videos_read": self.videos_read,
            "videos_unreadable": list(self.videos_unreadable),
            "segments": self.segments,
            "claims_by_signal": self.claims_by_signal,
            "members_by_signal": self.members_by_signal,
            "coverage_by_signal": self.coverage_by_signal,
            "video_claims_by_signal": self.video_claims_by_signal,
            "unresolved_portraits": list(self.unresolved_portraits),
            "name_collisions": self.name_collisions,
            "reattach_counts": self.reattach_counts,
            "videos_enabled": self.videos_enabled,
            "videos_disabled": self.videos_disabled,
            "not_a_team_segments": self.not_a_team_segments,
            "videos_unchanged": self.videos_unchanged,
        }


# ---------------------------------------------------------------------------
# corpus and fingerprints
# ---------------------------------------------------------------------------


def resolve_corpus(patterns: Sequence[str], *, exclude: Iterable[str | Path] = ()) -> list[str]:
    """Expand paths and globs into the artifact list, deduplicated and sorted.

    The review store itself is excluded by path and by its ``.review.duckdb``
    suffix: a sidecar store sits next to its analysis, so a ``*.duckdb`` glob
    over that folder would otherwise try to ingest the store into itself.
    """
    excluded = {source_key(path) for path in exclude}
    found: dict[str, str] = {}
    for pattern in patterns:
        matches = glob.glob(pattern) if glob.has_magic(pattern) else [pattern]
        for path in matches:
            if path.endswith(".review.duckdb") or not os.path.isfile(path):
                continue
            key = source_key(path)
            if key not in excluded:
                found.setdefault(key, path)
    return sorted(found.values())


def source_key(path: str | Path) -> str:
    """One spelling per file, so ``./a`` and ``a`` are not two artifacts."""
    return os.path.normcase(os.path.abspath(str(path)))


def fingerprint(path: str | Path) -> tuple[int, int]:
    """Size and mtime stand in for content.

    Hashing hundreds of multi-megabyte artifacts on every rescan would cost more
    than the ingest itself, and L1 files are only ever rewritten wholesale by a
    re-analysis.
    """
    stat = os.stat(path)
    return int(stat.st_size), int(stat.st_mtime_ns)


def ingest_config(
    sources: ExternalSources, card_floor: float, card_margin: float,
) -> dict[str, Any]:
    description = sources.description_db
    return {
        "tool_version": TOOL_VERSION,
        "signals": sorted(REGISTRY),
        "card_floor": card_floor,
        "card_margin": card_margin,
        "description_db": str(description or ""),
        # The description store is rewritten as more videos are parsed, and a
        # video ingested before its description existed has to be re-read once
        # it does -- so its fingerprint belongs to the config every video was
        # read under, not to any one video.
        "description_fingerprint": (
            list(fingerprint(description))
            if description is not None and Path(description).is_file() else None),
        # Thumbnail evidence and its segment alignment now come from the L1
        # artifact itself; the old `--thumbnail-dir` of debug JSON is gone. Kept
        # in the config so a stored run says which source it read, and so a run
        # made before the switch is distinguishable by its hash.
        "thumbnail_source": "l1",
    }


def config_hash(config: dict[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(config, sort_keys=True).encode("utf-8")).hexdigest()


def _ingest_hash(paths: Iterable[str], config: dict[str, Any]) -> str:
    """Fingerprint one run's inputs so an unchanged corpus is recognisable."""
    digest = hashlib.sha256()
    digest.update(json.dumps(config, sort_keys=True).encode("utf-8"))
    for path in sorted(paths):
        size, mtime = fingerprint(path)
        digest.update(f"{path}|{size}|{mtime}".encode("utf-8"))
    return digest.hexdigest()


def stored_corpus(connection: Any) -> tuple[list[str], str | None]:
    """The corpus patterns and description store the latest run read.

    So ``review-serve --store X`` on an existing store keeps tracking whatever
    it was built from without being told again. Older runs stored one glob as
    plain text; newer ones store a JSON list.
    """
    row = connection.execute(
        "SELECT corpus, config_json FROM review_run ORDER BY id DESC LIMIT 1").fetchone()
    if row is None:
        return [], None
    corpus, config_json = row
    try:
        patterns = json.loads(corpus)
        if not isinstance(patterns, list):
            patterns = [corpus]
    except (TypeError, ValueError):
        patterns = [corpus]
    try:
        description = json.loads(config_json).get("description_db") or None
    except (TypeError, ValueError, AttributeError):
        description = None
    return [str(pattern) for pattern in patterns if pattern], description


def stale_paths(
    connection: Any, paths: Sequence[str], current_hash: str,
) -> list[str]:
    """Artifacts whose size, mtime or ingest config differ from the last read."""
    known = {
        key: (int(size), int(mtime), stored_hash)
        for key, size, mtime, stored_hash in connection.execute(
            "SELECT source_key, size, mtime_ns, config_hash FROM video_source").fetchall()
    }
    stale = []
    for path in paths:
        try:
            size, mtime = fingerprint(path)
        except OSError:
            continue
        if known.get(source_key(path)) != (size, mtime, current_hash):
            stale.append(path)
    return stale


# ---------------------------------------------------------------------------
# derive (no store access) and write (one transaction)
# ---------------------------------------------------------------------------


SCAN_COLUMNS = ("run_id", "video_id", "start_frame", "end_frame", "signal",
                "scope", "status", "member_count", "evidence_json")
CLAIM_COLUMNS = ("run_id", "video_id", "start_frame", "end_frame", "signal",
                 "scope", "sid", "rank", "confidence", "evidence_json")


@dataclass(slots=True)
class DerivedVideo:
    """Everything one artifact contributes, before a run id is assigned."""

    path: str
    fingerprint: tuple[int, int]
    video: VideoEvidence | None
    scans: list[tuple[Any, ...]] = field(default_factory=list)
    claims: list[tuple[Any, ...]] = field(default_factory=list)
    claims_by_signal: Counter[str] = field(default_factory=Counter)
    members_by_signal: Counter[str] = field(default_factory=Counter)
    coverage_by_signal: Counter[str] = field(default_factory=Counter)
    video_claims_by_signal: Counter[str] = field(default_factory=Counter)


def _record_claim(
    derived: DerivedVideo,
    *,
    video_id: str,
    bounds: tuple[int, int] | None,
    signal: str,
    scope: str,
    declared_scope: str,
    claim: Any,
) -> None:
    """Stage one invocation's outcome, if it is meaningful to store.

    An abstention is only recorded at the provider's *declared* scope. A
    video-scoped signal declining to assert a segment roster is not evidence
    about that segment -- it is the contract. Recording it would put the signal
    into every segment's deviation as six `missing` rows, so any per-signal
    recall computed later would score a working thumbnail recogniser at zero.
    Providers whose scope varies per video (``description``) still get recorded
    at whichever scope actually produced a claim.

    Rows are staged without a run id; :func:`write_video` stamps it on.
    """
    if claim is None and scope != declared_scope:
        return
    start, end = bounds if bounds is not None else (None, None)
    status = "abstained" if claim is None else "claimed"
    members = claim.members if claim is not None else ()
    evidence = claim.evidence if claim is not None else {}
    derived.scans.append(
        (video_id, start, end, signal, scope, status, len(members),
         json.dumps(evidence, ensure_ascii=False)))
    for member in members:
        derived.claims.append(
            (video_id, start, end, signal, scope, member.sid, member.rank,
             member.confidence, json.dumps(member.evidence, ensure_ascii=False)))


def derive_video(
    path: str,
    *,
    join: StudentJoin,
    sources: ExternalSources,
    card_floor: float,
    card_margin: float,
) -> DerivedVideo:
    """Read one artifact and run every signal over it. Never touches L2.

    ``video`` is ``None`` when the artifact cannot be opened -- corrupt, not an
    analysis, or still being written by an analyzer that holds DuckDB's lock.
    """
    derived = DerivedVideo(path, fingerprint(path), read_video(path, card_margin=card_margin))
    video = derived.video
    if video is None:
        return derived
    for name, provider in REGISTRY.items():
        context = SignalContext(join, video, None, sources, card_floor)
        video_claim = provider.fn(context)
        if video_claim is not None:
            derived.claims_by_signal[name] += 1
            derived.members_by_signal[name] += len(video_claim.members)
            derived.video_claims_by_signal[name] += 1
        _record_claim(
            derived, video_id=video.video_id, bounds=None,
            signal=name, scope="video", declared_scope=provider.scope,
            claim=video_claim)

        for segment in video.segments:
            context = SignalContext(join, video, segment, sources, card_floor)
            claim = provider.fn(context)
            if claim is not None:
                derived.claims_by_signal[name] += 1
                derived.members_by_signal[name] += len(claim.members)
                derived.coverage_by_signal[name] += 1
            _record_claim(
                derived, video_id=video.video_id,
                bounds=(segment.start_frame, segment.end_frame),
                signal=name, scope="segment", declared_scope=provider.scope,
                claim=claim)
    return derived


def start_run(
    connection: Any, *, patterns: Sequence[str], paths: Sequence[str],
    config: dict[str, Any],
) -> int:
    run_id = int(connection.execute(
        "SELECT nextval('review_run_id_seq')").fetchone()[0])
    connection.execute(
        "INSERT INTO review_run VALUES (?, now(), ?, ?, ?, ?)",
        [run_id, TOOL_VERSION, _ingest_hash(paths, config),
         json.dumps(list(patterns), ensure_ascii=False),
         json.dumps(config, ensure_ascii=False)],
    )
    return run_id


def write_video(
    connection: Any,
    run_id: int,
    derived: DerivedVideo,
    current_hash: str,
    reattach_counts: Counter[str] | None = None,
) -> None:
    """Land one derived artifact in a single transaction.

    An unreadable artifact still gets its ``video_source`` row, so it is not
    re-read on every rescan; a changed fingerprint (the analyzer finishing) or
    a changed config makes it stale again.
    """
    counts = reattach_counts if reattach_counts is not None else Counter()
    connection.execute("BEGIN TRANSACTION")
    try:
        video = derived.video
        if video is not None:
            _write_video(connection, run_id, video, derived.path)
            _write_segments(connection, run_id, video, counts)
            _bulk_insert(connection, "signal_scan", SCAN_COLUMNS,
                         [(run_id, *row) for row in derived.scans])
            _bulk_insert(connection, "signal_claim", CLAIM_COLUMNS,
                         [(run_id, *row) for row in derived.claims])
        connection.execute(
            "INSERT OR REPLACE INTO video_source VALUES (?, ?, ?, ?, ?, ?, ?, ?, now())",
            [source_key(derived.path), derived.path,
             video.video_id if video is not None else None,
             derived.fingerprint[0], derived.fingerprint[1], current_hash,
             run_id, video is not None],
        )
        connection.execute("COMMIT")
    except BaseException:
        connection.execute("ROLLBACK")
        raise


def _bulk_insert(
    connection: Any, table: str, columns: Sequence[str], rows: list[tuple[Any, ...]],
) -> None:
    if not rows:
        return
    import pyarrow as pa

    arrow = pa.table({
        name: [row[index] for row in rows] for index, name in enumerate(columns)})
    view = f"_bulk_{table}"
    connection.register(view, arrow)
    try:
        connection.execute(
            f"INSERT INTO {table} ({', '.join(columns)}) "
            f"SELECT {', '.join(columns)} FROM {view}")
    finally:
        connection.unregister(view)


# ---------------------------------------------------------------------------
# one-shot CLI ingest
# ---------------------------------------------------------------------------


def ingest(
    *,
    corpus: str | Sequence[str],
    store: str | Path,
    join: StudentJoin | None = None,
    sources: ExternalSources | None = None,
    card_floor: float = DEFAULT_CARD_FLOOR,
    card_margin: float = 0.0,
    force: bool = False,
) -> IngestSummary:
    patterns = [corpus] if isinstance(corpus, str) else list(corpus)
    paths = resolve_corpus(patterns, exclude=[store])
    join = join or load_join()
    sources = sources or ExternalSources()
    config = ingest_config(sources, card_floor, card_margin)
    current_hash = config_hash(config)

    connection = connect(store)
    try:
        todo = paths if force else stale_paths(connection, paths, current_hash)
        run_id = start_run(connection, patterns=patterns, paths=todo, config=config)

        unreadable: list[str] = []
        segment_total = 0
        claims_by_signal: Counter[str] = Counter()
        members_by_signal: Counter[str] = Counter()
        coverage_by_signal: Counter[str] = Counter()
        video_claims_by_signal: Counter[str] = Counter()
        reattach_counts: Counter[str] = Counter()

        for path in todo:
            derived = derive_video(path, join=join, sources=sources,
                                   card_floor=card_floor, card_margin=card_margin)
            write_video(connection, run_id, derived, current_hash, reattach_counts)
            if derived.video is None:
                unreadable.append(path)
                continue
            segment_total += len(derived.video.segments)
            claims_by_signal.update(derived.claims_by_signal)
            members_by_signal.update(derived.members_by_signal)
            coverage_by_signal.update(derived.coverage_by_signal)
            video_claims_by_signal.update(derived.video_claims_by_signal)

        # Deliberately left empty. Students sharing a display name -- Hoshino
        # (Armed) Tank vs Dealer, the two Shun (Swimsuit) -- are different
        # units with distinct portraits, so nothing is ever merged onto a
        # canonical id. The clear removes rows written by earlier runs that
        # did merge them; see StudentJoin.name_collisions, which reports such
        # pairs as "cannot be told apart by name" rather than "same student".
        connection.execute("DELETE FROM student_alias")

        # Read back after writing, so these describe the store as it now stands
        # rather than what this run happened to touch. Disabled videos were
        # ingested along with everything else -- exclusion is a read-time filter,
        # which is what makes re-enabling one click instead of a re-ingest.
        videos_enabled = int(connection.execute(
            "SELECT count(*) FROM video_enabled").fetchone()[0])
        videos_disabled = disabled_reason_counts(connection)
        not_a_team_segments = int(connection.execute(
            "SELECT count(*) FROM truth_current t "
            "JOIN video_enabled v ON v.video_id = t.video_id "
            "WHERE t.status = 'not_a_team'").fetchone()[0])

        return IngestSummary(
            run_id=run_id,
            videos_read=len(todo) - len(unreadable),
            videos_unreadable=tuple(unreadable),
            segments=segment_total,
            claims_by_signal=dict(claims_by_signal),
            members_by_signal=dict(members_by_signal),
            coverage_by_signal=dict(coverage_by_signal),
            video_claims_by_signal=dict(video_claims_by_signal),
            unresolved_portraits=tuple(sorted(join.unresolved_portraits)),
            name_collisions={
                fold: list(sids) for fold, sids in join.name_collisions.items()
            },
            reattach_counts=dict(reattach_counts),
            videos_enabled=videos_enabled,
            videos_disabled=videos_disabled,
            not_a_team_segments=not_a_team_segments,
            videos_unchanged=len(paths) - len(todo),
        )
    finally:
        connection.close()


def _write_video(connection: Any, run_id: int, video: VideoEvidence, path: str) -> None:
    connection.execute(
        "INSERT OR REPLACE INTO video VALUES (?, ?, ?, ?, ?, ?)",
        [video.video_id, path, video.video_path, video.raid_boss,
         video.analysis_created_at, run_id],
    )


def _write_segments(
    connection: Any,
    run_id: int,
    video: VideoEvidence,
    counts: Counter[str],
) -> None:
    """Upsert segments, deciding identity through the re-attachment planner.

    Existing rows are never deleted. A segment whose bounds moved gets a new row
    carrying provenance back to the old one, and the old row stays put so any
    decision attached to it can still be found.

    Only the latest prior generation is offered to the planner. Retired rows
    from older generations nearly coincide with their successors, so offering
    them makes every moved segment look ambiguous (two comparable overlaps)
    and flags it ``needs_rereview``. The latest generation is the highest
    ``last_seen_run`` among this video's segments: ``video.last_seen_run`` is
    already the current run here, since the video row is written first.
    """
    previous = [
        (video.video_id, int(start), int(end))
        for start, end in connection.execute(
            "SELECT start_frame, end_frame FROM segment WHERE video_id = ? "
            "AND last_seen_run = (SELECT max(last_seen_run) FROM segment "
            "WHERE video_id = ?)",
            [video.video_id, video.video_id]).fetchall()
    ]
    current = [(video.video_id, s.start_frame, s.end_frame) for s in video.segments]
    plans = {plan.key: plan for plan in plan_reattachment(previous, current)}

    for segment in video.segments:
        plan = plans[(video.video_id, segment.start_frame, segment.end_frame)]
        counts[plan.decision] += 1
        source = plan.inherits_from if plan.decision == "reattached" else None
        connection.execute(
            """INSERT INTO segment VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT (video_id, start_frame, end_frame) DO UPDATE SET
                   last_seen_run = excluded.last_seen_run,
                   attempt_seen = excluded.attempt_seen,
                   team_seen = excluded.team_seen,
                   result_outcome = excluded.result_outcome,
                   transition_kind = excluded.transition_kind""",
            [
                video.video_id, segment.start_frame, segment.end_frame,
                run_id, run_id, segment.attempt_seen, segment.team_seen,
                segment.start_ms, segment.end_ms, segment.result_outcome,
                segment.transition_kind, video.source_path,
                plan.decision,
                source[1] if source else None,
                source[2] if source else None,
                plan.overlap,
                plan.decision == "needs_rereview",
                plan.note,
            ],
        )


__all__ = [
    "DerivedVideo",
    "IngestSummary",
    "config_hash",
    "derive_video",
    "fingerprint",
    "ingest",
    "ingest_config",
    "resolve_corpus",
    "source_key",
    "stale_paths",
    "start_run",
    "stored_corpus",
    "write_video",
]
