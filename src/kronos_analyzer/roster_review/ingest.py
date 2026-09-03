"""Ingest L1 artifacts and every registered signal into the L2 review store.

Read-only against L1 and append-only against L2. Nothing here decides what is
true; it records what each signal said so a human can decide later, and so the
human's later disagreement is attributable to a specific signal on a specific
segment.
"""

from __future__ import annotations

import glob
import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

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
        }


def _ingest_hash(paths: Iterable[str], config: dict[str, Any]) -> str:
    """Fingerprint the inputs so an unchanged corpus is recognisable.

    Size and mtime stand in for content: hashing 147 multi-megabyte artifacts on
    every run would cost more than the ingest itself, and L1 files are only ever
    rewritten wholesale by a re-analysis.
    """
    digest = hashlib.sha256()
    digest.update(json.dumps(config, sort_keys=True).encode("utf-8"))
    for path in sorted(paths):
        stat = Path(path).stat()
        digest.update(f"{path}|{stat.st_size}|{int(stat.st_mtime)}".encode("utf-8"))
    return digest.hexdigest()


def _record_claim(
    connection: Any,
    *,
    run_id: int,
    video_id: str,
    bounds: tuple[int, int] | None,
    signal: str,
    scope: str,
    declared_scope: str,
    claim: Any,
) -> None:
    """Store one invocation's outcome, if it is meaningful to store.

    An abstention is only recorded at the provider's *declared* scope. A
    video-scoped signal declining to assert a segment roster is not evidence
    about that segment -- it is the contract. Recording it would put the signal
    into every segment's deviation as six `missing` rows, so any per-signal
    recall computed later would score a working thumbnail recogniser at zero.
    Providers whose scope varies per video (``description``) still get recorded
    at whichever scope actually produced a claim.
    """
    if claim is None and scope != declared_scope:
        return
    start, end = bounds if bounds is not None else (None, None)
    status = "abstained" if claim is None else "claimed"
    members = claim.members if claim is not None else ()
    evidence = claim.evidence if claim is not None else {}
    connection.execute(
        "INSERT INTO signal_scan VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [run_id, video_id, start, end, signal, scope, status, len(members),
         json.dumps(evidence, ensure_ascii=False)],
    )
    for member in members:
        connection.execute(
            "INSERT INTO signal_claim VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [run_id, video_id, start, end, signal, scope, member.sid, member.rank,
             member.confidence, json.dumps(member.evidence, ensure_ascii=False)],
        )


def ingest(
    *,
    corpus: str,
    store: str | Path,
    join: StudentJoin | None = None,
    sources: ExternalSources | None = None,
    card_floor: float = DEFAULT_CARD_FLOOR,
    card_margin: float = 0.0,
) -> IngestSummary:
    paths = sorted(glob.glob(corpus))
    join = join or load_join()
    sources = sources or ExternalSources()
    config = {
        "tool_version": TOOL_VERSION,
        "signals": sorted(REGISTRY),
        "card_floor": card_floor,
        "card_margin": card_margin,
        "description_db": str(sources.description_db or ""),
        # Thumbnail evidence and its segment alignment now come from the L1
        # artifact itself; the old `--thumbnail-dir` of debug JSON is gone. Kept
        # in the config so a stored run says which source it read, and so a run
        # made before the switch is distinguishable by its hash.
        "thumbnail_source": "l1",
    }

    connection = connect(store)
    try:
        run_id = int(connection.execute(
            "SELECT nextval('review_run_id_seq')").fetchone()[0])
        connection.execute(
            "INSERT INTO review_run VALUES (?, now(), ?, ?, ?, ?)",
            [run_id, TOOL_VERSION, _ingest_hash(paths, config), corpus,
             json.dumps(config, ensure_ascii=False)],
        )

        unreadable: list[str] = []
        segment_total = 0
        claims_by_signal: Counter[str] = Counter()
        members_by_signal: Counter[str] = Counter()
        coverage_by_signal: Counter[str] = Counter()
        video_claims_by_signal: Counter[str] = Counter()
        reattach_counts: Counter[str] = Counter()

        for path in paths:
            video = read_video(path, card_margin=card_margin)
            if video is None:
                unreadable.append(path)
                continue
            segment_total += len(video.segments)
            _write_video(connection, run_id, video, path)
            _write_segments(connection, run_id, video, reattach_counts)

            for name, provider in REGISTRY.items():
                context = SignalContext(join, video, None, sources, card_floor)
                video_claim = provider.fn(context)
                if video_claim is not None:
                    claims_by_signal[name] += 1
                    members_by_signal[name] += len(video_claim.members)
                    video_claims_by_signal[name] += 1
                _record_claim(
                    connection, run_id=run_id, video_id=video.video_id, bounds=None,
                    signal=name, scope="video", declared_scope=provider.scope,
                    claim=video_claim)

                for segment in video.segments:
                    context = SignalContext(join, video, segment, sources, card_floor)
                    claim = provider.fn(context)
                    if claim is not None:
                        claims_by_signal[name] += 1
                        members_by_signal[name] += len(claim.members)
                        coverage_by_signal[name] += 1
                    _record_claim(
                        connection, run_id=run_id, video_id=video.video_id,
                        bounds=(segment.start_frame, segment.end_frame),
                        signal=name, scope="segment", declared_scope=provider.scope,
                        claim=claim)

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
            videos_read=len(paths) - len(unreadable),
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
    """
    previous = [
        (video.video_id, int(start), int(end))
        for start, end in connection.execute(
            "SELECT start_frame, end_frame FROM segment WHERE video_id = ?",
            [video.video_id]).fetchall()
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


__all__ = ["IngestSummary", "ingest"]
