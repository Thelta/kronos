"""Read one L1 analysis artifact into the evidence every signal provider needs.

Strictly read-only: L1 is immutable and corrections never flow back into it.
Lifted from ``tools/roster_agreement.py`` and widened -- that script only needed
the two signals it scored, whereas review has to carry enough context for a
human to judge a claim, so raw readings, per-slot metadata and segment timing
travel alongside the aggregates.
"""

from __future__ import annotations

import json
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

import duckdb

from ..formation_frames import select_deployed_run


@dataclass(frozen=True, slots=True)
class SlotReading:
    """One student row observed on the formation screen, on one frame."""

    slot_index: int
    raw_name: str
    name: str
    level: str | None
    star_yellow: str | None
    star_blue: str | None


@dataclass(frozen=True, slots=True)
class SegmentEvidence:
    """Everything a provider may read about one team segment.

    ``attempt_seen``/``team_seen`` are recorded for debugging only. They are
    derived from segmentation logic that is known to be wrong, so nothing may
    key on them -- the stable key is ``(video_id, start_frame, end_frame)``.
    """

    video_id: str
    start_frame: int
    end_frame: int
    attempt_seen: int
    team_seen: int
    start_ms: int
    end_ms: int
    result_outcome: str | None
    transition_kind: str | None
    roster_json: str | None
    card_counts: Counter[str]
    card_confidence: dict[str, float]
    card_detection_total: int
    select_episode: tuple[int, int] | None
    select_episode_ms: tuple[int, int] | None
    # Frames in the episode that produced at least one student row. A slot seen
    # on 3 of 48 frames is almost certainly a detection artefact rather than a
    # seventh team member, and that is only visible against this denominator.
    select_frame_count: int
    slot_readings: dict[int, Counter[str]] = field(default_factory=dict)
    slot_details: dict[int, list[SlotReading]] = field(default_factory=dict)
    # Frames with student rows inside the deployed run that were dropped
    # because a slot showed "参加不可" (a squad that cannot be deployed). Not
    # counted in ``select_frame_count``. When this is non-zero and
    # ``slot_readings`` is empty, the select screen was seen but only ever
    # showed a used squad.
    ineligible_select_frames: int = 0
    # Frames with student rows outside the last continuous run of the deployed
    # 部隊 tab (another squad browsed, or the roster before an edit).
    outside_run_select_frames: int = 0
    # Selected tab of the deployed run; None when no frame's tab was read (or
    # the payloads predate tab detection) and the whole episode was pooled.
    deployed_squad: int | None = None

    @property
    def key(self) -> tuple[str, int, int]:
        return (self.video_id, self.start_frame, self.end_frame)


@dataclass(frozen=True, slots=True)
class VideoEvidence:
    video_id: str
    source_path: str
    analysis_created_at: str | None
    raid_boss: str | None
    video_path: str | None
    segments: tuple[SegmentEvidence, ...]
    # The L1 artifact this evidence was read from. Signals that need a table
    # this module does not pre-read -- thumbnail evidence, which is bulky and
    # only one provider wants it -- reopen the artifact themselves rather than
    # making every ingest pay for it. `source_path` is the *video* file and is
    # not a substitute.
    artifact_path: str = ""


def video_id_for(path: str | Path) -> str:
    """``<id>.analysis.duckdb`` -> ``<id>``."""
    name = Path(path).name
    for suffix in (".analysis.duckdb", ".duckdb"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return Path(path).stem


def _episodes(frames: list[int]) -> list[list[int]]:
    """Group sampled frame indices into contiguous visits to a scene.

    The sampling stride is unknown per video, so the gap limit is derived from
    the observed median gap rather than assumed.
    """
    if not frames:
        return []
    gaps = [b - a for a, b in zip(frames, frames[1:])]
    modal = statistics.median(gaps) if gaps else 1
    limit = max(modal * 5, modal + 2)
    grouped: list[list[int]] = []
    current = [frames[0]]
    for previous, following in zip(frames, frames[1:]):
        if following - previous > limit:
            grouped.append(current)
            current = []
        current.append(following)
    grouped.append(current)
    return grouped


def _table_names(connection: duckdb.DuckDBPyConnection) -> set[str]:
    return {
        row[0]
        for row in connection.execute(
            "select table_name from information_schema.tables").fetchall()
    }


def read_video(path: str | Path, *, card_margin: float = 0.0) -> VideoEvidence | None:
    """Read one analysis artifact, or ``None`` when it cannot be opened."""
    path = str(path)
    try:
        connection = duckdb.connect(path, read_only=True)
    except Exception:  # noqa: BLE001 - a corrupt artifact must not stop a corpus run
        return None
    try:
        return read_connection(connection, path, card_margin=card_margin)
    finally:
        connection.close()


def read_connection(connection: Any, path: str | Path, *, card_margin: float = 0.0) -> VideoEvidence | None:
    """:func:`read_video` on an already-open L1 connection; never writes.

    L1's own thumbnail association calls this mid-transaction, where opening a
    second handle on the same file is not possible.
    """
    path = str(path)
    tables = _table_names(connection)
    if "raid_team_segments" not in tables:
        return None
    has_cards = "skill_detections" in tables

    source_path = ""
    created_at = None
    raid_boss = None
    if "analysis_run" in tables:
        row = connection.execute(
            "select source_video_path, created_at, raid_boss from analysis_run"
        ).fetchone()
        if row is not None:
            source_path, created_at, raid_boss = row

    payloads: dict[int, dict[str, Any]] = {}
    frame_times: dict[int, int] = {}
    for frame_index, video_time_ms, raw in connection.execute(
        "select frame_index, video_time_ms, scene_payload_json from frame_events "
        "where scene = 'character_select' and scene_payload_json is not null "
        "order by frame_index").fetchall():
        try:
            payloads[int(frame_index)] = json.loads(raw)
        except Exception:  # noqa: BLE001 - a malformed payload is not fatal
            continue
        frame_times[int(frame_index)] = int(video_time_ms or 0)

    # A formation screen belongs to the team that starts after it, so the
    # last contiguous visit before a segment is the one that describes it.
    # Pooling every visit into one vote mixes teams together.
    episodes = [(episode[0], episode[-1]) for episode in _episodes(sorted(payloads))]

    segments: list[SegmentEvidence] = []
    for row in connection.execute(
        "select attempt_index, team_index, started_frame_index, ended_frame_index, "
        "started_video_time_ms, ended_video_time_ms, result_outcome, "
        "transition_kind, roster_json from raid_team_segments "
        "order by started_frame_index, ended_frame_index").fetchall():
        (attempt, team, start, end, start_ms, end_ms,
         outcome, transition, roster_json) = row
        start, end = int(start), int(end)

        cards: Counter[str] = Counter()
        confidence: dict[str, float] = {}
        if has_cards:
            for portrait, count, mean_similarity in connection.execute(
                "select character_id, count(*), avg(similarity) "
                "from skill_detections "
                "where frame_index between ? and ? "
                "  and character_id is not null "
                "  and coalesce(empty_flag, false) = false "
                "  and coalesce(similarity_margin, 0) >= ? "
                "group by character_id", [start, end, card_margin]).fetchall():
                cards[portrait] = int(count)
                confidence[portrait] = float(mean_similarity or 0.0)

        preceding = [bounds for bounds in episodes if bounds[1] <= start]
        episode = preceding[-1] if preceding else None
        slot_readings: dict[int, Counter[str]] = defaultdict(Counter)
        slot_details: dict[int, list[SlotReading]] = defaultdict(list)
        select_frames = 0
        ineligible_frames = 0
        outside_run_frames = 0
        deployed_squad = None
        if episode is not None:
            # Only the last continuous run of the deployed 部隊 tab is
            # pooled; badge-flagged frames inside it are dropped whole
            # (keeping their eligible slots would mix in a used squad).
            selection = select_deployed_run([
                {
                    "video_time_ms": frame_times.get(frame_index, 0),
                    "selected_squad": payloads[frame_index].get("selected_squad"),
                    "students": payloads[frame_index].get("students") or [],
                }
                for frame_index in range(episode[0], episode[1] + 1)
                if isinstance(payloads.get(frame_index), dict)
            ])
            ineligible_frames = selection.badge_dropped_count
            outside_run_frames = selection.outside_run_count
            deployed_squad = selection.deployed_squad
            for frame in selection.frames:
                students = frame["students"]
                frame_used = False
                for student in students:
                    raw_name = str(student.get("raw_name") or "").strip()
                    if not raw_name:
                        continue
                    frame_used = True
                    slot = int(student.get("slot_index") or 0)
                    slot_readings[slot][raw_name] += 1
                    slot_details[slot].append(SlotReading(
                        slot_index=slot,
                        raw_name=raw_name,
                        name=str(student.get("name") or "").strip(),
                        level=_optional_str(student.get("level")),
                        star_yellow=_optional_str(student.get("star_yellow")),
                        star_blue=_optional_str(student.get("star_blue")),
                    ))
                select_frames += int(frame_used)

        segments.append(SegmentEvidence(
            video_id=video_id_for(path),
            start_frame=start,
            end_frame=end,
            attempt_seen=int(attempt),
            team_seen=int(team),
            start_ms=int(start_ms or 0),
            end_ms=int(end_ms or 0),
            result_outcome=outcome,
            transition_kind=transition,
            roster_json=roster_json,
            card_counts=cards,
            card_confidence=confidence,
            card_detection_total=sum(cards.values()),
            select_episode=episode,
            select_episode_ms=(
                (frame_times.get(episode[0], 0), frame_times.get(episode[1], 0))
                if episode is not None else None
            ),
            select_frame_count=select_frames,
            slot_readings=dict(slot_readings),
            slot_details=dict(slot_details),
            ineligible_select_frames=ineligible_frames,
            outside_run_select_frames=outside_run_frames,
            deployed_squad=deployed_squad,
        ))

    return VideoEvidence(
        video_id=video_id_for(path),
        source_path=str(source_path or ""),
        analysis_created_at=created_at,
        raid_boss=raid_boss,
        video_path=str(source_path) if source_path else None,
        segments=tuple(segments),
        artifact_path=path,
    )


def iter_corpus(paths: list[str], *, card_margin: float = 0.0
                ) -> Iterator[tuple[str, VideoEvidence | None]]:
    for path in paths:
        yield path, read_video(path, card_margin=card_margin)


def _optional_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


__all__ = [
    "SegmentEvidence",
    "SlotReading",
    "VideoEvidence",
    "iter_corpus",
    "read_connection",
    "read_video",
    "video_id_for",
]
