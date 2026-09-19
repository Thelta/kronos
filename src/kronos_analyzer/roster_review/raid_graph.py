"""The video's normalized HP/cost timeline, computed when the graph is asked for.

Purely informational. The review page is about *who was on the team*; this graph
is the other half of the same footage -- how the fight actually went -- and the
owner wants to see it, not to correct anything from it. Nothing here writes.

Why compute at display time
---------------------------
``normalized_remaining_hp`` and ``hp_evidence_status`` are not stored anywhere.
They only exist as a by-product of :func:`aggregate_observations`, which repairs
OCR dropouts by carrying the last valid reading forward. On ``-LIGcctnwJg`` that
repair covers 772 of 2208 ticks: raw HP would draw a line full of holes and
would not say which parts were guessed. Persisting the normalizer output would
mean a third artifact to keep in step with two databases that already exist, for
a page the owner opens once per video, so it is recomputed instead -- measured
at 3.5s typical and 8.4s worst case over the 147-video corpus.

There is deliberately no cache. The owner asked for none: they rarely reopen the
same video's graph, and a cache would spend memory and code on a hit rate of
approximately zero.

Connections and the boss timer
------------------------------
The analysis artifact is a different database from the review store, opened
read-only by :func:`load_video_analysis` on its own connection. It must NOT be
routed through the review server's single connection and lock -- an 8-second
hold there would block every verdict save on the page while the graph computes.

``RaidNormalizationConfig.timer_max_ms`` defaults to 270s, which is the *longest*
raid timer in the catalog, not a universal one. Every video in this corpus is
"Slumpia: Goz" at 240s, and feeding the normalizer 270s would let it accept
timer readings 30 seconds past the real start of the fight. The value is taken
from the artifact's own ``analysis_run.raid_timer_max_ms`` (all 147 files carry
it), falling back to the review store's boss label and only then to the default.

Concurrency
-----------
:data:`_COMPUTE_SLOTS` caps how many normalizer runs are in flight at once. The
work is single-threaded CPU with no cancellation point, so a reviewer opening
six videos in six tabs would otherwise put six full runs on the box at the same
time and make all six slower than doing them in turn. Requests over the cap wait
their turn. Abandonment cannot be detected mid-run -- the normalizer offers
nowhere to check -- so an abandoned request still finishes computing and then
fails to write to a closed socket, which the caller swallows.
"""

from __future__ import annotations

import html
import json
import math
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# The template is the same standalone document ``tools/generate_raid_graph.py``
# renders, reused verbatim so the two consumers cannot drift apart. It lives
# outside the package because it belongs to that tool; the review server only
# ever runs from the source checkout (it reads ``outputs/`` by relative path),
# so walking up to the repository root is sound here.
TEMPLATE_PATH = (
    Path(__file__).resolve().parents[3] / "tools" / "templates"
    / "raid_hp_cost_graph.html"
)

# Two, not one: a second reviewer tab should not sit behind a full run, and not
# more, because each run is a saturated core for several seconds.
_COMPUTE_SLOTS = threading.BoundedSemaphore(2)

# Longest timer in the raid boss catalog; only reached when neither the artifact
# nor the review store names a boss.
_FALLBACK_TIMER_MAX_MS = 270_000


@dataclass(frozen=True, slots=True)
class RaidGraph:
    """One video's timeline ticks, in the column order the template expects.

    ``rows`` mirrors the ``timeline_ticks`` projection of the Plana-stats
    generator exactly -- ``(timer_ms, frame_index, attempt_index, team_index,
    normalized_remaining_hp, cost, hp_evidence_status, timer_text)`` -- so the
    same template renders both without a translation layer on either side.

    Appended columns contain raw gauge cost, resolved cost source and reason,
    raw badge cost, and logical sequence id. The template also accepts legacy
    eight-column rows. The cost at index 5 uses the shared correction policy.
    """

    video_id: str
    timer_max_ms: int
    raid_boss: str | None
    rows: tuple[tuple[Any, ...], ...]
    warnings: tuple[str, ...] = ()

    @property
    def status_counts(self) -> dict[str, int]:
        """Ticks per ``hp_evidence_status``, for the caption above the graph."""
        counts: dict[str, int] = {}
        for row in self.rows:
            key = str(row[6]) if row[6] else "unknown"
            counts[key] = counts.get(key, 0) + 1
        return counts


class RaidGraphError(RuntimeError):
    """Raised when a video cannot produce a graph; rendered as a message."""


def _timer_max_ms(artifact_value: int | None, raid_boss: str | None) -> int:
    if artifact_value and artifact_value > 0:
        return int(artifact_value)
    if raid_boss:
        # Late import: the catalog reads a packaged JSON file, and the common
        # path never needs it because every artifact carries the value already.
        from ..raid_boss_catalog import resolve_raid_boss

        try:
            return resolve_raid_boss(raid_boss).timer_max_ms
        except ValueError:
            pass
    return _FALLBACK_TIMER_MAX_MS


def compute_graph(
    analysis_path: str | Path,
    *,
    video_id: str,
    raid_boss: str | None = None,
    reviewed_rosters: dict[tuple[int, int], tuple[str, ...]] | None = None,
    sequences: dict[tuple[int, int], Any] | None = None,
) -> RaidGraph:
    """Run the normalizer over one analysis artifact and project its timeline.

    Slow by nature (seconds). Never call this while holding the review store's
    lock -- see the module docstring.
    """
    path = Path(analysis_path)
    if not path.is_file():
        raise RaidGraphError(f"no analysis artifact at {path}")

    # Imported here rather than at module import time: these pull in the whole
    # analysis stack, and ``review-serve`` should not pay for it on a page that
    # never asks for a graph.
    from ..analysis_reader import load_video_analysis
    from ..phase_normalization import (
        RaidNormalizationConfig,
        aggregate_observations,
    )
    from ..downstream import apply_cost_corrections

    with _COMPUTE_SLOTS:
        # Preserve authoritative team boundaries and resolved timers shared by
        # review and export. HP/cost are re-derived from their raw evidence.
        loaded = load_video_analysis(path)
        config = RaidNormalizationConfig(
            timer_max_ms=_timer_max_ms(
                loaded.raid_timer_max_ms, loaded.raid_boss or raid_boss))
        summaries = aggregate_observations(
            loaded.observations, normalization_config=config)
        apply_cost_corrections(loaded.observations, summaries,
                               reviewed_rosters=reviewed_rosters,
                               raid_boss=loaded.raid_boss or raid_boss)

    from ..hp_continuity import assess_team_continuity
    previous_teams: dict[str, Any] = {}
    warnings = []
    rows: list[tuple[Any, ...]] = []
    for summary in summaries:
        for team in summary.teams:
            sequence = (sequences or {}).get((team.started_at_frame_index, team.ended_at_frame_index))
            sequence_id = sequence.sequence_id if sequence else f"attempt:{summary.attempt_index}"
            previous = previous_teams.get(sequence_id)
            if previous is not None:
                assessment = assess_team_continuity(previous, team)
                if assessment.warning:
                    warnings.append(assessment.warning)
            previous_teams[sequence_id] = team
            for tick in team.raid_timeline:
                if tick.raid_timer_ms is None:
                    # The template lays segments out along the countdown, so a
                    # tick with no resolved timer has nowhere to sit. Dropped
                    # for the same reason the generator's SQL drops them.
                    continue
                rows.append((
                    int(tick.raid_timer_ms),
                    int(tick.frame_index),
                    int(summary.attempt_index),
                    int(team.segment_index),
                    None if tick.boss_remaining_hp is None
                    else int(tick.boss_remaining_hp),
                    tick.cost_resolved,
                    tick.hp_evidence_status,
                    tick.raid_timer_text or "",
                    None if tick.cost_gauge_raw is None
                    else float(tick.cost_gauge_raw),
                    tick.cost_source,
                    tick.cost_correction_reason,
                    tick.cost,
                    sequence_id,
                ))
    rows.sort(key=lambda row: row[1])
    return RaidGraph(
        video_id=video_id,
        timer_max_ms=config.timer_max_ms,
        raid_boss=loaded.raid_boss or raid_boss,
        rows=tuple(rows),
        warnings=tuple(warnings),
    )


def _nice_hp_ceiling(maximum: int) -> int:
    # Same rounding the generator uses, so an axis drawn here and one drawn by
    # the tool for the same video agree.
    if maximum <= 0:
        return 1
    magnitude = 10 ** max(0, math.floor(math.log10(maximum)) - 1)
    return int(math.ceil(maximum / magnitude) * magnitude)


def _script_json(value: Any) -> str:
    # Prevent database text from ending the script element.
    return json.dumps(
        value, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")


def _template() -> str:
    return TEMPLATE_PATH.read_text(encoding="utf-8")


def render_document(graph: RaidGraph) -> str:
    """The standalone graph document for one video, ready to serve.

    Standalone rather than a fragment spliced into the review page: the template
    styles ``body``, ``main``, ``h1`` and bare ``text``, so inlining it would
    restyle the review page around it. Served into an iframe instead, which is
    also what makes the graph arrive after the page rather than with it.
    """
    hp_values = [int(row[4]) for row in graph.rows if row[4] is not None]
    if not graph.rows:
        raise RaidGraphError("this video has no raid ticks with a resolved timer")
    if not hp_values:
        raise RaidGraphError("this video has no normalized HP readings")
    cost_values = [float(row[5]) for row in graph.rows if row[5] is not None]
    # The gauge is a float on the same axis as the integer cost, so the axis has
    # to cover both or the gauge line would be clipped where the two disagree.
    # Floor/ceil rather than the raw floats: the axis ticks are integers.
    gauge_values = [float(row[8]) for row in graph.rows if row[8] is not None]
    axis_values: list[int] = [*cost_values]
    if gauge_values:
        axis_values.append(math.floor(min(gauge_values)))
        axis_values.append(math.ceil(max(gauge_values)))
    counts = graph.status_counts
    summary = " · ".join(
        f"{count:,} {status.replace('_', ' ')}"
        for status, count in sorted(counts.items(), key=lambda item: -item[1]))

    config = {
        "title": f"{graph.video_id} — remaining HP and cost",
        "description": (
            "Chronological team segments plotted against their descending "
            "in-game raid timers. Hover over the graph to inspect individual "
            "timeline ticks."
        ) + (" Boundary checks: " + " · ".join(graph.warnings) if graph.warnings else ""),
        "videoId": graph.video_id,
        # Stands in for the generator's database filename: what the reader wants
        # to know here is the boss and how much of the HP line was repaired.
        "database": f"{graph.raid_boss or 'unknown boss'} · {summary}",
        "hpMaximum": _nice_hp_ceiling(max(hp_values)),
        "costMinimum": math.floor(min([-5, *axis_values])),
        "costMaximum": math.ceil(max([11, *axis_values])),
        "timerMaximumMs": graph.timer_max_ms,
    }
    document = _template()
    document = document.replace("__CHART_CONFIG__", _script_json(config))
    document = document.replace("__CHART_DATA__", _script_json(
        [list(row) for row in graph.rows]))
    return document


def render_message(video_id: str, message: str) -> str:
    """A standalone page saying why there is no graph.

    The iframe always gets a well-formed document: a video with too little raid
    footage to plot has to read as "nothing to draw", not as a broken frame.
    """
    return (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        f"<title>{html.escape(video_id)} — no graph</title><style>"
        ":root{color-scheme:light dark}"
        "body{margin:0;padding:1rem;font:14px/1.5 system-ui,sans-serif;"
        "color:#8a8a8a}</style></head><body>"
        f"<p>no HP/cost graph for <strong>{html.escape(video_id)}</strong> — "
        f"{html.escape(message)}</p></body></html>"
    )


__all__ = [
    "RaidGraph",
    "RaidGraphError",
    "compute_graph",
    "render_document",
    "render_message",
]
