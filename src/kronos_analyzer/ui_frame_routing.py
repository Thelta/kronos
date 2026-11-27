"""Route frame-space UI detections into scene and panel reader inputs."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Iterable, Mapping, Sequence

if TYPE_CHECKING:
    from .inference_layers import Detection


Box = tuple[float, float, float, float]


@dataclass(frozen=True)
class ReaderPolicy:
    evidence: tuple[tuple[str, ...], ...]
    readers: Mapping[str, str]


@dataclass(frozen=True)
class PanelPolicy:
    layer: int
    readers: Mapping[str, str]
    suspend_scenes: frozenset[str] = frozenset()
    reader_regions: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class RoutingPolicy:
    scenes: Mapping[str, ReaderPolicy]
    panels: Mapping[str, PanelPolicy]
    blockers: frozenset[str]

    @classmethod
    def load(cls, path: Path) -> RoutingPolicy:
        config = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            scenes={
                name: ReaderPolicy(tuple(map(tuple, row["evidence"])), row["readers"])
                for name, row in config["scenes"].items()
            },
            panels={
                name: PanelPolicy(row["layer"], row["readers"], frozenset(row.get("suspend_scenes", ())),
                                  row.get("reader_regions", {}))
                for name, row in config["panels"].items()
            },
            blockers=frozenset(config["blockers"]),
        )


@dataclass(frozen=True)
class ReaderInput:
    reader: str
    detection: Detection


@dataclass(frozen=True)
class PanelObservation:
    detection: Detection
    inputs: tuple[ReaderInput, ...]


@dataclass(frozen=True)
class UIFrame:
    scene: str | None
    blocker: str | None
    scene_suspended: bool
    scene_inputs: tuple[ReaderInput, ...]
    panels: tuple[PanelObservation, ...]


def _intersects(left: Box, right: Box) -> bool:
    return max(left[0], right[0]) < min(left[2], right[2]) and max(left[1], right[1]) < min(left[3], right[3])


def _contains(outer: Box, inner: Box) -> bool:
    return outer[0] <= inner[0] and outer[1] <= inner[1] and outer[2] >= inner[2] and outer[3] >= inner[3]


def route_ui_frame(detections: Sequence[Detection], policy: RoutingPolicy) -> UIFrame:
    """Return reader inputs, with source-pixel boxes scoped to their owner.

    A higher-layer panel hides overlapping reader inputs. Overlapping panels
    at the same configured layer have ambiguous ownership in the overlap.
    """
    panels: list[tuple[Detection, PanelPolicy]] = []
    widgets: list[Detection] = []
    for detection in detections:
        panel_policy = policy.panels.get(detection.class_name)
        if panel_policy is None:
            widgets.append(detection)
        else:
            panels.append((detection, panel_policy))
    panels.sort(key=lambda entry: (entry[1].layer, entry[0].box, entry[0].class_name))

    outside_panels = tuple(
        widget for widget in widgets
        if not any(_intersects(widget.box, panel.box) for panel, _ in panels)
    )
    scene_evidence = {widget.class_name for widget in outside_panels}
    scene_evidence.update(panel.class_name for panel, _ in panels)
    blocker = next((name for name in sorted(policy.blockers) if name in scene_evidence), None)
    if blocker is not None:
        return UIFrame(None, blocker, True, (), tuple(PanelObservation(panel, ()) for panel, _ in panels))

    matched = [
        name for name, route in policy.scenes.items()
        if any(scene_evidence.issuperset(signature) for signature in route.evidence)
    ]
    scene = matched[0] if len(matched) == 1 else None
    suspended = scene is not None and any(scene in route.suspend_scenes for _, route in panels)
    scene_inputs = (
        _reader_inputs(outside_panels, policy.scenes[scene].readers)
        if scene is not None and not suspended else ()
    )

    panel_observations = []
    for index, (panel, route) in enumerate(panels):
        occluders = [
            other.box for other_index, (other, other_route) in enumerate(panels)
            if other_index != index and other_route.layer >= route.layer
            and _intersects(panel.box, other.box)
        ]
        visible = tuple(
            widget for widget in widgets
            if _contains(panel.box, widget.box)
            and not any(_intersects(widget.box, occluder) for occluder in occluders)
        )
        crops = tuple(
            job for job in sorted(_reader_inputs(visible, route.readers), key=lambda job: job.detection.box)
            if job.reader not in route.reader_regions or any(
                region.class_name == route.reader_regions[job.reader]
                and _contains(region.box, job.detection.box)
                for region in visible
            )
        )
        panel_observations.append(PanelObservation(panel, crops))
    return UIFrame(scene, None, suspended, scene_inputs, tuple(panel_observations))


def _reader_inputs(widgets: Iterable[Detection], readers: Mapping[str, str]) -> tuple[ReaderInput, ...]:
    return tuple(
        ReaderInput(readers[widget.class_name], widget)
        for widget in widgets if widget.class_name in readers
    )
