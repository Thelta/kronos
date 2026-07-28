from __future__ import annotations

from dataclasses import dataclass
import statistics

from .config import RAID_SKILL_CONFIG, RaidSkillConfig
from .raid import RaidSkillResult
from .session_aggregator import SceneObservation


@dataclass(frozen=True, slots=True)
class RaidSkillSelectionRecord:
    frame_index: int
    detection_index: int
    selected: bool
    x_slot: int | None
    rejection_reason: str | None
    raised_flag: bool
    raised_offset_ratio: float | None


@dataclass(frozen=True, slots=True)
class RaidSkillSelectionSummary:
    slot_centers: tuple[float, ...]
    cluster_tolerance: float
    selected_detection_count: int
    records: tuple[RaidSkillSelectionRecord, ...]


def select_stable_raid_skill_x_slots(
    observations: list[SceneObservation],
    config: RaidSkillConfig = RAID_SKILL_CONFIG,
) -> RaidSkillSelectionSummary:
    eligible: list[tuple[int, RaidSkillResult, float, float]] = []
    all_rows: list[tuple[int, RaidSkillResult]] = []
    for observation in observations:
        if observation.scene != "raid" or observation.raid is None:
            continue
        for skill in observation.raid.skills:
            all_rows.append((observation.frame_index, skill))
            skill.selected = False
            skill.x_slot = None
            skill.raised_flag = False
            skill.raised_offset_ratio = None
            if skill.empty_flag:
                skill.rejection_reason = "empty"
                continue
            center_x = (skill.box_xyxy[0] + skill.box_xyxy[2]) / 2.0
            width = skill.box_xyxy[2] - skill.box_xyxy[0]
            if width <= 0.0:
                skill.rejection_reason = "unpopular_x_position"
                continue
            skill.rejection_reason = "pending_x_slot"
            eligible.append((observation.frame_index, skill, center_x, width))

    if not eligible:
        return _selection_summary((), 0.0, all_rows)

    median_width = statistics.median(item[3] for item in eligible)
    tolerance = median_width * config.x_cluster_width_multiplier
    clusters: list[list[tuple[int, RaidSkillResult, float, float]]] = []
    for item in sorted(eligible, key=lambda value: value[2]):
        matching = [
            cluster
            for cluster in clusters
            if abs(item[2] - statistics.median(entry[2] for entry in cluster)) <= tolerance
        ]
        if matching:
            min(
                matching,
                key=lambda cluster: abs(
                    item[2] - statistics.median(entry[2] for entry in cluster)
                ),
            ).append(item)
        else:
            clusters.append([item])

    ranked_clusters = sorted(
        clusters,
        key=lambda cluster: (
            -len({entry[0] for entry in cluster}),
            -len(cluster),
            statistics.median(entry[2] for entry in cluster),
        ),
    )[: config.max_stable_x_slots]
    slot_centers = tuple(
        sorted(statistics.median(entry[2] for entry in cluster) for cluster in ranked_clusters)
    )

    per_frame_slot: dict[tuple[int, int], list[tuple[RaidSkillResult, float]]] = {}
    for frame_index, skill, center_x, _ in eligible:
        if not slot_centers:
            skill.rejection_reason = "unpopular_x_position"
            continue
        slot_index = min(
            range(len(slot_centers)),
            key=lambda index: abs(center_x - slot_centers[index]),
        )
        distance = abs(center_x - slot_centers[slot_index])
        if distance > tolerance:
            skill.rejection_reason = "unpopular_x_position"
            continue
        per_frame_slot.setdefault((frame_index, slot_index), []).append((skill, distance))

    for (_, slot_index), candidates in per_frame_slot.items():
        winner, _ = min(
            candidates,
            key=lambda item: (
                item[1],
                -item[0].yolo_confidence,
                -(item[0].similarity if item[0].similarity is not None else -1.0),
            ),
        )
        for skill, _ in candidates:
            skill.x_slot = slot_index
            if skill is winner:
                skill.selected = True
                skill.rejection_reason = None
            else:
                skill.rejection_reason = "duplicate_x_slot"

    _mark_raised_cards(observations, config)

    return _selection_summary(slot_centers, tolerance, all_rows)


def _mark_raised_cards(
    observations: list[SceneObservation],
    config: RaidSkillConfig,
) -> None:
    for observation in observations:
        if (
            observation.scene != "raid"
            or observation.raid is None
            or observation.raid.brightness_state != "dark"
        ):
            continue
        selected = [skill for skill in observation.raid.skills if skill.selected]
        if len(selected) < 2:
            continue
        ordered = sorted(selected, key=lambda skill: skill.box_xyxy[1])
        candidate = ordered[0]
        top_gap = ordered[1].box_xyxy[1] - candidate.box_xyxy[1]
        heights = [skill.box_xyxy[3] - skill.box_xyxy[1] for skill in selected]
        positive_heights = [height for height in heights if height > 0.0]
        if not positive_heights:
            continue
        offset_ratio = top_gap / statistics.median(positive_heights)
        if offset_ratio >= config.raised_card_top_offset_ratio:
            candidate.raised_flag = True
            candidate.raised_offset_ratio = offset_ratio


def retain_selected_raid_skills(observations: list[SceneObservation]) -> None:
    for observation in observations:
        if observation.scene == "raid" and observation.raid is not None:
            observation.raid.skills = [
                skill for skill in observation.raid.skills if skill.selected
            ]


def _selection_summary(
    slot_centers: tuple[float, ...],
    tolerance: float,
    all_rows: list[tuple[int, RaidSkillResult]],
) -> RaidSkillSelectionSummary:
    records = tuple(
        RaidSkillSelectionRecord(
            frame_index=frame_index,
            detection_index=skill.detection_index,
            selected=skill.selected,
            x_slot=skill.x_slot,
            rejection_reason=skill.rejection_reason,
            raised_flag=skill.raised_flag,
            raised_offset_ratio=skill.raised_offset_ratio,
        )
        for frame_index, skill in all_rows
    )
    return RaidSkillSelectionSummary(
        slot_centers=slot_centers,
        cluster_tolerance=tolerance,
        selected_detection_count=sum(record.selected for record in records),
        records=records,
    )


__all__ = [
    "RaidSkillSelectionRecord",
    "RaidSkillSelectionSummary",
    "retain_selected_raid_skills",
    "select_stable_raid_skill_x_slots",
]
