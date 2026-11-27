from __future__ import annotations

from dataclasses import dataclass, replace
import itertools
import math
from typing import Any, Literal, Sequence

from .character_prediction import CharacterCardPredictor, star_state_color_value, star_state_label
from .character_recognition import CharacterRecognizer
from .inference_layers import Detection, YOLOModelLayer


SlotState = Literal["recognized", "empty", "unresolved", "missing"]
DetectionStrength = Literal["anchor", "recovered"]


@dataclass(frozen=True, slots=True)
class ThumbnailRosterConfig:
    proposal_confidence: float = 0.05
    anchor_confidence: float = 0.25
    nms_iou_threshold: float = 0.50
    expected_team_size: int = 6
    minimum_row_anchors: int = 3
    row_center_tolerance_ratio: float = 0.50
    minimum_size_ratio: float = 0.55
    maximum_size_ratio: float = 1.80
    column_gap_ratio: float = 1.60
    slot_center_tolerance_ratio: float = 0.35
    minimum_similarity: float = 0.45
    minimum_similarity_margin: float = 0.12
    empty_probability_threshold: float = 0.50
    retry_on_failed_layout_canvas: bool = False
    fallback_canvas_width: int = 1920
    fallback_canvas_height: int = 1080
    fallback_canvas_fill_value: int = 0

    def __post_init__(self) -> None:
        for name in (
            "proposal_confidence",
            "anchor_confidence",
            "nms_iou_threshold",
            "empty_probability_threshold",
        ):
            value = float(getattr(self, name))
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1")
        if self.proposal_confidence > self.anchor_confidence:
            raise ValueError("proposal_confidence must not exceed anchor_confidence")
        if self.expected_team_size <= 1:
            raise ValueError("expected_team_size must be greater than one")
        if not 2 <= self.minimum_row_anchors <= self.expected_team_size:
            raise ValueError("minimum_row_anchors must be between two and expected_team_size")
        if self.row_center_tolerance_ratio <= 0.0:
            raise ValueError("row_center_tolerance_ratio must be positive")
        if not 0.0 < self.minimum_size_ratio <= 1.0:
            raise ValueError("minimum_size_ratio must be in (0, 1]")
        if self.maximum_size_ratio < 1.0:
            raise ValueError("maximum_size_ratio must be at least one")
        if self.column_gap_ratio <= 0.0:
            raise ValueError("column_gap_ratio must be positive")
        if self.slot_center_tolerance_ratio <= 0.0:
            raise ValueError("slot_center_tolerance_ratio must be positive")
        for name in ("minimum_similarity", "minimum_similarity_margin"):
            value = float(getattr(self, name))
            if not -1.0 <= value <= 1.0:
                raise ValueError(f"{name} must be between -1 and 1")
        if self.fallback_canvas_width <= 0 or self.fallback_canvas_height <= 0:
            raise ValueError("fallback canvas dimensions must be positive")
        if not 0 <= self.fallback_canvas_fill_value <= 255:
            raise ValueError("fallback_canvas_fill_value must be between 0 and 255")


@dataclass(frozen=True, slots=True)
class ThumbnailPortraitCandidate:
    detection_index: int
    box: tuple[float, float, float, float]
    confidence: float

    @property
    def center_x(self) -> float:
        return (self.box[0] + self.box[2]) * 0.5

    @property
    def center_y(self) -> float:
        return (self.box[1] + self.box[3]) * 0.5

    @property
    def width(self) -> float:
        return self.box[2] - self.box[0]

    @property
    def height(self) -> float:
        return self.box[3] - self.box[1]


@dataclass(frozen=True, slots=True)
class ThumbnailRecognitionMatch:
    rank: int
    character_id: str
    similarity: float


@dataclass(frozen=True, slots=True)
class ThumbnailStarStatePrediction:
    rank: int
    state: str
    probability: float


@dataclass(frozen=True, slots=True)
class ThumbnailRosterSlot:
    slot_index: int
    state: SlotState
    detection_strength: DetectionStrength | None
    box: tuple[int, int, int, int] | None
    yolo_confidence: float | None
    empty_probability: float | None = None
    character_id: str | None = None
    similarity: float | None = None
    similarity_margin: float | None = None
    accepted: bool = False
    rejection_reason: str | None = None
    top_matches: tuple[ThumbnailRecognitionMatch, ...] = ()
    detection_index: int | None = None
    star_state: str | None = None
    star_color: str | None = None
    star_value: int | None = None
    star_confidence: float | None = None
    star_margin: float | None = None
    star_predictions: tuple[ThumbnailStarStatePrediction, ...] = ()


@dataclass(frozen=True, slots=True)
class ThumbnailTeam:
    row_index: int
    column_index: int
    bounds: tuple[float, float, float, float]
    slots: tuple[ThumbnailRosterSlot, ...]


@dataclass(frozen=True, slots=True)
class ThumbnailRosterResult:
    image_width: int
    image_height: int
    yolo_fallback_attempted: bool
    normal_raw_detection_count: int
    normal_proposal_count: int
    raw_detection_count: int
    proposal_count: int
    nms_count: int
    proposals: tuple[ThumbnailPortraitCandidate, ...]
    nms_candidates: tuple[ThumbnailPortraitCandidate, ...]
    teams: tuple[ThumbnailTeam, ...]


@dataclass(frozen=True, slots=True)
class _TeamLayout:
    row_index: int
    column_index: int
    bounds: tuple[float, float, float, float]
    slots: tuple[ThumbnailPortraitCandidate | None, ...]


class ThumbnailRosterAnalyzer:
    def __init__(
        self,
        detector: YOLOModelLayer,
        predictor: CharacterCardPredictor,
        recognizer: CharacterRecognizer,
        config: ThumbnailRosterConfig | None = None,
    ) -> None:
        self.detector = detector
        self.predictor = predictor
        self.recognizer = recognizer
        self.config = config or ThumbnailRosterConfig()

    def analyze(self, image: Any) -> ThumbnailRosterResult:
        import numpy as np

        if not isinstance(image, np.ndarray) or image.dtype != np.uint8:
            raise TypeError("Thumbnail roster input must be a uint8 numpy array")
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("Thumbnail roster input must be an OpenCV BGR image")
        normal_detections = self.detector.predict(image)
        normal_proposals = portrait_candidates(normal_detections, self.config)
        normal_selected = non_maximum_suppression(
            normal_proposals,
            self.config.nms_iou_threshold,
        )
        normal_layouts = reconstruct_team_layouts(normal_selected, self.config)
        detections = normal_detections
        proposals = normal_proposals
        selected = normal_selected
        layouts = normal_layouts
        fallback_attempted = False
        if self.config.retry_on_failed_layout_canvas and not normal_layouts:
            fallback_attempted = True
            detections = _predict_on_centered_fallback_canvas(
                self.detector,
                image,
                self.config,
            )
            proposals = portrait_candidates(detections, self.config)
            selected = non_maximum_suppression(
                proposals,
                self.config.nms_iou_threshold,
            )
            layouts = reconstruct_team_layouts(selected, self.config)
        teams = self._recognize_layouts(image, layouts)
        return ThumbnailRosterResult(
            image_width=int(image.shape[1]),
            image_height=int(image.shape[0]),
            yolo_fallback_attempted=fallback_attempted,
            normal_raw_detection_count=len(normal_detections),
            normal_proposal_count=len(normal_proposals),
            raw_detection_count=len(detections),
            proposal_count=len(proposals),
            nms_count=len(selected),
            proposals=proposals,
            nms_candidates=selected,
            teams=teams,
        )

    def _recognize_layouts(
        self,
        image: Any,
        layouts: tuple[_TeamLayout, ...],
    ) -> tuple[ThumbnailTeam, ...]:
        pending: list[tuple[int, int, ThumbnailPortraitCandidate, tuple[int, int, int, int]]] = []
        output_slots: list[list[ThumbnailRosterSlot]] = []
        for team_index, layout in enumerate(layouts):
            team_slots: list[ThumbnailRosterSlot] = []
            for slot_index, candidate in enumerate(layout.slots):
                if candidate is None:
                    team_slots.append(
                        ThumbnailRosterSlot(
                            slot_index=slot_index,
                            state="missing",
                            detection_strength=None,
                            box=None,
                            yolo_confidence=None,
                            rejection_reason="no_aligned_detection",
                        )
                    )
                    continue
                box = _integer_box(candidate.box, image.shape[1], image.shape[0])
                strength: DetectionStrength = (
                    "anchor"
                    if candidate.confidence >= self.config.anchor_confidence
                    else "recovered"
                )
                team_slots.append(
                    ThumbnailRosterSlot(
                        slot_index=slot_index,
                        state="unresolved",
                        detection_strength=strength,
                        box=box,
                        yolo_confidence=candidate.confidence,
                        detection_index=candidate.detection_index,
                    )
                )
                pending.append((team_index, slot_index, candidate, box))
            output_slots.append(team_slots)

        if pending:
            crops = [
                image[box[1] : box[3], box[0] : box[2]].copy()
                for _, _, _, box in pending
            ]
            prediction = self.predictor.predict_batch(crops)
            recognitions = self.recognizer.recognize_embeddings(prediction.embeddings)
            for batch_index, ((team_index, slot_index, _, _), recognition) in enumerate(
                zip(pending, recognitions, strict=True)
            ):
                empty_probability = float(prediction.empty_probabilities[batch_index])
                previous = output_slots[team_index][slot_index]
                if empty_probability >= self.config.empty_probability_threshold:
                    output_slots[team_index][slot_index] = replace(
                        previous,
                        state="empty",
                        empty_probability=empty_probability,
                        accepted=True,
                    )
                    continue
                margin = recognition.similarity_margin
                (
                    star_state,
                    star_color,
                    star_value,
                    star_confidence,
                    star_margin,
                    star_predictions,
                ) = _decode_star_state(
                    prediction.star_state_probabilities[batch_index]
                )
                rejection_reason = _recognition_rejection_reason(
                    recognition.similarity,
                    margin,
                    self.config,
                )
                output_slots[team_index][slot_index] = replace(
                    previous,
                    state="recognized" if rejection_reason is None else "unresolved",
                    empty_probability=empty_probability,
                    character_id=recognition.character_id,
                    similarity=recognition.similarity,
                    similarity_margin=margin,
                    accepted=rejection_reason is None,
                    rejection_reason=rejection_reason,
                    star_state=star_state,
                    star_color=star_color,
                    star_value=star_value,
                    star_confidence=star_confidence,
                    star_margin=star_margin,
                    star_predictions=star_predictions,
                    top_matches=tuple(
                        ThumbnailRecognitionMatch(
                            rank=match.rank,
                            character_id=match.character_id,
                            similarity=match.similarity,
                        )
                        for match in recognition.top_matches
                    ),
                )

        return tuple(
            ThumbnailTeam(
                row_index=layout.row_index,
                column_index=layout.column_index,
                bounds=layout.bounds,
                slots=tuple(output_slots[index]),
            )
            for index, layout in enumerate(layouts)
        )


def portrait_candidates(
    detections: Sequence[Detection],
    config: ThumbnailRosterConfig,
) -> tuple[ThumbnailPortraitCandidate, ...]:
    candidates = []
    for index, detection in enumerate(detections):
        if detection.class_name != "portrait":
            continue
        if detection.confidence < config.proposal_confidence:
            continue
        candidates.append(
            ThumbnailPortraitCandidate(
                detection_index=index,
                box=detection.box,
                confidence=detection.confidence,
            )
        )
    return tuple(candidates)


def _predict_on_centered_fallback_canvas(
    detector: YOLOModelLayer,
    image: Any,
    config: ThumbnailRosterConfig,
) -> tuple[Detection, ...]:
    import cv2
    import numpy as np

    image_height, image_width = image.shape[:2]
    scale = min(
        1.0,
        config.fallback_canvas_width / image_width,
        config.fallback_canvas_height / image_height,
    )
    if scale < 1.0:
        placed_width = max(1, int(round(image_width * scale)))
        placed_height = max(1, int(round(image_height * scale)))
        placed = cv2.resize(
            image,
            (placed_width, placed_height),
            interpolation=cv2.INTER_AREA,
        )
    else:
        placed_width = image_width
        placed_height = image_height
        placed = image

    offset_x = (config.fallback_canvas_width - placed_width) // 2
    offset_y = (config.fallback_canvas_height - placed_height) // 2
    canvas = np.full(
        (
            config.fallback_canvas_height,
            config.fallback_canvas_width,
            3,
        ),
        config.fallback_canvas_fill_value,
        dtype=np.uint8,
    )
    canvas[
        offset_y : offset_y + placed_height,
        offset_x : offset_x + placed_width,
    ] = placed

    restored: list[Detection] = []
    for detection in detector.predict(canvas):
        x1 = _clip((detection.x1 - offset_x) / scale, 0.0, float(image_width))
        y1 = _clip((detection.y1 - offset_y) / scale, 0.0, float(image_height))
        x2 = _clip((detection.x2 - offset_x) / scale, 0.0, float(image_width))
        y2 = _clip((detection.y2 - offset_y) / scale, 0.0, float(image_height))
        if x2 <= x1 or y2 <= y1:
            continue
        restored.append(
            Detection(
                x1=x1,
                y1=y1,
                x2=x2,
                y2=y2,
                confidence=detection.confidence,
                class_id=detection.class_id,
                class_name=detection.class_name,
            )
        )
    return tuple(restored)


def non_maximum_suppression(
    candidates: Sequence[ThumbnailPortraitCandidate],
    iou_threshold: float,
) -> tuple[ThumbnailPortraitCandidate, ...]:
    if not 0.0 <= iou_threshold <= 1.0:
        raise ValueError("iou_threshold must be between 0 and 1")
    kept: list[ThumbnailPortraitCandidate] = []
    for candidate in sorted(candidates, key=lambda item: item.confidence, reverse=True):
        if all(_box_iou(candidate.box, existing.box) < iou_threshold for existing in kept):
            kept.append(candidate)
    return tuple(
        sorted(kept, key=lambda item: (item.center_y, item.center_x))
    )


def reconstruct_team_layouts(
    candidates: Sequence[ThumbnailPortraitCandidate],
    config: ThumbnailRosterConfig,
) -> tuple[_TeamLayout, ...]:
    anchors = [
        candidate
        for candidate in candidates
        if candidate.confidence >= config.anchor_confidence
    ]
    bands = _cluster_anchor_bands(anchors, config)
    if not bands:
        return ()

    assigned: dict[int, list[ThumbnailPortraitCandidate]] = {
        index: list(band) for index, band in enumerate(bands)
    }
    anchor_ids = {candidate.detection_index for candidate in anchors}
    for candidate in candidates:
        if candidate.detection_index in anchor_ids:
            continue
        compatible = [
            (index, _band_distance(candidate, band))
            for index, band in enumerate(bands)
            if _candidate_matches_band(candidate, band, config)
        ]
        if compatible:
            band_index = min(compatible, key=lambda item: item[1])[0]
            assigned[band_index].append(candidate)

    layouts: list[_TeamLayout] = []
    for row_index, band in enumerate(bands):
        groups = _split_column_groups(assigned[row_index], config)
        column_index = 0
        for group in groups:
            layout = _build_team_layout(row_index, column_index, group, config)
            if layout is None:
                continue
            layouts.append(layout)
            column_index += 1
    return tuple(layouts)


def _cluster_anchor_bands(
    anchors: Sequence[ThumbnailPortraitCandidate],
    config: ThumbnailRosterConfig,
) -> list[list[ThumbnailPortraitCandidate]]:
    bands: list[list[ThumbnailPortraitCandidate]] = []
    for anchor in sorted(anchors, key=lambda item: (item.center_y, item.center_x)):
        compatible = [
            (index, _band_distance(anchor, band))
            for index, band in enumerate(bands)
            if _candidate_matches_band(anchor, band, config)
        ]
        if compatible:
            index = min(compatible, key=lambda item: item[1])[0]
            bands[index].append(anchor)
        else:
            bands.append([anchor])
    return [
        sorted(band, key=lambda item: item.center_x)
        for band in bands
        if len(band) >= config.minimum_row_anchors
    ]


def _candidate_matches_band(
    candidate: ThumbnailPortraitCandidate,
    band: Sequence[ThumbnailPortraitCandidate],
    config: ThumbnailRosterConfig,
) -> bool:
    heights = [item.height for item in band]
    widths = [item.width for item in band]
    center_y = _median([item.center_y for item in band])
    height = _median(heights)
    width = _median(widths)
    if abs(candidate.center_y - center_y) > height * config.row_center_tolerance_ratio:
        return False
    return (
        config.minimum_size_ratio <= candidate.height / height <= config.maximum_size_ratio
        and config.minimum_size_ratio <= candidate.width / width <= config.maximum_size_ratio
    )


def _band_distance(
    candidate: ThumbnailPortraitCandidate,
    band: Sequence[ThumbnailPortraitCandidate],
) -> float:
    height = max(1.0, _median([item.height for item in band]))
    return abs(candidate.center_y - _median([item.center_y for item in band])) / height


def _split_column_groups(
    candidates: Sequence[ThumbnailPortraitCandidate],
    config: ThumbnailRosterConfig,
) -> list[list[ThumbnailPortraitCandidate]]:
    if not candidates:
        return []
    ordered = sorted(candidates, key=lambda item: item.center_x)
    median_width = max(1.0, _median([candidate.width for candidate in ordered]))
    groups: list[list[ThumbnailPortraitCandidate]] = [[ordered[0]]]
    for previous, candidate in zip(ordered, ordered[1:]):
        edge_gap = candidate.box[0] - previous.box[2]
        if edge_gap > median_width * config.column_gap_ratio:
            groups.append([candidate])
        else:
            groups[-1].append(candidate)

    split: list[list[ThumbnailPortraitCandidate]] = []
    for group in groups:
        if len(group) <= config.expected_team_size:
            split.append(group)
            continue
        for start in range(0, len(group), config.expected_team_size):
            split.append(group[start : start + config.expected_team_size])
    return split


def _build_team_layout(
    row_index: int,
    column_index: int,
    candidates: Sequence[ThumbnailPortraitCandidate],
    config: ThumbnailRosterConfig,
) -> _TeamLayout | None:
    anchors = sorted(
        (
            candidate
            for candidate in candidates
            if candidate.confidence >= config.anchor_confidence
        ),
        key=lambda item: item.center_x,
    )
    if len(anchors) < config.minimum_row_anchors:
        return None
    weak_candidates = [
        candidate
        for candidate in candidates
        if candidate.confidence < config.anchor_confidence
    ]
    lattice = _fit_slot_lattice(
        anchors,
        config.expected_team_size,
        weak_candidates=weak_candidates,
        slot_center_tolerance_ratio=config.slot_center_tolerance_ratio,
    )
    if lattice is None:
        return None
    origin, pitch, anchor_slots = lattice
    slots: list[ThumbnailPortraitCandidate | None] = [None] * config.expected_team_size
    for candidate, slot_index in zip(anchors, anchor_slots, strict=True):
        slots[slot_index] = candidate

    median_width = max(1.0, _median([candidate.width for candidate in anchors]))
    median_height = max(1.0, _median([candidate.height for candidate in anchors]))
    median_y = _median([candidate.center_y for candidate in anchors])
    for candidate in sorted(candidates, key=lambda item: item.confidence, reverse=True):
        if candidate.confidence >= config.anchor_confidence:
            continue
        if not (
            config.minimum_size_ratio
            <= candidate.width / median_width
            <= config.maximum_size_ratio
            and config.minimum_size_ratio
            <= candidate.height / median_height
            <= config.maximum_size_ratio
        ):
            continue
        if abs(candidate.center_y - median_y) > (
            median_height * config.row_center_tolerance_ratio
        ):
            continue
        nearest_slot = min(
            range(config.expected_team_size),
            key=lambda index: abs(candidate.center_x - (origin + pitch * index)),
        )
        if slots[nearest_slot] is not None:
            continue
        if abs(candidate.center_x - (origin + pitch * nearest_slot)) > (
            pitch * config.slot_center_tolerance_ratio
        ):
            continue
        slots[nearest_slot] = candidate

    predicted_left = origin - median_width * 0.5
    predicted_right = origin + pitch * (config.expected_team_size - 1) + median_width * 0.5
    bounds = (
        predicted_left,
        median_y - median_height * 0.5,
        predicted_right,
        median_y + median_height * 0.5,
    )
    return _TeamLayout(
        row_index=row_index,
        column_index=column_index,
        bounds=bounds,
        slots=tuple(slots),
    )


def _fit_slot_lattice(
    anchors: Sequence[ThumbnailPortraitCandidate],
    slot_count: int,
    *,
    weak_candidates: Sequence[ThumbnailPortraitCandidate] = (),
    slot_center_tolerance_ratio: float = 0.35,
) -> tuple[float, float, tuple[int, ...]] | None:
    if len(anchors) < 2 or len(anchors) > slot_count:
        return None
    centers = [candidate.center_x for candidate in anchors]
    median_width = max(1.0, _median([candidate.width for candidate in anchors]))
    best: tuple[float, float, tuple[int, ...], int, float] | None = None
    for assignment in itertools.combinations(range(slot_count), len(centers)):
        origin, pitch = _linear_fit(assignment, centers)
        if pitch < median_width * 0.55 or pitch > median_width * 2.50:
            continue
        residual = math.sqrt(
            sum(
                (center - (origin + pitch * slot)) ** 2
                for center, slot in zip(centers, assignment, strict=True)
            )
            / len(centers)
        )
        normalized = residual / median_width
        occupied = set(assignment)
        supported_slots: set[int] = set()
        for candidate in weak_candidates:
            nearest_slot = min(
                range(slot_count),
                key=lambda index: abs(candidate.center_x - (origin + pitch * index)),
            )
            if nearest_slot in occupied:
                continue
            if abs(candidate.center_x - (origin + pitch * nearest_slot)) <= (
                pitch * slot_center_tolerance_ratio
            ):
                supported_slots.add(nearest_slot)
        support_count = len(supported_slots)
        if best is None or (-support_count, normalized) < (-best[3], best[4]):
            best = origin, pitch, assignment, support_count, normalized
    if best is None:
        return None
    return best[0], best[1], best[2]


def _linear_fit(
    slots: Sequence[int],
    centers: Sequence[float],
) -> tuple[float, float]:
    slot_mean = sum(slots) / len(slots)
    center_mean = sum(centers) / len(centers)
    variance = sum((slot - slot_mean) ** 2 for slot in slots)
    if variance <= 0.0:
        return center_mean, 0.0
    pitch = sum(
        (slot - slot_mean) * (center - center_mean)
        for slot, center in zip(slots, centers, strict=True)
    ) / variance
    return center_mean - pitch * slot_mean, pitch


def _recognition_rejection_reason(
    similarity: float,
    margin: float | None,
    config: ThumbnailRosterConfig,
) -> str | None:
    if similarity < config.minimum_similarity:
        return "similarity_below_threshold"
    if margin is None:
        return "similarity_margin_unavailable"
    if margin < config.minimum_similarity_margin:
        return "similarity_margin_below_threshold"
    return None


def _decode_star_state(
    probabilities: Any,
) -> tuple[
    str,
    str | None,
    int | None,
    float,
    float,
    tuple[ThumbnailStarStatePrediction, ...],
]:
    values = [float(value) for value in probabilities]
    ranked = sorted(range(len(values)), key=values.__getitem__, reverse=True)
    predictions = tuple(
        ThumbnailStarStatePrediction(
            rank=rank,
            state=star_state_label(state_index),
            probability=values[state_index],
        )
        for rank, state_index in enumerate(ranked, start=1)
    )
    best = predictions[0]
    color, value = star_state_color_value(best.state)
    margin = best.probability - predictions[1].probability
    return (
        best.state,
        color,
        value,
        best.probability,
        margin,
        predictions,
    )


def _integer_box(
    box: tuple[float, float, float, float],
    image_width: int,
    image_height: int,
) -> tuple[int, int, int, int]:
    x1 = max(0, min(image_width - 1, int(math.floor(box[0]))))
    y1 = max(0, min(image_height - 1, int(math.floor(box[1]))))
    x2 = max(x1 + 1, min(image_width, int(math.ceil(box[2]))))
    y2 = max(y1 + 1, min(image_height, int(math.ceil(box[3]))))
    return x1, y1, x2, y2


def _box_iou(
    left: tuple[float, float, float, float],
    right: tuple[float, float, float, float],
) -> float:
    intersection_width = max(0.0, min(left[2], right[2]) - max(left[0], right[0]))
    intersection_height = max(0.0, min(left[3], right[3]) - max(left[1], right[1]))
    intersection = intersection_width * intersection_height
    left_area = max(0.0, left[2] - left[0]) * max(0.0, left[3] - left[1])
    right_area = max(0.0, right[2] - right[0]) * max(0.0, right[3] - right[1])
    union = left_area + right_area - intersection
    return intersection / union if union > 0.0 else 0.0


def _clip(value: float, minimum: float, maximum: float) -> float:
    return max(minimum, min(maximum, value))


def _median(values: Sequence[float]) -> float:
    ordered = sorted(float(value) for value in values)
    if not ordered:
        raise ValueError("median requires at least one value")
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) * 0.5


__all__ = [
    "DetectionStrength",
    "SlotState",
    "ThumbnailPortraitCandidate",
    "ThumbnailRecognitionMatch",
    "ThumbnailRosterAnalyzer",
    "ThumbnailRosterConfig",
    "ThumbnailRosterResult",
    "ThumbnailRosterSlot",
    "ThumbnailStarStatePrediction",
    "ThumbnailTeam",
    "non_maximum_suppression",
    "portrait_candidates",
    "reconstruct_team_layouts",
]
