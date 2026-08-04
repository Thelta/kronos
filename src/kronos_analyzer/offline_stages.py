"""Typed evidence messages and pure ordering helpers for the offline analyzer."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

from .offline_runtime import MessageKey
from .schemas import OCRDump


@dataclass(frozen=True, slots=True)
class SampledFrame:
    key: MessageKey
    video_time_ms: int
    image_name: str
    image: Any = field(repr=False, compare=False)


@dataclass(frozen=True, slots=True)
class MobileOCREvidence:
    key: MessageKey
    video_time_ms: int
    image_name: str
    dump: OCRDump
    scene_detection: Mapping[str, Any]
    scene: str | None
    ocr_provenance: Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class CostCropRequest:
    key: MessageKey
    crop: Any = field(repr=False, compare=False)
    color_state: str
    candidate_reason: str


@dataclass(frozen=True, slots=True)
class SkillFrameRequest:
    key: MessageKey
    image: Any = field(repr=False, compare=False)
    roi_xyxy: tuple[int, int, int, int]
    candidate_reason: str


@dataclass(frozen=True, slots=True)
class InferenceEvidence:
    key: MessageKey
    value: Any
    model_kind: str
    provenance: Mapping[str, Any]
    candidate_reason: str


@dataclass(frozen=True, slots=True)
class FrameEvidenceBundle:
    """All stateless evidence consumed by the single ordered reducer."""

    mobile: MobileOCREvidence
    cost: InferenceEvidence | None = None
    skills: InferenceEvidence | None = None
    selection_reasons: Mapping[str, str] = field(default_factory=dict)


def ordered_frame_join(
    mobile: list[MobileOCREvidence],
    *,
    cost: Mapping[MessageKey, InferenceEvidence] | None = None,
    skills: Mapping[MessageKey, InferenceEvidence] | None = None,
    selection_reasons: Mapping[MessageKey, Mapping[str, str]] | None = None,
) -> tuple[FrameEvidenceBundle, ...]:
    """Pure deterministic join; mapping insertion order is intentionally ignored."""

    cost = cost or {}
    skills = skills or {}
    selection_reasons = selection_reasons or {}
    ordered = sorted(mobile, key=lambda item: item.key)
    keys = [item.key for item in ordered]
    if len(keys) != len(set(keys)):
        raise ValueError("mobile evidence contains duplicate message keys")
    known = set(keys)
    for name, mapping in (
        ("cost", cost),
        ("skills", skills),
    ):
        unknown = set(mapping) - known
        if unknown:
            raise KeyError(f"{name} evidence has keys without mobile evidence: {unknown}")
    return tuple(
        FrameEvidenceBundle(
            mobile=item,
            cost=cost.get(item.key),
            skills=skills.get(item.key),
            selection_reasons=dict(selection_reasons.get(item.key, {})),
        )
        for item in ordered
    )


__all__ = [
    "CostCropRequest",
    "FrameEvidenceBundle",
    "InferenceEvidence",
    "MobileOCREvidence",
    "SampledFrame",
    "SkillFrameRequest",
    "ordered_frame_join",
]
