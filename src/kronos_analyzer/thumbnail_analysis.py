"""Versioned, production-facing thumbnail team artifacts.

This module deliberately contains no OpenCV or model loading.  It turns the
recogniser result into durable evidence and keeps the distinction between an
empty slot and an undetected slot intact.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from .student_identity import StudentIdentityResolver
from .thumbnail_roster import ThumbnailRosterResult


THUMBNAIL_ANALYSIS_ARTIFACT_VERSION = 1
SlotState = Literal["recognized", "empty", "unresolved", "missing"]
TeamStatus = Literal["complete", "partial"]


@dataclass(frozen=True, slots=True)
class ThumbnailAnalysisSlot:
    slot_index: int
    state: SlotState
    character_id: str | None
    student_id: str | None
    identity_resolution_status: str
    identity_resolution_method: str | None
    box: tuple[int, int, int, int] | None
    detection_index: int | None
    detection_strength: str | None
    yolo_confidence: float | None
    empty_probability: float | None
    similarity: float | None
    similarity_margin: float | None
    accepted: bool
    rejection_reason: str | None
    star_state: str | None
    star_color: str | None
    star_value: int | None
    star_confidence: float | None
    star_margin: float | None
    top_matches: tuple[dict[str, Any], ...]
    star_predictions: tuple[dict[str, Any], ...]


@dataclass(frozen=True, slots=True)
class ThumbnailAnalysisTeam:
    team_index: int
    row_index: int
    column_index: int
    bounds: tuple[float, float, float, float]
    status: TeamStatus
    slots: tuple[ThumbnailAnalysisSlot, ...]


@dataclass(frozen=True, slots=True)
class ThumbnailAnalysisArtifact:
    artifact_version: int
    analysis_id: str
    video_id: str
    source_image_path: str
    source_image_sha256: str
    image_width: int
    image_height: int
    created_at: str
    analysis_status: str
    analyzer_config: dict[str, Any]
    model_provenance: dict[str, Any]
    teams: tuple[ThumbnailAnalysisTeam, ...]


def build_thumbnail_analysis_artifact(
    result: ThumbnailRosterResult,
    *,
    video_id: str,
    source_image_path: str | Path,
    resolver: StudentIdentityResolver,
    analyzer_config: dict[str, Any] | None = None,
    model_provenance: dict[str, Any] | None = None,
) -> ThumbnailAnalysisArtifact:
    """Resolve recogniser labels and produce a strict v1 evidence artifact."""

    source = Path(source_image_path).expanduser().resolve()
    if not video_id.strip():
        raise ValueError("video_id must not be empty")
    if not source.is_file():
        raise FileNotFoundError(f"Thumbnail image was not found: {source}")

    teams: list[ThumbnailAnalysisTeam] = []
    for team_index, team in enumerate(result.teams):
        slots: list[ThumbnailAnalysisSlot] = []
        for slot in team.slots:
            resolution_status = "not_applicable"
            resolution_method = None
            student_id = None
            if slot.state == "recognized":
                resolution = resolver.resolve(slot.character_id or "")
                if resolution.resolved is not None:
                    student_id = resolution.resolved.student_id
                    resolution_status = "resolved"
                    resolution_method = resolution.method
                elif resolution.candidates:
                    resolution_status = "ambiguous"
                else:
                    resolution_status = "unresolved"
            slots.append(ThumbnailAnalysisSlot(
                slot_index=slot.slot_index,
                state=slot.state,
                character_id=slot.character_id,
                student_id=student_id,
                identity_resolution_status=resolution_status,
                identity_resolution_method=resolution_method,
                box=slot.box,
                detection_index=slot.detection_index,
                detection_strength=slot.detection_strength,
                yolo_confidence=slot.yolo_confidence,
                empty_probability=slot.empty_probability,
                similarity=slot.similarity,
                similarity_margin=slot.similarity_margin,
                accepted=slot.accepted,
                rejection_reason=slot.rejection_reason,
                star_state=slot.star_state,
                star_color=slot.star_color,
                star_value=slot.star_value,
                star_confidence=slot.star_confidence,
                star_margin=slot.star_margin,
                top_matches=tuple(asdict(match) for match in slot.top_matches),
                star_predictions=tuple(asdict(prediction) for prediction in slot.star_predictions),
            ))
        teams.append(ThumbnailAnalysisTeam(
            team_index=team_index,
            row_index=team.row_index,
            column_index=team.column_index,
            bounds=team.bounds,
            status=team_status(tuple(slots)),
            slots=tuple(slots),
        ))
    artifact = ThumbnailAnalysisArtifact(
        artifact_version=THUMBNAIL_ANALYSIS_ARTIFACT_VERSION,
        analysis_id=str(uuid4()),
        video_id=video_id,
        source_image_path=str(source),
        source_image_sha256=_sha256(source),
        image_width=result.image_width,
        image_height=result.image_height,
        created_at=datetime.now(timezone.utc).isoformat(),
        analysis_status="completed" if teams else "no_reconstructable_team",
        analyzer_config=dict(analyzer_config or {}),
        model_provenance=dict(model_provenance or {}),
        teams=tuple(teams),
    )
    validate_thumbnail_analysis_artifact(artifact)
    return artifact


def team_status(slots: tuple[ThumbnailAnalysisSlot, ...]) -> TeamStatus:
    # A retrieval match is not a usable roster member until its character label
    # resolves to a numeric student id.  Keep the raw slot state as
    # ``recognized`` for model diagnostics, while reporting the team as partial
    # to consumers that need a complete student roster.
    return "partial" if any(
        slot.state in {"missing", "unresolved"}
        or (slot.state == "recognized" and slot.identity_resolution_status != "resolved")
        for slot in slots
    ) else "complete"


def write_thumbnail_analysis_artifact(path: str | Path, artifact: ThumbnailAnalysisArtifact) -> Path:
    validate_thumbnail_analysis_artifact(artifact)
    output = Path(path).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(asdict(artifact), ensure_ascii=False, indent=2), encoding="utf-8")
    return output


def read_thumbnail_analysis_artifact(path: str | Path) -> ThumbnailAnalysisArtifact:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Thumbnail analysis artifact must be a JSON object")
    try:
        teams = tuple(_team_from_dict(value) for value in payload.get("teams", ()))
        artifact = ThumbnailAnalysisArtifact(
            artifact_version=int(payload["artifact_version"]), analysis_id=str(payload["analysis_id"]),
            video_id=str(payload["video_id"]), source_image_path=str(payload["source_image_path"]),
            source_image_sha256=str(payload["source_image_sha256"]), image_width=int(payload["image_width"]),
            image_height=int(payload["image_height"]), created_at=str(payload["created_at"]),
            analysis_status=str(payload["analysis_status"]), analyzer_config=dict(payload.get("analyzer_config") or {}),
            model_provenance=dict(payload.get("model_provenance") or {}), teams=teams,
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Malformed thumbnail analysis artifact") from exc
    validate_thumbnail_analysis_artifact(artifact)
    return artifact


def validate_thumbnail_analysis_artifact(artifact: ThumbnailAnalysisArtifact) -> None:
    if artifact.artifact_version != THUMBNAIL_ANALYSIS_ARTIFACT_VERSION:
        raise ValueError(f"Unsupported thumbnail analysis artifact version {artifact.artifact_version}")
    if not artifact.video_id or not artifact.analysis_id:
        raise ValueError("Thumbnail analysis artifact requires video_id and analysis_id")
    if artifact.analysis_status not in {"completed", "no_reconstructable_team"}:
        raise ValueError("Invalid thumbnail analysis status")
    if artifact.analysis_status == "completed" and not artifact.teams:
        raise ValueError("Completed thumbnail analysis requires a reconstructable team")
    if artifact.analysis_status == "no_reconstructable_team" and artifact.teams:
        raise ValueError("No-team analysis must not contain teams")
    for index, team in enumerate(artifact.teams):
        if team.team_index != index or len(team.slots) != 6:
            raise ValueError("Thumbnail teams must have six slots in reading order")
        if [slot.slot_index for slot in team.slots] != list(range(6)):
            raise ValueError("Thumbnail team slot indexes must be contiguous from zero")
        if team.status != team_status(team.slots):
            raise ValueError("Thumbnail team status does not match its slot states")
        for slot in team.slots:
            if slot.state not in {"recognized", "empty", "unresolved", "missing"}:
                raise ValueError(f"Invalid thumbnail slot state {slot.state!r}")
            if slot.state in {"empty", "missing", "unresolved"} and slot.student_id is not None:
                raise ValueError(f"{slot.state} thumbnail slots cannot name a student")
            if slot.state == "empty" and slot.character_id is not None:
                raise ValueError("Empty thumbnail slots cannot name a character")
            if slot.state == "missing" and slot.box is not None:
                raise ValueError("Missing thumbnail slots cannot have a detection box")


def _team_from_dict(value: Any) -> ThumbnailAnalysisTeam:
    if not isinstance(value, dict):
        raise ValueError("Malformed thumbnail team")
    slots = tuple(_slot_from_dict(slot) for slot in value.get("slots", ()))
    return ThumbnailAnalysisTeam(
        team_index=int(value["team_index"]), row_index=int(value["row_index"]),
        column_index=int(value["column_index"]), bounds=tuple(float(x) for x in value["bounds"]),
        status=str(value["status"]), slots=slots,
    )


def _slot_from_dict(value: Any) -> ThumbnailAnalysisSlot:
    if not isinstance(value, dict):
        raise ValueError("Malformed thumbnail slot")
    box = value.get("box")
    return ThumbnailAnalysisSlot(
        slot_index=int(value["slot_index"]), state=str(value["state"]), character_id=value.get("character_id"),
        student_id=value.get("student_id"), identity_resolution_status=str(value["identity_resolution_status"]),
        identity_resolution_method=value.get("identity_resolution_method"),
        box=tuple(int(x) for x in box) if box is not None else None,
        detection_index=value.get("detection_index"), detection_strength=value.get("detection_strength"),
        yolo_confidence=value.get("yolo_confidence"), empty_probability=value.get("empty_probability"),
        similarity=value.get("similarity"), similarity_margin=value.get("similarity_margin"),
        accepted=bool(value.get("accepted")), rejection_reason=value.get("rejection_reason"),
        star_state=value.get("star_state"), star_color=value.get("star_color"), star_value=value.get("star_value"),
        star_confidence=value.get("star_confidence"), star_margin=value.get("star_margin"),
        top_matches=tuple(value.get("top_matches") or ()), star_predictions=tuple(value.get("star_predictions") or ()),
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


__all__ = [
    "THUMBNAIL_ANALYSIS_ARTIFACT_VERSION", "ThumbnailAnalysisArtifact", "ThumbnailAnalysisSlot",
    "ThumbnailAnalysisTeam", "build_thumbnail_analysis_artifact", "read_thumbnail_analysis_artifact",
    "team_status", "validate_thumbnail_analysis_artifact", "write_thumbnail_analysis_artifact",
]
