"""Read and aggregate canonical per-video analysis DuckDB artifacts."""

from __future__ import annotations

from collections import defaultdict
import dataclasses
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Sequence

from .burst_sampling import BaseFrame, DimSpan, LumaSample, find_dims, valid_timer_readings
from .character_select import StudentResult
from .config import BURST_SAMPLING_CONFIG, BurstSamplingConfig
from .raid import RaidResult, RaidSkillResult
from .result import ResultSceneResult
from .schemas import OCRLine
from .session_aggregator import (
    RaidFieldCandidateEvidence,
    RaidFieldEvidence,
    SceneObservation,
    SessionSummary,
)
from .phase_normalization import aggregate_observations


SUPPORTED_ANALYSIS_SCHEMA_VERSIONS = frozenset({12})
_RESULT_OUTCOMES = frozenset({"victory", "defeat", "unknown"})


@dataclass(frozen=True)
class LoadedVideoAnalysis:
    """Decoded contents of a single canonical analysis artifact."""

    path: Path
    schema_version: int
    source_video_path: str
    analysis_fps: int
    observations: tuple[SceneObservation, ...]
    raid_boss: str | None = None
    raid_timer_max_ms: int | None = None


def load_video_analysis(
    path: str | Path, *, use_normalized: bool = True
) -> LoadedVideoAnalysis:
    """Load one canonical analysis artifact without modifying it."""

    artifact_path = Path(path).expanduser().resolve()
    if not artifact_path.is_file():
        raise FileNotFoundError(f"Analysis artifact was not found: {artifact_path}")

    import duckdb

    connection = duckdb.connect(str(artifact_path), read_only=True)
    try:
        metadata_columns = {row[0] for row in connection.execute("DESCRIBE analysis_run").fetchall()}
        boss_expression = "raid_boss" if "raid_boss" in metadata_columns else "NULL"
        max_expression = "raid_timer_max_ms" if "raid_timer_max_ms" in metadata_columns else "NULL"
        metadata_rows = connection.execute(
            f"SELECT schema_version, source_video_path, analysis_fps, {boss_expression}, {max_expression} FROM analysis_run"
        ).fetchall()
        if len(metadata_rows) != 1:
            raise ValueError(
                f"Analysis artifact {artifact_path} must contain exactly one analysis_run row; "
                f"found {len(metadata_rows)}"
            )
        schema_version, source_video_path, analysis_fps, raid_boss, raid_timer_max_ms = metadata_rows[0]
        if schema_version not in SUPPORTED_ANALYSIS_SCHEMA_VERSIONS:
            raise ValueError(
                f"Analysis artifact {artifact_path} uses unsupported schema version "
                f"{schema_version!r}; supported versions are "
                f"{sorted(SUPPORTED_ANALYSIS_SCHEMA_VERSIONS)}. Regenerate analysis using the native-state skill model."
            )

        detections_by_frame = _load_selected_detections(connection)
        event_columns = {row[0] for row in connection.execute("DESCRIBE frame_events").fetchall()}
        diagnostics_expression = (
            "events.scene_diagnostics_json"
            if int(schema_version) >= 7 and "scene_diagnostics_json" in event_columns
            else "NULL"
        )
        ocr_expression = "events.ocr_lines_json" if "ocr_lines_json" in event_columns else "'[]'"
        normalized_tables = {row[0] for row in connection.execute("SHOW TABLES").fetchall()}
        has_normalized = (
            use_normalized
            and int(schema_version) >= 9
            and {"raid_timer_resolutions", "raid_team_segments"} <= normalized_tables
        )
        if has_normalized:
            normalized_select = """
                   resolutions.resolved_timer_text,
                   resolutions.frame_index IS NOT NULL AS timer_resolution_present,
                   resolutions.attempt_index,
                   resolutions.team_index, resolutions.validation_status,
                   resolutions.resolution_method, resolutions.reset_status,
                   segments.transition_kind
            """
            normalized_join = """
            LEFT JOIN raid_timer_resolutions AS resolutions USING (frame_index)
            LEFT JOIN raid_team_segments AS segments
              ON resolutions.attempt_index = segments.attempt_index
             AND resolutions.team_index = segments.team_index
            """
        else:
            normalized_select = "NULL, FALSE, NULL, NULL, NULL, NULL, NULL, NULL"
            normalized_join = ""
        event_rows = connection.execute(
            f"""
            SELECT events.frame_index, events.video_time_ms, events.scene, events.combined_text, events.scene_payload_json,
                   {diagnostics_expression} AS scene_diagnostics_json,
                   {ocr_expression} AS ocr_lines_json,
                   events.frame_brightness, events.brightness_state,
                   events.brightness_darkened_triggered, events.brightness_recovery_triggered,
                   {normalized_select}
            FROM frame_events AS events
            {normalized_join}
            ORDER BY events.frame_index
            """
        ).fetchall()
    finally:
        connection.close()

    observations = tuple(
        observation
        for row in event_rows
        if (observation := _observation_from_row(
            row=row,
            detections=detections_by_frame.get(int(row[0]), ()),
            artifact_path=artifact_path,
            schema_version=int(schema_version),
            ocr_evidence_available="ocr_lines_json" in event_columns,
        )) is not None
    )
    return LoadedVideoAnalysis(
        path=artifact_path,
        schema_version=int(schema_version),
        source_video_path=str(source_video_path),
        analysis_fps=int(analysis_fps),
        observations=observations,
        raid_boss=str(raid_boss) if raid_boss is not None else None,
        raid_timer_max_ms=int(raid_timer_max_ms) if raid_timer_max_ms is not None else None,
    )


def load_auto_goldness(path: str | Path) -> tuple[tuple[int, float | None], ...]:
    """Per-decoded-frame ``(video_time_ms, auto_goldness)``; empty for artifacts without it."""

    import duckdb

    connection = duckdb.connect(str(Path(path).expanduser().resolve()), read_only=True)
    try:
        if "frame_luma" not in {row[0] for row in connection.execute("SHOW TABLES").fetchall()}:
            return ()
        rows = connection.execute(
            "SELECT video_time_ms, auto_goldness FROM frame_luma ORDER BY video_time_ms"
        ).fetchall()
    finally:
        connection.close()
    return tuple((int(time), float(value) if value is not None else None) for time, value in rows)


def load_dim_spans(
    path: str | Path, observations: Sequence[SceneObservation] | None = None,
) -> tuple[DimSpan, ...]:
    """Screen dims (a card held or targeted until its EX is cast), rebuilt from the artifact.

    Dims are not stored; this repeats the post-pass detection from the stored
    luma samples, base-pass scenes and valid battle-timer readings, with the
    burst config recorded in the run (the default when the run had none).
    ``observations`` (all frames, any normalization) are filtered to base-pass
    frames; they are loaded from the artifact when absent. Empty without luma.
    """

    import duckdb

    connection = duckdb.connect(str(Path(path).expanduser().resolve()), read_only=True)
    try:
        if "frame_luma" not in {row[0] for row in connection.execute("SHOW TABLES").fetchall()}:
            return ()
        # Analyses made before the pause-button anchor have no hud_luma column.
        luma_columns = {row[0] for row in connection.execute("DESCRIBE frame_luma").fetchall()}
        hud = "hud_luma" if "hud_luma" in luma_columns else "NULL"
        luma = [LumaSample(int(index), int(time), float(value), _optional_float(hud_value))
                for index, time, value, hud_value in connection.execute(
                    f"SELECT frame_index, video_time_ms, luma, {hud} FROM frame_luma ORDER BY frame_index").fetchall()]
        columns = {row[0] for row in connection.execute("DESCRIBE frame_events").fetchall()}
        base_where = "WHERE sampling_reason = 'base'" if "sampling_reason" in columns else ""
        base_rows = connection.execute(
            f"SELECT frame_index, video_time_ms, scene FROM frame_events {base_where} ORDER BY video_time_ms, frame_index"
        ).fetchall()
        run_columns = {row[0] for row in connection.execute("DESCRIBE analysis_run").fetchall()}
        run = connection.execute("SELECT {}, {} FROM analysis_run".format(
            *(name if name in run_columns else "NULL" for name in ("raid_timer_max_ms", "frame_sampling_policy_json"))
        )).fetchone()
    finally:
        connection.close()
    base_frames = [BaseFrame(int(index), int(time), scene) for index, time, scene in base_rows]
    policy = json.loads(run[1]) if run[1] else {}
    stored = policy.get("burst") if isinstance(policy, dict) else None
    fields = {field.name for field in dataclasses.fields(BurstSamplingConfig)}
    config = (BurstSamplingConfig(**{
        key: tuple(value) if isinstance(value, list) else value
        for key, value in stored.items() if key in fields}) if isinstance(stored, dict) else BURST_SAMPLING_CONFIG)
    if observations is None:
        observations = load_video_analysis(path).observations
    base_indices = {frame.frame_index for frame in base_frames}
    timer = valid_timer_readings(
        [item for item in observations if item.frame_index in base_indices], int(run[0])) if run[0] else []
    return tuple(find_dims(luma, base_frames, timer, config)[2])


def aggregate_video_attempts(
    path: str | Path, *, loaded: LoadedVideoAnalysis | None = None,
) -> list[SessionSummary]:
    """Build phase-aware attempts from a read-only analysis artifact.

    A defeat closes only its team.  A victory closes the surrounding raid
    attempt, which is why a multi-team clear is one returned summary.
    """

    loaded = loaded if loaded is not None else load_video_analysis(path)
    summaries = aggregate_observations(loaded.observations)
    # Thumbnail evidence is optional on legacy artifacts.  It is deliberately
    # attached as a separate field rather than folded into character-select
    # roster_json/students. Only segments L1 paired by roster overlap get a
    # team; the rest stay None, whatever the thumbnail's team count.
    from .thumbnail_analysis_store import load_thumbnail_team_assignments

    assignments = load_thumbnail_team_assignments(path)
    for summary in summaries:
        for team in summary.team_segments:
            team.thumbnail_team = assignments.get((summary.attempt_index, team.segment_index))
    return summaries


def _load_selected_detections(connection: Any) -> dict[int, tuple[RaidSkillResult, ...]]:
    # Analyses made before per-card luma was stored have no card_luma column.
    columns = {row[0] for row in connection.execute("DESCRIBE skill_detections").fetchall()}
    card_luma = "card_luma" if "card_luma" in columns else "NULL"
    rows = connection.execute(
        f"""
        SELECT frame_index, detection_index, box_x1, box_y1, box_x2, box_y2,
               yolo_confidence, class_id, class_name, empty_probability, empty_flag,
               skill_card_id, character_id, similarity, similarity_margin,
               x_slot, rejection_reason, raised_flag, raised_offset_ratio,
               native_state, state_probabilities, copy_probability, copy_flag, {card_luma}
        FROM skill_detections
        WHERE selected
        ORDER BY frame_index, detection_index
        """
    ).fetchall()
    grouped: dict[int, list[RaidSkillResult]] = defaultdict(list)
    for row in rows:
        (
            frame_index, detection_index, box_x1, box_y1, box_x2, box_y2,
            yolo_confidence, class_id, class_name, empty_probability, empty_flag,
            skill_card_id, character_id, similarity, similarity_margin,
            x_slot, rejection_reason, raised_flag, raised_offset_ratio,
            native_state, state_probabilities, copy_probability, copy_flag, card_luma,
        ) = row
        grouped[int(frame_index)].append(
            RaidSkillResult(
                detection_index=int(detection_index),
                box_xyxy=(float(box_x1), float(box_y1), float(box_x2), float(box_y2)),
                yolo_confidence=float(yolo_confidence),
                class_id=int(class_id),
                class_name=str(class_name),
                empty_probability=float(empty_probability),
                empty_flag=bool(empty_flag),
                native_state=str(native_state), state_probabilities=tuple(state_probabilities),
                copy_probability=float(copy_probability), copy_flag=bool(copy_flag),
                card_luma=_optional_float(card_luma),
                skill_card_id=_optional_string(skill_card_id),
                character_id=_optional_string(character_id),
                similarity=_optional_float(similarity),
                similarity_margin=_optional_float(similarity_margin),
                selected=True,
                x_slot=_optional_int(x_slot, "skill_detections.x_slot"),
                rejection_reason=_optional_string(rejection_reason),
                raised_flag=bool(raised_flag),
                raised_offset_ratio=_optional_float(raised_offset_ratio),
            )
        )
    return {frame_index: tuple(skills) for frame_index, skills in grouped.items()}


def _observation_from_row(
    *,
    row: tuple[Any, ...],
    detections: tuple[RaidSkillResult, ...],
    artifact_path: Path,
    schema_version: int,
    ocr_evidence_available: bool,
) -> SceneObservation | None:
    (
        frame_index, video_time_ms, scene, combined_text, payload_json, diagnostics_json,
        ocr_lines_json,
        frame_brightness, brightness_state,
        brightness_darkened_triggered, brightness_recovery_triggered,
        normalized_timer_text, timer_resolution_present, attempt_index, team_index,
        timer_validation_status, timer_resolution_method, timer_reset_status,
        team_transition_kind,
    ) = row
    if scene is None:
        return None
    if scene not in {
        "character_select",
        "raid",
        "raid_pause",
        "raid_notification",
        "result",
    }:
        raise ValueError(
            f"Analysis artifact {artifact_path} has unsupported scene {scene!r} "
            f"at frame {frame_index}"
        )
    payload = _load_payload(payload_json, artifact_path, int(frame_index), str(scene))
    ocr_lines = _load_ocr_lines(ocr_lines_json, artifact_path, int(frame_index))
    common = {
        "frame_index": int(frame_index),
        "video_time_ms": int(video_time_ms),
        "scene": scene,
        "ocr_evidence_available": ocr_evidence_available,
    }
    if scene == "character_select":
        students_value = payload.get("students")
        if students_value is None:
            students = None
        elif isinstance(students_value, list):
            students = [_student_from_payload(value, artifact_path, int(frame_index)) for value in students_value]
        else:
            raise ValueError(
                f"Analysis artifact {artifact_path} has non-list students payload at frame {frame_index}"
            )
        # Payloads written before tab detection have no key: unknown.
        selected_squad = payload.get("selected_squad")
        if isinstance(selected_squad, bool) or not isinstance(selected_squad, int):
            selected_squad = None
        return SceneObservation(
            **common, students=students or None, selected_squad=selected_squad
        )
    if scene == "raid":
        raid_field_evidence = (
            _raid_field_evidence(
                diagnostics_json,
                artifact_path=artifact_path,
                frame_index=int(frame_index),
            )
            if schema_version >= 7 and diagnostics_json is not None
            else None
        )
        stored_brightness = frame_brightness if frame_brightness is not None else payload.get("frame_brightness")
        stored_state = brightness_state if brightness_state is not None else payload.get("brightness_state", "normal")
        if stored_state not in {"normal", "dark"}:
            raise ValueError(
                f"Analysis artifact {artifact_path} has invalid brightness state "
                f"{stored_state!r} at frame {frame_index}"
            )
        return SceneObservation(
            **common,
            raid=RaidResult(
                boss_remaining_hp=_optional_int(payload.get("boss_remaining_hp"), "boss_remaining_hp"),
                boss_total_hp=_optional_int(payload.get("boss_total_hp"), "boss_total_hp"),
                timer=(
                    (
                        _required_string(normalized_timer_text, "resolved_timer", artifact_path, int(frame_index))
                        if normalized_timer_text is not None
                        else ""
                    )
                    if timer_resolution_present
                    else _required_string(payload.get("timer", ""), "timer", artifact_path, int(frame_index))
                ),
                cost=_optional_int(payload.get("cost"), "cost"),
                cost_gauge_raw=_optional_float(payload.get("cost_gauge_raw")),
                frame_brightness=_optional_float(stored_brightness),
                brightness_state=stored_state,
                brightness_darkened_triggered=bool(
                    brightness_darkened_triggered
                    if brightness_darkened_triggered is not None
                    else payload.get("brightness_darkened_triggered", False)
                ),
                brightness_recovery_triggered=bool(
                    brightness_recovery_triggered
                    if brightness_recovery_triggered is not None
                    else payload.get("brightness_recovery_triggered", False)
                ),
                skills=list(detections),
            ),
            raid_field_evidence=raid_field_evidence,
            scene_diagnostics=(json.loads(diagnostics_json)
                               if isinstance(diagnostics_json, str) else None),
            ocr_lines=ocr_lines,
            attempt_index=_optional_int(attempt_index, "attempt_index"),
            team_index=_optional_int(team_index, "team_index"),
            team_transition_kind=_optional_string(team_transition_kind),
            timer_validation_status=_optional_string(timer_validation_status),
            timer_resolution_method=_optional_string(timer_resolution_method),
            timer_reset_status=_optional_string(timer_reset_status),
        )
    if scene in {"raid_pause", "raid_notification"}:
        return SceneObservation(**common)
    return SceneObservation(
        **common,
        result=_result_from_payload(
            payload=payload,
            artifact_path=artifact_path,
            frame_index=int(frame_index),
        ),
    )


def _load_payload(payload_json: Any, artifact_path: Path, frame_index: int, scene: str) -> dict[str, Any]:
    if not isinstance(payload_json, str):
        raise ValueError(
            f"Analysis artifact {artifact_path} has no JSON payload for {scene} frame {frame_index}"
        )
    try:
        payload = json.loads(payload_json)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Analysis artifact {artifact_path} has invalid JSON payload for {scene} frame {frame_index}"
        ) from exc
    if not isinstance(payload, dict):
        raise ValueError(
            f"Analysis artifact {artifact_path} has non-object JSON payload for {scene} frame {frame_index}"
        )
    return payload


def _load_ocr_lines(
    payload_json: Any, artifact_path: Path, frame_index: int
) -> tuple[OCRLine, ...]:
    if payload_json is None:
        return ()
    if not isinstance(payload_json, str):
        raise ValueError(
            f"Analysis artifact {artifact_path} has invalid OCR lines at frame {frame_index}"
        )
    try:
        payload = json.loads(payload_json)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Analysis artifact {artifact_path} has invalid OCR lines at frame {frame_index}"
        ) from exc
    if not isinstance(payload, list):
        raise ValueError(
            f"Analysis artifact {artifact_path} has non-list OCR lines at frame {frame_index}"
        )
    result: list[OCRLine] = []
    for value in payload:
        if not isinstance(value, dict) or not isinstance(value.get("text"), str):
            continue
        score = value.get("score")
        box = value.get("box")
        result.append(
            OCRLine(
                text=value["text"],
                score=float(score) if isinstance(score, (int, float)) and not isinstance(score, bool) else None,
                box=box if isinstance(box, list) else [],
            )
        )
    return tuple(result)


def _raid_field_evidence(
    diagnostics_json: Any,
    *,
    artifact_path: Path,
    frame_index: int,
) -> dict[str, RaidFieldEvidence]:
    if not isinstance(diagnostics_json, str):
        raise ValueError(
            f"Analysis artifact {artifact_path} has no raid diagnostics at frame {frame_index}"
        )
    try:
        diagnostics = json.loads(diagnostics_json)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Analysis artifact {artifact_path} has invalid raid diagnostics at frame {frame_index}"
        ) from exc
    fields = diagnostics.get("fields") if isinstance(diagnostics, dict) else None
    if not isinstance(fields, list):
        return {}
    by_name = {
        item.get("name"): item
        for item in fields
        if isinstance(item, dict) and isinstance(item.get("name"), str)
    }
    result: dict[str, RaidFieldEvidence] = {}
    for name in ("boss_hp", "timer", "cost"):
        item = by_name.get(name)
        if not isinstance(item, dict) or not isinstance(item.get("primary"), dict):
            continue
        source = item.get("selected_source")
        allowed_sources = {"primary", "fallback", "held_last_valid", "missing"}
        if name == "cost":
            allowed_sources.add("classifier")
        if source not in allowed_sources:
            raise ValueError(
                f"Analysis artifact {artifact_path} has invalid {name} source {source!r} "
                f"at frame {frame_index}"
            )
        primary = _candidate_evidence(item["primary"])
        fallback_payload = item.get("fallback")
        fallback = (
            _candidate_evidence(fallback_payload)
            if isinstance(fallback_payload, dict)
            else None
        )
        result[name] = RaidFieldEvidence(
            primary=primary,
            fallback=fallback,
            selected_source=source,
            final_value=item.get("value"),
        )
    return result


def _candidate_evidence(payload: dict[str, Any]) -> RaidFieldCandidateEvidence:
    confidence = payload.get("confidence")
    if confidence is not None and (
        isinstance(confidence, bool) or not isinstance(confidence, (int, float))
    ):
        raise ValueError(f"Invalid OCR candidate confidence: {confidence!r}")
    issue = payload.get("issue")
    if issue is not None and not isinstance(issue, str):
        raise ValueError(f"Invalid OCR candidate issue: {issue!r}")
    return RaidFieldCandidateEvidence(
        value=payload.get("value"),
        confidence=float(confidence) if confidence is not None else None,
        issue=issue,
        lines=tuple(item for item in payload.get("lines", []) if isinstance(item, dict)),
    )


def _student_from_payload(value: Any, artifact_path: Path, frame_index: int) -> StudentResult:
    if not isinstance(value, dict):
        raise ValueError(
            f"Analysis artifact {artifact_path} has non-object student payload at frame {frame_index}"
        )
    return StudentResult(
        slot_index=_required_int(value.get("slot_index"), "students.slot_index", artifact_path, frame_index),
        name=_required_string(value.get("name", ""), "students.name", artifact_path, frame_index),
        level=_required_string(value.get("level", ""), "students.level", artifact_path, frame_index),
        star_yellow=_optional_string(value.get("star_yellow")),
        star_blue=_optional_string(value.get("star_blue")),
        raw_name=_optional_string(value.get("raw_name")) or _required_string(
            value.get("name", ""), "students.name", artifact_path, frame_index
        ),
        eligible=value.get("eligible") if isinstance(value.get("eligible"), bool) else None,
        mode=value.get("mode") if value.get("mode") in (1, 2) and not isinstance(value.get("mode"), bool) else None,
        student_id=(
            value.get("student_id")
            if isinstance(value.get("student_id"), int) and not isinstance(value.get("student_id"), bool)
            else None
        ),
    )


def _result_from_payload(
    *,
    payload: dict[str, Any],
    artifact_path: Path,
    frame_index: int,
) -> ResultSceneResult:
    ranking_point = _optional_int(payload.get("ranking_point"), "ranking_point")
    outcome = payload.get("outcome")
    if outcome not in _RESULT_OUTCOMES:
        raise ValueError(
            f"Analysis artifact {artifact_path} has invalid result outcome {outcome!r} "
            f"at frame {frame_index}"
        )
    return ResultSceneResult(
        outcome=outcome,
        ranking_point=ranking_point,
        battle_time_ms=_optional_int(payload.get("battle_time_ms"), "battle_time_ms"),
    )


def _optional_string(value: Any) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"Expected string or null, found {value!r}")
    return value


def _required_string(value: Any, field_name: str, artifact_path: Path, frame_index: int) -> str:
    if not isinstance(value, str):
        raise ValueError(
            f"Analysis artifact {artifact_path} has non-string {field_name} at frame {frame_index}"
        )
    return value


def _optional_int(value: Any, field_name: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"Expected integer or null for {field_name}, found {value!r}")
    return value


def _required_int(value: Any, field_name: str, artifact_path: Path, frame_index: int) -> int:
    parsed = _optional_int(value, field_name)
    if parsed is None:
        raise ValueError(f"Analysis artifact {artifact_path} is missing {field_name} at frame {frame_index}")
    return parsed


def _optional_float(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Expected numeric value or null, found {value!r}")
    return float(value)


__all__ = [
    "LoadedVideoAnalysis",
    "SUPPORTED_ANALYSIS_SCHEMA_VERSIONS",
    "aggregate_video_attempts",
    "load_auto_goldness",
    "load_dim_spans",
    "load_video_analysis",
]
