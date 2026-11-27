from __future__ import annotations

import base64
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

from .video import _torchcodec_tensor_to_bgr


# ---------------------------------------------------------------------------
# Data access
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RunMetadata:
    schema_version: int
    source_video_path: str
    analysis_fps: int
    embedding_dim: int
    image_size: int
    detection_count: int
    selected_detection_count: int
    selected_x_centers: tuple[float, ...]
    brightness_period_count: int
    created_at: str
    battle_cost_artifact: dict[str, Any] | None = None


@dataclass(frozen=True)
class FrameInfo:
    frame_index: int
    video_time_ms: int
    detection_count: int
    scene: str | None = None
    frame_brightness: float | None = None
    brightness_state: str | None = None
    brightness_darkened_triggered: bool = False
    brightness_recovery_triggered: bool = False


@dataclass(frozen=True)
class FrameEvent:
    frame_index: int
    video_time_ms: int
    image_name: str
    scene: str | None
    scene_detection: dict[str, Any]
    combined_text: str
    scene_payload: dict[str, Any] | None
    ocr_lines: tuple[dict[str, Any], ...] = ()
    scene_diagnostics: dict[str, Any] | None = None


@dataclass(frozen=True)
class TopMatch:
    rank: int
    skill_card_id: str | None
    character_id: str | None
    similarity: float
    canonical_shard_path: str | None
    canonical_member_name: str | None
    render_mode: str | None
    variant_index: int | None


@dataclass(frozen=True)
class DetectionRow:
    detection_index: int
    box_xyxy: tuple[float, float, float, float]
    roi_xyxy: tuple[int, int, int, int]
    yolo_confidence: float
    class_name: str
    empty_probability: float
    empty_flag: bool
    skill_card_id: str | None
    character_id: str | None
    similarity: float | None
    similarity_margin: float | None
    top_matches: tuple[TopMatch, ...]
    selected: bool
    x_slot: int | None
    rejection_reason: str | None
    raised_flag: bool
    raised_offset_ratio: float | None
    native_state: str
    state_probabilities: tuple[float, ...]
    copy_probability: float
    copy_flag: bool


class SkillEmbeddingDatabase:
    """Read-only accessor for a per-video skill-embeddings DuckDB."""

    def __init__(self, path: str | Path) -> None:
        import duckdb

        self.path = Path(path).expanduser().resolve()
        if not self.path.is_file():
            raise FileNotFoundError(f"Skill embedding database not found: {self.path}")
        self._connection = duckdb.connect(str(self.path), read_only=True)
        self._schema_version = int(
            self._connection.execute(
                "SELECT schema_version FROM run_metadata"
            ).fetchone()[0]
        )

        self._is_analysis = bool(self._connection.execute("SELECT count(*) FROM information_schema.tables WHERE table_name='analysis_run'").fetchone()[0])
        expected = 12 if self._is_analysis else 4
        if self._schema_version != expected:
            self._connection.close()
            raise ValueError(f"Unsupported skill database schema {self._schema_version}; expected {expected}. Regenerate analysis using the native-state skill model.")

    def metadata(self) -> RunMetadata:
        if self._schema_version >= 3:
            row = self._connection.execute(
                """
                SELECT source_video_path, analysis_fps, embedding_dim,
                       image_size, detection_count, created_at,
                       selected_detection_count, selected_x_centers_json,
                       brightness_period_count
                FROM run_metadata
                """
            ).fetchone()
        elif self._schema_version >= 2:
            row = self._connection.execute(
                """
                SELECT source_video_path, analysis_fps, embedding_dim,
                       image_size, detection_count, created_at,
                       selected_detection_count, selected_x_centers_json
                FROM run_metadata
                """
            ).fetchone()
        else:
            row = self._connection.execute(
                """
                SELECT source_video_path, analysis_fps, embedding_dim,
                       image_size, detection_count, created_at
                FROM run_metadata
                """
            ).fetchone()
        if row is None:
            raise ValueError(f"Skill embedding database has no run_metadata: {self.path}")
        battle_cost_artifact = self._optional_run_metadata_json(
            "battle_cost_artifact_json"
        )
        return RunMetadata(
            schema_version=self._schema_version,
            source_video_path=str(row[0]),
            analysis_fps=int(row[1]),
            embedding_dim=int(row[2]),
            image_size=int(row[3]),
            detection_count=int(row[4]),
            selected_detection_count=(
                int(row[6]) if self._schema_version >= 2 else int(row[4])
            ),
            selected_x_centers=(
                tuple(float(value) for value in json.loads(row[7]))
                if self._schema_version >= 2
                else ()
            ),
            brightness_period_count=(
                int(row[8]) if self._schema_version >= 3 else 0
            ),
            created_at=str(row[5]),
            battle_cost_artifact=battle_cost_artifact,
        )

    def _optional_run_metadata_json(self, column: str) -> dict[str, Any] | None:
        columns = {
            str(row[1])
            for row in self._connection.execute("PRAGMA table_info('run_metadata')").fetchall()
        }
        if column not in columns:
            return None
        value = self._connection.execute(
            f"SELECT {column} FROM run_metadata"
        ).fetchone()[0]
        if value is None:
            return None
        parsed = json.loads(value)
        return parsed if isinstance(parsed, dict) else None

    def frames(self) -> list[FrameInfo]:
        if self._is_analysis:
            rows = self._connection.execute(
                """
                SELECT frames.frame_index, frames.video_time_ms,
                       count(detections.detection_index), frames.scene,
                       frames.frame_brightness, frames.brightness_state,
                       frames.brightness_darkened_triggered,
                       frames.brightness_recovery_triggered
                FROM frame_events AS frames
                LEFT JOIN skill_detections AS detections USING (frame_index)
                GROUP BY ALL
                ORDER BY frames.frame_index
                """
            ).fetchall()
        elif self._schema_version >= 3:
            rows = self._connection.execute(
                """
                SELECT frames.frame_index, frames.video_time_ms,
                       count(detections.detection_index),
                       frames.frame_brightness, frames.brightness_state,
                       frames.brightness_darkened_triggered,
                       frames.brightness_recovery_triggered
                FROM raid_frames AS frames
                LEFT JOIN skill_detections AS detections USING (frame_index)
                GROUP BY ALL
                ORDER BY frames.frame_index
                """
            ).fetchall()
        else:
            rows = self._connection.execute(
                """
                SELECT frame_index, video_time_ms, count(*)
                FROM skill_detections
                GROUP BY frame_index, video_time_ms
                ORDER BY frame_index
                """
            ).fetchall()
        return [
            FrameInfo(
                frame_index=int(row[0]),
                video_time_ms=int(row[1]),
                detection_count=int(row[2]),
                scene=(
                    str(row[3]) if self._is_analysis and row[3] is not None else None
                ),
                frame_brightness=(
                    float(row[4 if self._is_analysis else 3])
                    if self._schema_version >= 3
                    and row[4 if self._is_analysis else 3] is not None
                    else None
                ),
                brightness_state=(
                    str(row[5 if self._is_analysis else 4])
                    if self._schema_version >= 3
                    and row[5 if self._is_analysis else 4] is not None
                    else None
                ),
                brightness_darkened_triggered=(
                    bool(row[6 if self._is_analysis else 5])
                    if self._schema_version >= 3
                    else False
                ),
                brightness_recovery_triggered=(
                    bool(row[7 if self._is_analysis else 6])
                    if self._schema_version >= 3
                    else False
                ),
            )
            for row in rows
        ]

    def detections(self, frame_index: int) -> list[DetectionRow]:
        selection_columns = (
            ", selected, x_slot, rejection_reason"
            if self._schema_version >= 2
            else ""
        )
        raised_columns = (
            ", raised_flag, raised_offset_ratio"
            if self._schema_version >= 3
            else ""
        )
        rows = self._connection.execute(
            f"""
            SELECT detection_index, box_x1, box_y1, box_x2, box_y2,
                   roi_left, roi_top, roi_right, roi_bottom,
                   yolo_confidence, class_name, empty_probability, empty_flag,
                   skill_card_id, character_id, similarity, similarity_margin,
                   top_matches_json{selection_columns}{raised_columns},
                   native_state, state_probabilities, copy_probability, copy_flag
            FROM skill_detections
            WHERE frame_index = ?
            ORDER BY detection_index
            """,
            [int(frame_index)],
        ).fetchall()
        return [
            _detection_from_row(
                row,
                has_selection=self._schema_version >= 2,
                has_raised=self._schema_version >= 3,
            )
            for row in rows
        ]

    def rejected_frame_indices(self) -> set[int]:
        if self._schema_version < 2:
            return set()
        return {
            int(row[0])
            for row in self._connection.execute(
                "SELECT DISTINCT frame_index FROM skill_detections WHERE NOT selected"
            ).fetchall()
        }

    def events(self) -> list[FrameEvent]:
        """Return every sampled frame from a unified analysis database."""
        if not self._is_analysis:
            raise ValueError("Frame events are unavailable in legacy skill databases")
        diagnostic_columns = (
            ", ocr_lines_json, scene_diagnostics_json"
            if self._schema_version >= 6
            else ""
        )
        rows = self._connection.execute(
            f"""
            SELECT frame_index, video_time_ms, image_name, scene,
                   scene_detection_json, combined_text, scene_payload_json
                   {diagnostic_columns}
            FROM frame_events ORDER BY frame_index
            """
        ).fetchall()
        return [
            FrameEvent(
                frame_index=int(row[0]),
                video_time_ms=int(row[1]),
                image_name=str(row[2]),
                scene=str(row[3]) if row[3] is not None else None,
                scene_detection=json.loads(row[4]),
                combined_text=str(row[5]),
                scene_payload=json.loads(row[6]) if row[6] is not None else None,
                ocr_lines=(
                    tuple(json.loads(row[7])) if self._schema_version >= 6 else ()
                ),
                scene_diagnostics=(
                    json.loads(row[8])
                    if self._schema_version >= 6 and row[8] is not None
                    else None
                ),
            )
            for row in rows
        ]

    def close(self) -> None:
        self._connection.close()


VideoAnalysisDatabase = SkillEmbeddingDatabase


def _detection_from_row(
    row: tuple[Any, ...],
    *,
    has_selection: bool,
    has_raised: bool,
) -> DetectionRow:
    return DetectionRow(
        detection_index=int(row[0]),
        box_xyxy=(float(row[1]), float(row[2]), float(row[3]), float(row[4])),
        roi_xyxy=(int(row[5]), int(row[6]), int(row[7]), int(row[8])),
        yolo_confidence=float(row[9]),
        class_name=str(row[10]),
        empty_probability=float(row[11]),
        empty_flag=bool(row[12]),
        native_state=str(row[23]), state_probabilities=tuple(float(v) for v in row[24]),
        copy_probability=float(row[25]), copy_flag=bool(row[26]),
        skill_card_id=str(row[13]) if row[13] is not None else None,
        character_id=str(row[14]) if row[14] is not None else None,
        similarity=float(row[15]) if row[15] is not None else None,
        similarity_margin=float(row[16]) if row[16] is not None else None,
        top_matches=_parse_top_matches(row[17]),
        selected=bool(row[18]) if has_selection else True,
        x_slot=int(row[19]) if has_selection and row[19] is not None else None,
        rejection_reason=(
            str(row[20]) if has_selection and row[20] is not None else None
        ),
        raised_flag=bool(row[21]) if has_raised else False,
        raised_offset_ratio=(
            float(row[22]) if has_raised and row[22] is not None else None
        ),
    )


def _parse_top_matches(raw: Any) -> tuple[TopMatch, ...]:
    if not raw:
        return ()
    payload = json.loads(raw)
    matches: list[TopMatch] = []
    for entry in payload:
        matches.append(
            TopMatch(
                rank=int(entry.get("rank", len(matches) + 1)),
                skill_card_id=_optional_str(entry.get("skill_card_id")),
                character_id=_optional_str(entry.get("character_id")),
                similarity=float(entry.get("similarity", 0.0)),
                canonical_shard_path=_optional_str(entry.get("canonical_shard_path")),
                canonical_member_name=_optional_str(entry.get("canonical_member_name")),
                render_mode=_optional_str(entry.get("render_mode")),
                variant_index=(
                    int(entry["variant_index"])
                    if entry.get("variant_index") is not None
                    else None
                ),
            )
        )
    return tuple(matches)


def _optional_str(value: Any) -> str | None:
    return str(value) if value is not None else None


# ---------------------------------------------------------------------------
# Video access
# ---------------------------------------------------------------------------


class VideoFrameReader:
    """Random-access frame reader keyed by the DB's video_time_ms."""

    def __init__(
        self,
        video_path: str | Path,
        *,
        device: str = "cpu",
        decoder_factory: Any | None = None,
    ) -> None:
        self.video_path = Path(video_path).expanduser().resolve()
        if not self.video_path.is_file():
            raise FileNotFoundError(f"Video input not found: {self.video_path}")
        self._device = device
        try:
            if decoder_factory is None:
                from torchcodec.decoders import VideoDecoder

                decoder_factory = VideoDecoder
            self._decoder = decoder_factory(
                self.video_path,
                dimension_order="NHWC",
                device=device,
                seek_mode="exact",
            )
        except Exception as exc:
            raise ValueError(
                f"Unable to open video decoder for {self.video_path}: {exc}"
            ) from exc

    def frame_at(self, video_time_ms: int) -> Any:
        """Return the BGR frame playing at ``video_time_ms``.

        TorchCodec owns seek/index state for the lifetime of the reader.  Its
        timestamp API avoids recreating or scanning a decoder per GUI update.
        CPU is the default; a future tensor-first renderer can construct this
        reader on CUDA and defer conversion until the GUI needs a NumPy image.
        """
        if video_time_ms < 0:
            raise ValueError("video_time_ms must be non-negative")
        try:
            frame = self._decoder.get_frame_played_at(video_time_ms / 1000.0)
        except Exception as exc:
            raise ValueError(
                f"Unable to decode a frame near {video_time_ms}ms in {self.video_path}"
            ) from exc
        return _torchcodec_tensor_to_bgr(frame.data)

    def close(self) -> None:
        close = getattr(self._decoder, "close", None)
        if callable(close):
            close()


# ---------------------------------------------------------------------------
# Rendering helpers
# ---------------------------------------------------------------------------

# BGR palette reused for box outlines; the GUI converts to hex for labels.
_PALETTE_BGR: tuple[tuple[int, int, int], ...] = (
    (66, 135, 245),
    (60, 200, 80),
    (40, 90, 230),
    (200, 160, 40),
    (180, 70, 200),
    (40, 200, 200),
    (120, 120, 250),
    (90, 200, 150),
)


def _palette_bgr(index: int) -> tuple[int, int, int]:
    return _PALETTE_BGR[index % len(_PALETTE_BGR)]


def _palette_hex(index: int) -> str:
    b, g, r = _palette_bgr(index)
    return f"#{r:02x}{g:02x}{b:02x}"


def render_frame_overlay(
    frame_bgr: Any,
    detections: list[DetectionRow],
    *,
    selected_detection: int | None = None,
    ocr_lines: tuple[dict[str, Any], ...] = (),
    selected_ocr_line: int | None = None,
    diagnostics: dict[str, Any] | None = None,
    show_skills: bool = True,
    show_ocr: bool = True,
    show_regions: bool = True,
    scale: float = 1.0,
) -> Any:
    """Return a BGR copy of ``frame_bgr`` with detection boxes drawn."""
    import cv2

    image = frame_bgr.copy()
    for detection in detections if show_skills else ():
        color = _palette_bgr(detection.detection_index)
        x1, y1, x2, y2 = (int(round(value)) for value in detection.box_xyxy)
        thickness = 5 if detection.detection_index == selected_detection else 2
        cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)
        cv2.putText(
            image,
            str(detection.detection_index),
            (x1 + 3, max(y1 - 8, 16)),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.1,
            color,
            3,
            cv2.LINE_AA,
        )
    if show_ocr:
        import numpy as np

        for index, line in enumerate(ocr_lines):
            points = line.get("box") or []
            if len(points) < 2:
                continue
            polygon = np.asarray(points, dtype=np.int32).reshape((-1, 1, 2))
            selected = index == selected_ocr_line
            color = (40, 220, 255) if selected else (90, 210, 90)
            cv2.polylines(image, [polygon], True, color, 4 if selected else 2, cv2.LINE_AA)
            anchor = tuple(int(value) for value in polygon[0, 0])
            cv2.putText(
                image,
                f"ocr {index}",
                (anchor[0], max(anchor[1] - 5, 14)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
                cv2.LINE_AA,
            )
    if show_regions:
        for index, region in enumerate(_diagnostic_regions(diagnostics)):
            x1, y1, x2, y2 = (int(round(value)) for value in region["xyxy"])
            cv2.rectangle(image, (x1, y1), (x2, y2), (220, 80, 220), 2)
            cv2.putText(
                image,
                str(region.get("name") or f"region {index}"),
                (x1 + 2, max(y1 - 5, 14)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (220, 80, 220),
                2,
                cv2.LINE_AA,
            )
    if scale != 1.0:
        new_size = (
            max(1, int(image.shape[1] * scale)),
            max(1, int(image.shape[0] * scale)),
        )
        image = cv2.resize(image, new_size, interpolation=cv2.INTER_AREA)
    return image


def _diagnostic_regions(diagnostics: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not diagnostics:
        return []
    regions = [
        region
        for region in diagnostics.get("regions", [])
        if isinstance(region, dict) and len(region.get("xyxy") or []) == 4
    ]
    for name, fallback in (diagnostics.get("fallbacks") or {}).items():
        xyxy = fallback.get("region_xyxy") if isinstance(fallback, dict) else None
        if xyxy and len(xyxy) == 4:
            regions.append({"name": f"{name} fallback", "xyxy": xyxy})
    for field in diagnostics.get("fields", []):
        if not isinstance(field, dict):
            continue
        xyxy = field.get("region_xyxy")
        if xyxy and len(xyxy) == 4:
            source = field.get("selected_source") or field.get("source") or "candidate"
            regions.append({"name": f"{field.get('name', 'field')} {source}", "xyxy": xyxy})
        localizer = field.get("localizer")
        if isinstance(localizer, dict):
            for name, key in (("local search", "search_region_xyxy"), ("localized badge", "badge_box")):
                local_xyxy = localizer.get(key)
                if local_xyxy and len(local_xyxy) == 4:
                    regions.append({"name": f"{field.get('name', 'field')} {name}", "xyxy": local_xyxy})
    return regions


def _event_has_issue(event: FrameEvent | None) -> bool:
    if event is None:
        return False
    if event.scene is None or event.scene_detection.get("failure_reason"):
        return True
    diagnostics = event.scene_diagnostics or {}
    if any(field.get("issue") for field in diagnostics.get("fields", [])):
        return True
    return any(
        fallback.get("initial_issue") or fallback.get("final_issue")
        for fallback in (diagnostics.get("fallbacks") or {}).values()
        if isinstance(fallback, dict)
    )


def _bgr_to_photoimage(image_bgr: Any, master: Any) -> Any:
    import cv2
    import tkinter as tk

    ok, buffer = cv2.imencode(".png", image_bgr)
    if not ok:
        raise RuntimeError("Failed to PNG-encode frame for display")
    data = base64.b64encode(buffer.tobytes()).decode("ascii")
    return tk.PhotoImage(data=data, master=master)


def _fit_scale(width: int, height: int, max_width: int, max_height: int) -> float:
    if width <= 0 or height <= 0:
        return 1.0
    return min(max_width / width, max_height / height, 1.0)


# ---------------------------------------------------------------------------
# GUI
# ---------------------------------------------------------------------------


class SkillViewerApp:
    MAX_FRAME_WIDTH = 1100
    MAX_FRAME_HEIGHT = 760
    THUMB_HEIGHT = 110

    def __init__(
        self,
        *,
        database: SkillEmbeddingDatabase,
        reader: VideoFrameReader,
    ) -> None:
        import tkinter as tk
        from tkinter import ttk

        self._tk = tk
        self._ttk = ttk
        self.database = database
        self.reader = reader
        self.metadata = database.metadata()
        self.all_frames = database.frames()
        if not self.all_frames:
            raise ValueError("Analysis database has no frames to display")
        self.events_by_frame = (
            {event.frame_index: event for event in database.events()}
            if database._is_analysis
            else {}
        )
        self.rejected_skill_frames = database.rejected_frame_indices()
        self.frames = list(self.all_frames)

        self.current_index = 0
        self.selected_detection: int | None = None
        self.selected_ocr_line: int | None = None
        self._current_detections: list[DetectionRow] = []
        self._current_event: FrameEvent | None = None
        self._current_frame_bgr: Any = None
        self._frame_scale = 1.0
        self._image_refs: list[Any] = []  # keep PhotoImage refs alive

        self.root = tk.Tk()
        self.root.title("Kronos analysis debugger")
        self.root.geometry("1600x900")
        self._build_layout()
        self._bind_keys()
        self._show_current_frame()

    # -- layout -----------------------------------------------------------

    def _build_layout(self) -> None:
        tk, ttk = self._tk, self._ttk

        toolbar = ttk.Frame(self.root, padding=(8, 6))
        toolbar.pack(side=tk.TOP, fill=tk.X)
        ttk.Button(toolbar, text="◀ Prev", command=self.prev_frame).pack(side=tk.LEFT)
        ttk.Button(toolbar, text="Next ▶", command=self.next_frame).pack(side=tk.LEFT, padx=(4, 12))
        self.status_var = tk.StringVar()
        ttk.Label(toolbar, textvariable=self.status_var).pack(side=tk.LEFT)

        ttk.Label(toolbar, text="Jump to frame:").pack(side=tk.LEFT, padx=(16, 4))
        self.jump_var = tk.StringVar()
        jump_entry = ttk.Entry(toolbar, textvariable=self.jump_var, width=8)
        jump_entry.pack(side=tk.LEFT)
        jump_entry.bind("<Return>", lambda _event: self._jump_to_frame())
        ttk.Button(toolbar, text="Go", command=self._jump_to_frame).pack(side=tk.LEFT, padx=4)

        filters = ttk.Frame(self.root, padding=(8, 0, 8, 6))
        filters.pack(side=tk.TOP, fill=tk.X)
        ttk.Label(filters, text="Scene:").pack(side=tk.LEFT)
        self.scene_filter_var = tk.StringVar(value="all")
        scene_filter = ttk.Combobox(
            filters,
            textvariable=self.scene_filter_var,
            state="readonly",
            width=18,
            values=(
                "all",
                "unresolved",
                "character_select",
                "raid",
                "raid_pause",
                "raid_notification",
                "result",
            ),
        )
        scene_filter.pack(side=tk.LEFT, padx=(4, 12))
        scene_filter.bind("<<ComboboxSelected>>", lambda _event: self._apply_filters())
        ttk.Label(filters, text="Condition:").pack(side=tk.LEFT)
        self.condition_filter_var = tk.StringVar(value="all")
        condition_filter = ttk.Combobox(
            filters,
            textvariable=self.condition_filter_var,
            state="readonly",
            width=20,
            values=("all", "has skills", "rejected skills", "diagnostic issue"),
        )
        condition_filter.pack(side=tk.LEFT, padx=(4, 12))
        condition_filter.bind(
            "<<ComboboxSelected>>", lambda _event: self._apply_filters()
        )
        ttk.Label(filters, text="OCR contains:").pack(side=tk.LEFT)
        self.search_var = tk.StringVar()
        search = ttk.Entry(filters, textvariable=self.search_var, width=28)
        search.pack(side=tk.LEFT, padx=4)
        search.bind("<Return>", lambda _event: self._apply_filters())
        ttk.Button(filters, text="Filter", command=self._apply_filters).pack(side=tk.LEFT)
        ttk.Button(filters, text="Clear", command=self._clear_filters).pack(
            side=tk.LEFT, padx=(4, 16)
        )
        self.show_ocr_var = tk.BooleanVar(value=True)
        self.show_regions_var = tk.BooleanVar(value=True)
        self.show_skills_var = tk.BooleanVar(value=True)
        for text, variable in (
            ("OCR", self.show_ocr_var),
            ("Fields", self.show_regions_var),
            ("Skills", self.show_skills_var),
        ):
            ttk.Checkbutton(
                filters,
                text=text,
                variable=variable,
                command=self._render_canvas,
            ).pack(side=tk.LEFT, padx=3)

        paned = ttk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        paned.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        left = ttk.Frame(paned)
        self.canvas = tk.Canvas(left, background="#101014", highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.canvas.bind("<Button-1>", self._on_canvas_click)
        self.scrub_var = tk.DoubleVar(value=0.0)
        self.scrubber = ttk.Scale(
            left,
            from_=0,
            to=max(0, len(self.frames) - 1),
            variable=self.scrub_var,
            command=self._on_scrub,
        )
        self.scrubber.pack(side=tk.BOTTOM, fill=tk.X, padx=8, pady=6)
        paned.add(left, weight=3)

        right = ttk.Frame(paned, width=460)
        right.pack_propagate(False)
        self._panel_canvas = tk.Canvas(right, highlightthickness=0, width=460)
        scrollbar = ttk.Scrollbar(right, orient=tk.VERTICAL, command=self._panel_canvas.yview)
        self._panel_inner = ttk.Frame(self._panel_canvas)
        self._panel_inner.bind(
            "<Configure>",
            lambda _event: self._panel_canvas.configure(
                scrollregion=self._panel_canvas.bbox("all")
            ),
        )
        self._panel_window = self._panel_canvas.create_window(
            (0, 0), window=self._panel_inner, anchor="nw"
        )
        self._panel_canvas.bind(
            "<Configure>",
            lambda event: self._panel_canvas.itemconfigure(self._panel_window, width=event.width),
        )
        self._panel_canvas.configure(yscrollcommand=scrollbar.set)
        self._panel_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self._panel_canvas.bind_all("<MouseWheel>", self._on_mousewheel)
        paned.add(right, weight=1)

    def _bind_keys(self) -> None:
        self.root.bind("<Left>", lambda _event: self.prev_frame())
        self.root.bind("<Right>", lambda _event: self.next_frame())
        self.root.bind("<Escape>", lambda _event: self.root.destroy())

    # -- navigation -------------------------------------------------------

    def prev_frame(self) -> None:
        if self.current_index > 0:
            self.current_index -= 1
            self._clear_selection()
            self._show_current_frame()

    def next_frame(self) -> None:
        if self.current_index < len(self.frames) - 1:
            self.current_index += 1
            self._clear_selection()
            self._show_current_frame()

    def _jump_to_frame(self) -> None:
        raw = self.jump_var.get().strip()
        if not raw:
            return
        try:
            target = int(raw)
        except ValueError:
            return
        nearest = min(
            range(len(self.frames)),
            key=lambda idx: abs(self.frames[idx].frame_index - target),
        )
        self.current_index = nearest
        self._clear_selection()
        self._show_current_frame()

    def _clear_selection(self) -> None:
        self.selected_detection = None
        self.selected_ocr_line = None

    def _clear_filters(self) -> None:
        self.scene_filter_var.set("all")
        self.condition_filter_var.set("all")
        self.search_var.set("")
        self._apply_filters()

    def _apply_filters(self) -> None:
        previous_frame = (
            self.frames[self.current_index].frame_index if self.frames else None
        )
        scene_filter = self.scene_filter_var.get()
        condition_filter = self.condition_filter_var.get()
        search = self.search_var.get().strip().casefold()
        frames: list[FrameInfo] = []
        for frame in self.all_frames:
            event = self.events_by_frame.get(frame.frame_index)
            scene = event.scene if event is not None else frame.scene
            if scene_filter == "unresolved" and scene is not None:
                continue
            if scene_filter not in ("all", "unresolved") and scene != scene_filter:
                continue
            if condition_filter == "has skills" and frame.detection_count == 0:
                continue
            if (
                condition_filter == "rejected skills"
                and frame.frame_index not in self.rejected_skill_frames
            ):
                continue
            if condition_filter == "diagnostic issue" and not _event_has_issue(event):
                continue
            if search and (event is None or search not in event.combined_text.casefold()):
                continue
            frames.append(frame)
        self.frames = frames
        if not frames:
            self.current_index = 0
            self._current_event = None
            self._current_detections = []
            self.status_var.set("No frames match the active filters")
            self.canvas.delete("all")
            self._render_panel()
            return
        self.current_index = min(
            range(len(frames)),
            key=lambda index: abs(frames[index].frame_index - (previous_frame or 0)),
        )
        self.scrubber.configure(to=max(0, len(frames) - 1))
        self._clear_selection()
        self._show_current_frame()

    def _on_scrub(self, raw_value: str) -> None:
        if not self.frames:
            return
        target = min(max(int(round(float(raw_value))), 0), len(self.frames) - 1)
        if target != self.current_index:
            self.current_index = target
            self._clear_selection()
            self._show_current_frame()

    def _on_mousewheel(self, event: Any) -> None:
        self._panel_canvas.yview_scroll(int(-event.delta / 120), "units")

    # -- rendering --------------------------------------------------------

    def _show_current_frame(self) -> None:
        if not self.frames:
            return
        frame_info = self.frames[self.current_index]
        self._current_event = self.events_by_frame.get(frame_info.frame_index)
        self._current_detections = self.database.detections(frame_info.frame_index)
        self._current_frame_bgr = self.reader.frame_at(frame_info.video_time_ms)
        height, width = self._current_frame_bgr.shape[:2]
        self._frame_scale = _fit_scale(
            width, height, self.MAX_FRAME_WIDTH, self.MAX_FRAME_HEIGHT
        )
        brightness_status = (
            f"{frame_info.brightness_state} "
            f"({frame_info.frame_brightness:.1f})  ·  "
            if frame_info.frame_brightness is not None
            else ""
        )
        self.status_var.set(
            f"frame {frame_info.frame_index}  ·  {frame_info.video_time_ms} ms  ·  "
            f"{frame_info.scene or 'unresolved'}  ·  "
            f"{frame_info.detection_count} detection(s)  ·  "
            f"{brightness_status}"
            f"[{self.current_index + 1}/{len(self.frames)}]"
        )
        self.scrub_var.set(float(self.current_index))
        self._render_canvas()
        self._render_panel()

    def _render_canvas(self) -> None:
        image = render_frame_overlay(
            self._current_frame_bgr,
            self._current_detections,
            selected_detection=self.selected_detection,
            ocr_lines=self._current_event.ocr_lines if self._current_event else (),
            selected_ocr_line=self.selected_ocr_line,
            diagnostics=(
                self._current_event.scene_diagnostics if self._current_event else None
            ),
            show_skills=self.show_skills_var.get(),
            show_ocr=self.show_ocr_var.get(),
            show_regions=self.show_regions_var.get(),
            scale=self._frame_scale,
        )
        photo = _bgr_to_photoimage(image, self.canvas)
        self._frame_photo = photo  # keep a strong reference
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor=self._tk.NW, image=photo)
        self.canvas.configure(scrollregion=(0, 0, image.shape[1], image.shape[0]))

    def _on_canvas_click(self, event: Any) -> None:
        import cv2
        import numpy as np

        scale = self._frame_scale or 1.0
        image_x = (self.canvas.canvasx(event.x)) / scale
        image_y = (self.canvas.canvasy(event.y)) / scale
        hit: int | None = None
        for detection in self._current_detections:
            x1, y1, x2, y2 = detection.box_xyxy
            if x1 <= image_x <= x2 and y1 <= image_y <= y2:
                hit = detection.detection_index
                break
        self.selected_detection = hit
        self.selected_ocr_line = None
        if hit is None and self._current_event is not None:
            for index, line in enumerate(self._current_event.ocr_lines):
                points = line.get("box") or []
                if len(points) < 3:
                    continue
                polygon = np.asarray(points, dtype=np.float32)
                if cv2.pointPolygonTest(polygon, (image_x, image_y), False) >= 0:
                    self.selected_ocr_line = index
                    break
        self._render_canvas()
        self._render_panel()

    def _render_panel(self) -> None:
        tk, ttk = self._tk, self._ttk
        for child in self._panel_inner.winfo_children():
            child.destroy()
        self._image_refs.clear()

        if self._current_event is not None:
            self._render_event_summary(self._current_event)
            self._render_diagnostics(self._current_event)
            self._render_ocr_lines(self._current_event)

        for detection in self._current_detections:
            self._render_detection_card(detection)

        if not self._current_detections:
            ttk.Label(self._panel_inner, text="No detections on this frame.").pack(
                anchor="w", padx=8, pady=8
            )

    def _render_event_summary(self, event: FrameEvent) -> None:
        tk, ttk = self._tk, self._ttk
        detection = event.scene_detection
        scene = event.scene or "unresolved"
        failure = detection.get("failure_reason") or "none"
        card = ttk.LabelFrame(
            self._panel_inner, text=f"Frame analysis · {scene}", padding=(8, 6)
        )
        card.pack(fill=tk.X, padx=6, pady=5)
        ttk.Label(
            card,
            text=f"failure: {failure}\nmatched scenes: {', '.join(detection.get('matched_scenes', [])) or '—'}",
            justify=tk.LEFT,
        ).pack(anchor="w")
        matches: list[str] = []
        for matched_scene, entries in detection.get("matched_keywords", {}).items():
            for entry in entries:
                line = entry.get("line_index")
                suffix = f" · OCR #{line}" if line is not None else ""
                matches.append(
                    f"{matched_scene}: {entry.get('keyword')} {float(entry.get('score', 0.0)):.1f}{suffix}"
                )
        if matches:
            ttk.Label(card, text="\n".join(matches), justify=tk.LEFT).pack(
                anchor="w", pady=(5, 0)
            )
        payload = json.dumps(event.scene_payload, ensure_ascii=False, indent=2)
        ttk.Label(
            card,
            text=f"\nParsed payload\n{payload}",
            justify=tk.LEFT,
            wraplength=420,
        ).pack(anchor="w")

    def _render_diagnostics(self, event: FrameEvent) -> None:
        tk, ttk = self._tk, self._ttk
        diagnostics = event.scene_diagnostics
        if diagnostics is None:
            message = "No scene-specific extraction diagnostics on this frame."
            ttk.Label(
                self._panel_inner,
                text=message,
                foreground="#8a6d3b",
                wraplength=430,
            ).pack(anchor="w", padx=10, pady=5)
            return
        card = ttk.LabelFrame(self._panel_inner, text="Field evidence", padding=(8, 6))
        card.pack(fill=tk.X, padx=6, pady=5)
        fields = diagnostics.get("fields") or []
        if fields:
            for field in fields:
                lines = [
                    f"OCR #{line.get('line_index')} {line.get('text')!r}"
                    for line in field.get("lines", [])
                    if line is not None
                ]
                issue = f" · {field.get('issue')}" if field.get("issue") else ""
                text = (
                    f"{field.get('name')}: {field.get('value')!r}\n"
                    f"  source={field.get('source')}{issue}"
                )
                if lines:
                    text += "\n  " + "\n  ".join(lines)
                classifier = field.get("classifier")
                if isinstance(classifier, dict):
                    text += (
                        "\n  classifier="
                        f"raw {classifier.get('raw_value')!r} "
                        f"({classifier.get('raw_confidence')!r}), "
                        f"final {classifier.get('final_value')!r}, "
                        f"color={classifier.get('color_state')!r}, "
                        f"issue={classifier.get('issue')!r}"
                    )
                ttk.Label(card, text=text, justify=tk.LEFT, wraplength=410).pack(
                    anchor="w", pady=2
                )
        else:
            ttk.Label(
                card,
                text=json.dumps(diagnostics, ensure_ascii=False, indent=2),
                justify=tk.LEFT,
                wraplength=410,
            ).pack(anchor="w")
        fallbacks = diagnostics.get("fallbacks") or {}
        if fallbacks:
            ttk.Separator(card).pack(fill=tk.X, pady=6)
            ttk.Label(card, text="Fallback OCR", font=("TkDefaultFont", 9, "bold")).pack(
                anchor="w"
            )
            for name, fallback in fallbacks.items():
                lines = ", ".join(
                    repr(line.get("text", "")) for line in fallback.get("lines", [])
                ) or "no recognized lines"
                ttk.Label(
                    card,
                    text=(
                        f"{name}: attempted={fallback.get('attempted', False)} "
                        f"accepted={fallback.get('accepted', False)}\n"
                        f"  initial={fallback.get('initial_issue')} "
                        f"final={fallback.get('final_issue')}\n  {lines}"
                    ),
                    justify=tk.LEFT,
                    wraplength=410,
                ).pack(anchor="w", pady=2)

    def _render_ocr_lines(self, event: FrameEvent) -> None:
        tk, ttk = self._tk, self._ttk
        card = ttk.LabelFrame(
            self._panel_inner,
            text=f"OCR recognition · {len(event.ocr_lines)} line(s)",
            padding=(8, 6),
        )
        card.pack(fill=tk.X, padx=6, pady=5)
        if not event.ocr_lines:
            ttk.Label(
                card,
                text=event.combined_text or "No OCR text recognized.",
                justify=tk.LEFT,
                wraplength=410,
            ).pack(anchor="w")
            return
        for index, line in enumerate(event.ocr_lines):
            score = line.get("score")
            score_text = f"{float(score):.3f}" if score is not None else "n/a"
            selected = index == self.selected_ocr_line
            button = ttk.Button(
                card,
                text=f"#{index}  [{score_text}]  {line.get('text', '')}",
                command=lambda line_index=index: self._select_ocr(line_index),
            )
            button.pack(fill=tk.X, anchor="w", pady=1)
            if selected:
                button.state(["pressed"])

    def _select_ocr(self, line_index: int) -> None:
        self.selected_detection = None
        self.selected_ocr_line = line_index
        self._render_canvas()
        self._render_panel()

    def _render_detection_card(self, detection: DetectionRow) -> None:
        tk, ttk = self._tk, self._ttk
        color = _palette_hex(detection.detection_index)
        selected = detection.detection_index == self.selected_detection
        selection_status = (
            f"slot {detection.x_slot + 1}"
            if detection.selected and detection.x_slot is not None
            else detection.rejection_reason or "selected"
        )
        if detection.raised_flag:
            selection_status = f"{selection_status}, RAISED"
        title = (
            f"#{detection.detection_index} [{selection_status}]  "
            f"{detection.skill_card_id or '— unmatched —'}"
        )
        card = ttk.LabelFrame(self._panel_inner, text=title, padding=(8, 6))
        card.pack(fill=tk.X, padx=6, pady=5)
        card.bind("<Button-1>", lambda _e, idx=detection.detection_index: self._select(idx))

        swatch_row = ttk.Frame(card)
        swatch_row.pack(fill=tk.X)
        tk.Label(swatch_row, text="   ", background=color).pack(side=tk.LEFT, padx=(0, 6))
        marker = "● selected" if selected else "click box / card to select"
        ttk.Label(swatch_row, text=marker, foreground=color if selected else "#888").pack(
            side=tk.LEFT
        )

        empty_text = (
            f"EMPTY (p={detection.empty_probability:.3f})"
            if detection.empty_flag
            else f"{detection.native_state} (p_empty={detection.empty_probability:.3f})"
        ) + f" | copy={detection.copy_flag} (p={detection.copy_probability:.3f})"
        margin_text = (
            f"{detection.similarity_margin:.4f}"
            if detection.similarity_margin is not None
            else "n/a"
        )
        similarity_text = (
            f"{detection.similarity:.4f}"
            if detection.similarity is not None
            else "n/a"
        )
        details = (
            f"similarity: {similarity_text}\n"
            f"margin: {margin_text}\n"
            f"character: {detection.character_id or '—'}\n"
            f"yolo conf: {detection.yolo_confidence:.3f}\n"
            f"raised offset: "
            f"{detection.raised_offset_ratio if detection.raised_offset_ratio is not None else 'n/a'}\n"
            f"{empty_text}"
        )
        ttk.Label(card, text=details, justify=tk.LEFT, font=("TkDefaultFont", 10)).pack(
            anchor="w", pady=(4, 6)
        )

        self._render_comparison(card, detection)

    def _render_comparison(self, card: Any, detection: DetectionRow) -> None:
        tk, ttk = self._tk, self._ttk
        ttk.Label(card, text="detected vs. top-K canonical:", font=("TkDefaultFont", 9, "bold")).pack(
            anchor="w"
        )
        row = ttk.Frame(card)
        row.pack(anchor="w", pady=(2, 0))

        crop_photo = self._detected_crop_photo(detection)
        detected_cell = ttk.Frame(row)
        detected_cell.pack(side=tk.LEFT, padx=(0, 8))
        if crop_photo is not None:
            label = ttk.Label(detected_cell, image=crop_photo)
            label.image = crop_photo
            label.pack()
        ttk.Label(detected_cell, text="detected", font=("TkDefaultFont", 8)).pack()

        for match in detection.top_matches[:5]:
            cell = ttk.Frame(row)
            cell.pack(side=tk.LEFT, padx=4)
            thumb = self._canonical_photo(match.canonical_shard_path, match.canonical_member_name)
            if thumb is not None:
                thumb_label = ttk.Label(cell, image=thumb)
                thumb_label.image = thumb
                thumb_label.pack()
            else:
                ttk.Label(cell, text="(no img)", font=("TkDefaultFont", 8)).pack()
            caption = f"{match.rank}. {match.similarity:.3f}"
            ttk.Label(cell, text=caption, font=("TkDefaultFont", 8)).pack()
            card_caption = (match.skill_card_id or "—")[:14]
            ttk.Label(cell, text=card_caption, font=("TkDefaultFont", 8)).pack()
            character_caption = (match.character_id or "—")[:14]
            ttk.Label(cell, text=character_caption, font=("TkDefaultFont", 8)).pack()

    def _select(self, detection_index: int) -> None:
        self.selected_detection = detection_index
        self.selected_ocr_line = None
        self._render_canvas()
        self._render_panel()

    # -- thumbnails -------------------------------------------------------

    def _detected_crop_photo(self, detection: DetectionRow) -> Any | None:
        import cv2

        if self._current_frame_bgr is None:
            return None
        height, width = self._current_frame_bgr.shape[:2]
        x1, y1, x2, y2 = detection.box_xyxy
        left = max(0, int(round(x1)))
        top = max(0, int(round(y1)))
        right = min(width, int(round(x2)))
        bottom = min(height, int(round(y2)))
        if right <= left or bottom <= top:
            return None
        crop = self._current_frame_bgr[top:bottom, left:right]
        photo = self._scaled_photo(crop)
        if photo is not None:
            self._image_refs.append(photo)
        return photo

    def _canonical_photo(self, shard_path: str | None, member_name: str | None) -> Any | None:
        import cv2
        import numpy as np
        import tarfile

        if not shard_path or not member_name:
            return None
        shard = Path(shard_path)
        if not shard.is_file():
            return None
        try:
            with tarfile.open(shard, mode="r:") as archive:
                extracted = archive.extractfile(member_name)
                if extracted is None:
                    return None
                payload = extracted.read()
        except (KeyError, OSError, tarfile.TarError):
            return None
        image = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            return None
        photo = self._scaled_photo(image)
        if photo is not None:
            self._image_refs.append(photo)
        return photo

    def _scaled_photo(self, image_bgr: Any) -> Any | None:
        import cv2

        height, width = image_bgr.shape[:2]
        if height <= 0 or width <= 0:
            return None
        scale = self.THUMB_HEIGHT / height
        new_size = (max(1, int(width * scale)), max(1, int(height * scale)))
        resized = cv2.resize(image_bgr, new_size, interpolation=cv2.INTER_AREA)
        return _bgr_to_photoimage(resized, self._panel_inner)

    # -- lifecycle --------------------------------------------------------

    def run(self) -> None:
        try:
            self.root.mainloop()
        finally:
            self.reader.close()
            self.database.close()


def run_viewer(
    *,
    video_path: str | Path,
    database_path: str | Path,
) -> None:
    database = SkillEmbeddingDatabase(database_path)
    metadata = database.metadata()
    resolved_video = Path(video_path) if video_path else Path(metadata.source_video_path)
    reader = VideoFrameReader(resolved_video)
    app = SkillViewerApp(database=database, reader=reader)
    app.run()


AnalysisViewerApp = SkillViewerApp
AnalysisDatabase = SkillEmbeddingDatabase
run_analysis_viewer = run_viewer


__all__ = [
    "DetectionRow",
    "FrameInfo",
    "RunMetadata",
    "SkillEmbeddingDatabase",
    "VideoAnalysisDatabase",
    "FrameEvent",
    "VideoFrameReader",
    "run_viewer",
    "SkillViewerApp",
    "AnalysisViewerApp",
    "AnalysisDatabase",
    "run_analysis_viewer",
]
