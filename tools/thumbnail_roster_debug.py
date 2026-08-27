"""Debug thumbnail roster detection and character retrieval.

The script keeps low YOLO scores as proposals, uses row geometry to admit weak
boxes only into missing six-slot positions, and compares accepted crops against
the public SchaleDB portrait for the resolved numeric student ID.

Example:

    uv run python tools/thumbnail_roster_debug.py \
        --input samples/thumbnails/S87/A8hImTJcmY4.jpg \
        --input samples/thumbnails/S87/oyhGfTh_W5s.jpg \
        --cache D:/kronos-training/portrait-canonical/portrait_embeddings.duckdb \
        --students-json D:/projects/shittim/tmp/students.min.json
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import glob
import json
from pathlib import Path
import re
import sys
from typing import Any


def _ensure_workspace_paths() -> Path:
    root = Path(__file__).resolve().parents[1]
    for path in (root / "src", root / "packages" / "kronos-shared" / "src"):
        value = str(path)
        if value not in sys.path:
            sys.path.insert(0, value)
    return root


ROOT = _ensure_workspace_paths()

from kronos_analyzer.character_prediction import CharacterCardPredictor  # noqa: E402
from kronos_analyzer.character_recognition import (  # noqa: E402
    CharacterRecognitionConfig,
    CharacterRecognizer,
)
from kronos_analyzer.inference_layers import (  # noqa: E402
    ArcFaceModelConfig,
    CharacterArcFaceLayer,
    YOLOModelConfig,
    YOLOModelLayer,
)
from kronos_analyzer.ort_runtime import OrtRuntimeConfig  # noqa: E402
from kronos_analyzer.student_identity import (  # noqa: E402
    DEFAULT_PORTRAIT_URL_TEMPLATE,
    DEFAULT_STUDENT_DATA_URL,
    DEFAULT_STUDENT_DATA_URL_EN,
    StudentIdentityResolver,
    student_portrait_url,
)
from kronos_analyzer.thumbnail_roster import (  # noqa: E402
    ThumbnailPortraitCandidate,
    ThumbnailRosterAnalyzer,
    ThumbnailRosterConfig,
    ThumbnailRosterResult,
)
from kronos_analyzer.thumbnail_roster_report import (  # noqa: E402
    write_thumbnail_roster_report,
)


_SAFE_NAME = re.compile(r"[^A-Za-z0-9_.-]+")


def parse_canvas_size(value: str) -> tuple[int, int]:
    match = re.fullmatch(r"\s*(\d+)\s*[xX]\s*(\d+)\s*", value)
    if match is None:
        raise argparse.ArgumentTypeError("canvas size must be WIDTHxHEIGHT")
    width, height = (int(part) for part in match.groups())
    if width <= 0 or height <= 0:
        raise argparse.ArgumentTypeError("canvas dimensions must be positive")
    return width, height


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="thumbnail-roster-debug")
    parser.add_argument(
        "--input",
        action="append",
        required=True,
        help="Image, directory, or glob. Repeat for more inputs.",
    )
    parser.add_argument("--glob", default="*.jpg", help="Directory input glob.")
    parser.add_argument("--yolo-model", type=Path, default=ROOT / "outputs/yolo.onnx")
    parser.add_argument(
        "--character-model",
        type=Path,
        default=ROOT / "outputs/kronos_arcface.onnx",
    )
    parser.add_argument(
        "--cache",
        type=Path,
        default=Path(r"D:\kronos-training\portrait-canonical\portrait_embeddings.duckdb"),
        help="Canonical portrait embedding DuckDB matching --character-model.",
    )
    parser.add_argument(
        "--students-json",
        type=Path,
        default=None,
        help="SchaleDB students.min.json; downloaded into the output cache when omitted.",
    )
    parser.add_argument(
        "--students-url",
        default=DEFAULT_STUDENT_DATA_URL,
        help="Fallback Japanese student metadata URL.",
    )
    parser.add_argument(
        "--students-en-json",
        type=Path,
        default=None,
        help="English SchaleDB students.min.json; downloaded into the output cache when omitted.",
    )
    parser.add_argument(
        "--students-en-url",
        default=DEFAULT_STUDENT_DATA_URL_EN,
        help="Fallback English student metadata URL.",
    )
    parser.add_argument(
        "--portrait-url-template",
        default=DEFAULT_PORTRAIT_URL_TEMPLATE,
        help="Reference URL template containing {student_id}.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "tmp/thumbnail-roster-debug",
    )
    parser.add_argument(
        "--provider",
        choices=("tensorrt", "cuda", "cpu"),
        default="cpu",
    )
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--input-size", type=int, default=1280)
    parser.add_argument("--proposal-confidence", type=float, default=0.05)
    parser.add_argument("--anchor-confidence", type=float, default=0.25)
    parser.add_argument("--nms-iou", type=float, default=0.50)
    parser.add_argument("--minimum-similarity", type=float, default=0.45)
    parser.add_argument("--minimum-margin", type=float, default=0.12)
    parser.add_argument("--topk", type=int, default=5)
    parser.add_argument(
        "--yolo-canvas-fallback",
        "--yolo-empty-1080p-fallback",
        dest="yolo_canvas_fallback",
        action="store_true",
        help=(
            "If the normal YOLO pass cannot reconstruct a team, retry after "
            "centering the image on a black canvas."
        ),
    )
    parser.add_argument(
        "--yolo-fallback-canvas-size",
        type=parse_canvas_size,
        default=(1920, 1080),
        metavar="WIDTHxHEIGHT",
        help="Fallback canvas size (default: 1920x1080).",
    )
    parser.add_argument(
        "--no-references",
        action="store_true",
        help="Skip CDN portrait downloads and crop/reference comparison sheets.",
    )
    parser.add_argument(
        "--no-html",
        action="store_true",
        help="Skip the default output/index.html report.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    image_paths = resolve_inputs(args.input, args.glob)
    if not image_paths:
        raise ValueError("No input images resolved")
    args.output.mkdir(parents=True, exist_ok=True)

    fallback_canvas_width, fallback_canvas_height = args.yolo_fallback_canvas_size
    config = ThumbnailRosterConfig(
        proposal_confidence=args.proposal_confidence,
        anchor_confidence=args.anchor_confidence,
        nms_iou_threshold=args.nms_iou,
        minimum_similarity=args.minimum_similarity,
        minimum_similarity_margin=args.minimum_margin,
        retry_on_failed_layout_canvas=args.yolo_canvas_fallback,
        fallback_canvas_width=fallback_canvas_width,
        fallback_canvas_height=fallback_canvas_height,
    )
    runtime = OrtRuntimeConfig(
        preferred_provider=args.provider,
        cuda_device_id=args.device_id,
    )
    detector = YOLOModelLayer(
        YOLOModelConfig(
            model_path=args.yolo_model,
            runtime=runtime,
            input_size=(args.input_size, args.input_size),
            confidence_threshold=config.proposal_confidence,
        )
    )
    character_layer = CharacterArcFaceLayer(
        ArcFaceModelConfig(model_path=args.character_model, runtime=runtime)
    )
    predictor = CharacterCardPredictor(character_layer)
    recognizer = CharacterRecognizer.from_cache(
        character_layer,
        args.cache,
        CharacterRecognitionConfig(top_k=args.topk),
    )
    analyzer = ThumbnailRosterAnalyzer(detector, predictor, recognizer, config)
    students_path = args.students_json or download_student_table(
        args.students_url,
        args.output / "_cache/students.min.json",
    )
    students_en_path = args.students_en_json or download_student_table(
        args.students_en_url,
        args.output / "_cache/students.en.min.json",
    )
    student_resolver = StudentIdentityResolver.from_json(students_path, en_path=students_en_path)

    reference_cache = args.output / "_cache/references"
    run_results: list[dict[str, object]] = []
    for image_path in image_paths:
        print(f"processing {image_path}")
        payload = debug_image(
            image_path=image_path,
            output_dir=args.output / image_path.stem,
            analyzer=analyzer,
            student_resolver=student_resolver,
            reference_cache=reference_cache,
            portrait_url_template=args.portrait_url_template,
            download_references=not args.no_references,
        )
        run_results.append(payload)
    summary = {
        "config": asdict(config),
        "input_size": args.input_size,
        "provider": args.provider,
        "images": run_results,
    }
    summary_path = args.output / "run-summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(summary_path.resolve())
    if not args.no_html:
        report_path = write_thumbnail_roster_report(
            summary,
            args.output / "index.html",
        )
        print(report_path.resolve())
    return 0


def resolve_inputs(values: list[str], directory_glob: str) -> list[Path]:
    resolved: list[Path] = []
    for value in values:
        path = Path(value)
        if path.is_file():
            resolved.append(path.resolve())
            continue
        if path.is_dir():
            resolved.extend(sorted(item.resolve() for item in path.glob(directory_glob)))
            continue
        resolved.extend(
            sorted(
                Path(item).resolve()
                for item in glob.glob(value)
                if Path(item).is_file()
            )
        )
    unique: dict[str, Path] = {}
    for path in resolved:
        unique.setdefault(str(path).casefold(), path)
    return list(unique.values())


def download_student_table(url: str, output_path: Path) -> Path:
    if output_path.is_file():
        return output_path
    import httpx

    response = httpx.get(
        url,
        timeout=60.0,
        follow_redirects=True,
        headers={"User-Agent": "kronos-thumbnail-roster-debug/1.0"},
    )
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict) or not payload:
        raise ValueError("Student metadata response did not contain a non-empty object")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(payload, ensure_ascii=False),
        encoding="utf-8",
    )
    return output_path


def debug_image(
    *,
    image_path: Path,
    output_dir: Path,
    analyzer: ThumbnailRosterAnalyzer,
    student_resolver: StudentIdentityResolver,
    reference_cache: Path,
    portrait_url_template: str,
    download_references: bool,
) -> dict[str, object]:
    import cv2

    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"OpenCV could not read image: {image_path}")
    output_dir.mkdir(parents=True, exist_ok=True)
    result = analyzer.analyze(image)
    result_payload = asdict(result)
    result_payload["image"] = str(image_path)
    result_payload["teams"] = []

    overlay = image.copy()
    candidates_overlay = draw_candidate_overlay(image, result, analyzer.config)
    cv2.imwrite(str(output_dir / "candidates.jpg"), candidates_overlay)
    colors = (
        (36, 220, 36),
        (255, 150, 0),
        (30, 30, 255),
        (220, 0, 220),
        (0, 180, 220),
        (220, 220, 0),
        (255, 80, 80),
        (80, 255, 180),
    )

    for team_index, team in enumerate(result.teams):
        color = colors[team_index % len(colors)]
        x1, y1, x2, y2 = (int(round(value)) for value in team.bounds)
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 1)
        team_payload = asdict(team)
        team_payload["slots"] = []
        for slot in team.slots:
            slot_payload = asdict(slot)
            slot_payload["student"] = None
            slot_payload["crop_path"] = None
            slot_payload["reference_path"] = None
            slot_payload["comparison_path"] = None
            slot_payload["portrait_url"] = None
            if slot.box is None:
                team_payload["slots"].append(slot_payload)
                continue

            bx1, by1, bx2, by2 = slot.box
            crop = image[by1:by2, bx1:bx2].copy()
            safe_identity = _safe_name(slot.character_id or slot.state)
            stem = (
                f"team_{team_index:02d}_row_{team.row_index:02d}_"
                f"col_{team.column_index:02d}_slot_{slot.slot_index:02d}_"
                f"{safe_identity}"
            )
            crop_dir = output_dir / "crops"
            crop_dir.mkdir(parents=True, exist_ok=True)
            crop_path = crop_dir / f"{stem}.png"
            cv2.imwrite(str(crop_path), crop)
            slot_payload["crop_path"] = str(crop_path)

            label = (
                f"T{team_index + 1}:{slot.slot_index + 1} "
                f"{slot.character_id or slot.state} "
                f"y={slot.yolo_confidence:.3f}"
            )
            if slot.similarity is not None and slot.similarity_margin is not None:
                label += f" s={slot.similarity:.3f} m={slot.similarity_margin:.3f}"
            if slot.star_state is not None and slot.star_confidence is not None:
                label += f" star={slot.star_state}:{slot.star_confidence:.3f}"
            thickness = 3 if slot.detection_strength == "recovered" else 2
            cv2.rectangle(overlay, (bx1, by1), (bx2, by2), color, thickness)
            _draw_label(overlay, label, bx1, max(14, by1 - 4), color)

            if slot.character_id is not None:
                resolution = student_resolver.resolve(slot.character_id)
                slot_payload["student_resolution"] = _resolution_payload(resolution)
                if resolution.resolved is not None:
                    student = resolution.resolved
                    portrait_url = student_portrait_url(
                        student.student_id,
                        portrait_url_template,
                    )
                    slot_payload["student"] = asdict(student)
                    slot_payload["portrait_url"] = portrait_url
                    if download_references:
                        try:
                            reference_path = download_reference_portrait(
                                student.student_id,
                                portrait_url,
                                reference_cache,
                            )
                            comparisons_dir = output_dir / "comparisons"
                            comparisons_dir.mkdir(parents=True, exist_ok=True)
                            comparison_path = comparisons_dir / f"{stem}.jpg"
                            write_comparison(
                                crop,
                                reference_path,
                                comparison_path,
                                left_label=(
                                    f"{slot.character_id} "
                                    f"y={slot.yolo_confidence:.3f} "
                                    f"s={slot.similarity:.3f} "
                                    f"m={slot.similarity_margin:.3f} "
                                    f"star={slot.star_state or '?'}"
                                ),
                                right_label=(
                                    f"{student.student_id} "
                                    f"{student.display_name}"
                                ),
                            )
                            slot_payload["reference_path"] = str(reference_path)
                            slot_payload["comparison_path"] = str(comparison_path)
                        except Exception as exc:
                            slot_payload["reference_error"] = str(exc)
            team_payload["slots"].append(slot_payload)
        result_payload["teams"].append(team_payload)

    overlay_path = output_dir / "overlay.jpg"
    cv2.imwrite(str(overlay_path), overlay)
    result_payload["overlay_path"] = str(overlay_path)
    result_payload["candidates_overlay_path"] = str(output_dir / "candidates.jpg")
    result_path = output_dir / "result.json"
    result_path.write_text(
        json.dumps(result_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    result_payload["result_path"] = str(result_path)
    return result_payload


def draw_candidate_overlay(
    image: Any,
    result: ThumbnailRosterResult,
    config: ThumbnailRosterConfig,
) -> Any:
    import cv2

    overlay = image.copy()
    nms_ids = {candidate.detection_index for candidate in result.nms_candidates}
    for candidate in result.proposals:
        if candidate.detection_index not in nms_ids:
            color = (120, 120, 120)
            label = f"suppressed {candidate.confidence:.3f}"
        elif candidate.confidence >= config.anchor_confidence:
            color = (40, 220, 40)
            label = f"anchor {candidate.confidence:.3f}"
        else:
            color = (0, 170, 255)
            label = f"weak {candidate.confidence:.3f}"
        x1, y1, x2, y2 = (int(round(value)) for value in candidate.box)
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 1)
        _draw_label(overlay, label, x1, max(14, y1 - 3), color)
    return overlay


def download_reference_portrait(
    student_id: str,
    url: str,
    cache_dir: Path,
) -> Path:
    import cv2
    import httpx
    import numpy as np

    output_path = cache_dir / f"{student_id}.webp"
    if output_path.is_file():
        return output_path
    response = httpx.get(
        url,
        timeout=60.0,
        follow_redirects=True,
        headers={"User-Agent": "kronos-thumbnail-roster-debug/1.0"},
    )
    response.raise_for_status()
    image = cv2.imdecode(
        np.frombuffer(response.content, dtype=np.uint8),
        cv2.IMREAD_UNCHANGED,
    )
    if image is None:
        raise ValueError(f"Reference response is not a decodable image: {url}")
    cache_dir.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(response.content)
    return output_path


def write_comparison(
    crop: Any,
    reference_path: Path,
    output_path: Path,
    *,
    left_label: str,
    right_label: str,
) -> None:
    import cv2

    reference = cv2.imread(str(reference_path), cv2.IMREAD_UNCHANGED)
    if reference is None:
        raise ValueError(f"Unable to decode reference portrait: {reference_path}")
    reference = _composite_alpha(reference)
    panel_size = 280
    label_height = 46
    left = _fit_panel(crop, panel_size, panel_size)
    right = _fit_panel(reference, panel_size, panel_size)
    canvas = cv2.hconcat([left, right])
    canvas = cv2.copyMakeBorder(
        canvas,
        label_height,
        0,
        0,
        0,
        cv2.BORDER_CONSTANT,
        value=(30, 30, 30),
    )
    _draw_label(canvas, left_label, 8, 24, (240, 240, 240), scale=0.42)
    _draw_label(
        canvas,
        right_label,
        panel_size + 8,
        24,
        (240, 240, 240),
        scale=0.42,
    )
    if not cv2.imwrite(str(output_path), canvas):
        raise RuntimeError(f"Unable to write comparison image: {output_path}")


def _fit_panel(image: Any, width: int, height: int) -> Any:
    import cv2
    import numpy as np

    canvas = np.full((height, width, 3), 42, dtype=np.uint8)
    scale = min(width / image.shape[1], height / image.shape[0])
    resized_width = max(1, int(round(image.shape[1] * scale)))
    resized_height = max(1, int(round(image.shape[0] * scale)))
    interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_NEAREST
    resized = cv2.resize(
        image,
        (resized_width, resized_height),
        interpolation=interpolation,
    )
    x = (width - resized_width) // 2
    y = (height - resized_height) // 2
    canvas[y : y + resized_height, x : x + resized_width] = resized
    return canvas


def _composite_alpha(image: Any) -> Any:
    import cv2
    import numpy as np

    if image.ndim != 3 or image.shape[2] != 4:
        return image
    color = image[:, :, :3].astype(np.float32)
    alpha = image[:, :, 3:4].astype(np.float32) / 255.0
    background = np.full_like(color, 42.0)
    return np.clip(color * alpha + background * (1.0 - alpha), 0, 255).astype(
        np.uint8
    )


def _draw_label(
    image: Any,
    text: str,
    x: int,
    y: int,
    color: tuple[int, int, int],
    *,
    scale: float = 0.34,
) -> None:
    import cv2

    cv2.putText(
        image,
        text,
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        (0, 0, 0),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        image,
        text,
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        1,
        cv2.LINE_AA,
    )


def _resolution_payload(resolution: Any) -> dict[str, object]:
    return {
        "requested_dev_name": resolution.requested_dev_name,
        "resolved": (
            asdict(resolution.resolved)
            if resolution.resolved is not None
            else None
        ),
        "method": resolution.method,
        "alias_target": resolution.alias_target,
        "candidates": [asdict(candidate) for candidate in resolution.candidates],
    }


def _safe_name(value: str) -> str:
    return _SAFE_NAME.sub("_", value).strip("._") or "unknown"


if __name__ == "__main__":
    raise SystemExit(main())
