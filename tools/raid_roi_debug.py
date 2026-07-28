"""Recompute the raid-skill ROI for a single frame exactly the way the analyzer
does (resolve_raid_skill_roi over OCR-tracked cost/auto/timer boxes) and save it
for eyeballing.

Outputs into --output:
    <stem>.roi.png          the cropped ROI that YOLO would run on
    <stem>.roi.overlay.png  full frame with ROI (green) + anchors + YOLO boxes
    <stem>.roi.json         resolved coords, anchors found, YOLO detections

Pass --onnx to also run the ONNX YOLO detector on the ROI (same as the analyzer)
and draw its detections (magenta) mapped back to full-frame coordinates:

    uv run python tools/raid_roi_debug.py --image D:\\path\\frame.png \\
        --onnx D:\\projects\\kronos\\outputs\\yolo.onnx
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


def _ensure_workspace_paths() -> None:
    root = Path(__file__).resolve().parents[1]
    src = str(root / "src")
    if src not in sys.path:
        sys.path.insert(0, src)


_ensure_workspace_paths()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="raid-roi-debug")
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path("tmp/roi_debug"))
    parser.add_argument("--onnx", type=Path, default=None, help="Optional YOLO .onnx to run on the ROI.")
    parser.add_argument(
        "--aspect-16-9",
        action="store_true",
        help="Trim the ROI height (from the top) so width:height is 16:9.",
    )
    return parser


PAD_SWEEP_SCALES = (1.1, 1.25, 1.5, 2.0, 2.5, 3.0)


def _clamp_roi_to_16_9(roi: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    """Reduce ROI height (cutting from the top) so width:height == 16:9.

    Only shrinks: if the ROI is already wider than 16:9 it is left unchanged,
    since 16:9 cannot be reached by cutting height alone.
    """
    left, top, right, bottom = roi
    width = right - left
    target_height = round(width * 9 / 16)
    if 0 < target_height < (bottom - top):
        top = bottom - target_height
    return left, top, right, bottom


def _box(line: Any) -> Any:
    """OCRLine -> AxisAlignedBox, or None when the line/box is missing."""
    from kronos_analyzer.raid import bounds_from_box
    from kronos_analyzer.raid_tracker import AxisAlignedBox

    if line is None or not line.box:
        return None
    left, top, right, bottom = bounds_from_box(line.box)
    return AxisAlignedBox(left=left, top=top, right=right, bottom=bottom)


def _load_yolo_layer(onnx_path: Path) -> Any:
    from kronos_analyzer.config import RAID_SKILL_CONFIG
    from kronos_analyzer.inference_layers import YOLOModelConfig, YOLOModelLayer

    layer = YOLOModelLayer(
        YOLOModelConfig(
            model_path=onnx_path,
            confidence_threshold=RAID_SKILL_CONFIG.yolo_confidence_threshold,
        )
    )
    print(f"[yolo] input_size={layer.input_size} classes={layer.class_names} "
          f"providers={layer.active_providers}")
    return layer


def _pad_into_canvas(crop: Any, scale: float) -> tuple[Any, int, int]:
    """Paste the crop (at its real pixel size) centered into an empty black
    canvas `scale` times larger. Returns the canvas and the paste offset."""
    import numpy as np

    h, w = crop.shape[:2]
    canvas_w, canvas_h = int(round(w * scale)), int(round(h * scale))
    canvas = np.zeros((canvas_h, canvas_w, crop.shape[2]), dtype=crop.dtype)
    off_x = (canvas_w - w) // 2
    off_y = (canvas_h - h) // 2
    canvas[off_y:off_y + h, off_x:off_x + w] = crop
    return canvas, off_x, off_y


def run_yolo_pad_sweep(
    layer: Any,
    roi_crop: Any,
    scales: tuple[float, ...],
    output_dir: Path,
    stem: str,
) -> dict[str, list[dict[str, Any]]]:
    """Run YOLO on the crop padded into bigger empty canvases at each scale.

    Boxes are returned in ROI-crop coordinates (paste offset removed). An
    annotated canvas is saved per scale so you can see what the model detects.
    """
    import cv2
    import numpy as np

    from kronos_analyzer.config import RAID_SKILL_CONFIG

    results: dict[str, list[dict[str, Any]]] = {}
    for scale in scales:
        canvas, off_x, off_y = _pad_into_canvas(np.ascontiguousarray(roi_crop), scale)
        detections = sorted(
            (
                det for det in layer.predict(canvas)
                if det.class_name == RAID_SKILL_CONFIG.detector_class_name
            ),
            key=lambda d: ((d.x1 + d.x2) / 2.0, (d.y1 + d.y2) / 2.0),
        )
        annotated = canvas.copy()
        rows: list[dict[str, Any]] = []
        for index, det in enumerate(detections):
            cx1, cy1 = int(round(det.x1)), int(round(det.y1))
            cx2, cy2 = int(round(det.x2)), int(round(det.y2))
            cv2.rectangle(annotated, (cx1, cy1), (cx2, cy2), (255, 0, 255), 2)
            cv2.putText(annotated, f"{det.confidence:.2f}", (cx1, max(0, cy1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 1, cv2.LINE_AA)
            rows.append({
                "index": index,
                "box_xyxy_in_crop": [cx1 - off_x, cy1 - off_y, cx2 - off_x, cy2 - off_y],
                "confidence": det.confidence,
                "class_name": det.class_name,
            })
        cv2.imwrite(str(output_dir / f"{stem}.pad{scale:g}x.png"), annotated)
        print(f"  pad {scale:g}x  canvas={canvas.shape[1]}x{canvas.shape[0]}  ->  {len(rows)} detections")
        results[f"{scale:g}x"] = rows
    return results


def _draw_box(image: Any, box: Any, color: tuple[int, int, int], label: str) -> None:
    import cv2

    if box is None:
        return
    p1 = (int(round(box.left)), int(round(box.top)))
    p2 = (int(round(box.right)), int(round(box.bottom)))
    cv2.rectangle(image, p1, p2, color, 2)
    cv2.putText(
        image, label, (p1[0], max(0, p1[1] - 6)),
        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA,
    )


def main(argv: list[str] | None = None) -> int:
    import cv2

    from kronos_analyzer.config import RAID_SKILL_CONFIG
    from kronos_analyzer.ocr_engine import create_ocr_engine
    from kronos_analyzer.raid import find_auto_line, find_cost_label_line, find_timer_line
    from kronos_analyzer.raid_tracker import resolve_raid_skill_roi

    args = build_parser().parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)

    image = cv2.imread(str(args.image), cv2.IMREAD_COLOR)  # BGR, matches analyzer
    if image is None:
        raise FileNotFoundError(f"Unable to read image: {args.image}")

    dump = create_ocr_engine().run(image, args.image.name).dump

    cost_label_line = find_cost_label_line(dump.lines)
    auto_line = find_auto_line(dump.lines, cost_label_line)
    timer_line = find_timer_line(dump.lines)
    cost_box, auto_box, timer_box = _box(cost_label_line), _box(auto_line), _box(timer_line)

    roi = resolve_raid_skill_roi(
        image,
        cost_box=cost_box,
        auto_box=auto_box,
        timer_box=timer_box,
        midpoint_ratio=RAID_SKILL_CONFIG.roi_vertical_midpoint_ratio,
    )

    roi_raw = roi
    if roi is not None and args.aspect_16_9:
        roi = _clamp_roi_to_16_9(roi)

    stem = args.image.stem
    found = {"cost_label": cost_box is not None, "auto": auto_box is not None, "timer": timer_box is not None}
    payload: dict[str, Any] = {
        "image": str(args.image.resolve()),
        "image_size": {"width": image.shape[1], "height": image.shape[0]},
        "anchors_found": found,
        "roi_xyxy": list(roi) if roi is not None else None,
        "roi_xyxy_raw": list(roi_raw) if roi_raw is not None else None,
        "aspect_16_9": args.aspect_16_9,
    }

    overlay = image.copy()
    _draw_box(overlay, cost_box, (255, 128, 0), "cost")    # blue-ish
    _draw_box(overlay, auto_box, (0, 0, 255), "auto")      # red
    _draw_box(overlay, timer_box, (0, 255, 255), "timer")  # yellow

    pad_sweep: dict[str, list[dict[str, Any]]] = {}
    if roi is not None:
        left, top, right, bottom = roi
        cv2.rectangle(overlay, (left, top), (right, bottom), (0, 255, 0), 3)  # green ROI
        roi_crop = image[top:bottom, left:right]
        cv2.imwrite(str(args.output / f"{stem}.roi.png"), roi_crop)

        if args.onnx is not None:
            print(f"\nYOLO pad sweep on {roi_crop.shape[1]}x{roi_crop.shape[0]} crop "
                  "(crop pasted, real size, into bigger empty canvas):")
            layer = _load_yolo_layer(args.onnx)
            pad_sweep = run_yolo_pad_sweep(layer, roi_crop, PAD_SWEEP_SCALES, args.output, stem)
    payload["yolo_pad_sweep"] = pad_sweep

    overlay_path = args.output / f"{stem}.roi.overlay.png"
    cv2.imwrite(str(overlay_path), overlay)
    (args.output / f"{stem}.roi.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(json.dumps(payload, indent=2, ensure_ascii=False))
    if roi is None:
        missing = [name for name, ok in found.items() if not ok]
        print(f"\nROI is None -- missing anchors: {missing or 'none (degenerate box)'}")
    else:
        if args.onnx is not None:
            counts = ", ".join(f"{k}:{len(v)}" for k, v in pad_sweep.items())
            print(f"\nsaved ROI crop + overlay + pad sweep to {args.output.resolve()}  [{counts}]")
        else:
            print(f"\nsaved ROI crop + overlay to {args.output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
