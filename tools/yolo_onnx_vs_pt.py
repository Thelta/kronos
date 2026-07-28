"""Localize the raid-skill YOLO discrepancy between the ultralytics .pt path
(used by tools/raid_skill_test.py) and the ONNX YOLOModelLayer path (used by the
analyzer).

It runs both detectors on the SAME full image so the only variables are runtime
(.pt vs ONNX) and pre/post-processing -- the ROI crop is deliberately excluded.

    match  -> analyzer bug is the ROI (resolve_raid_skill_roi / tracker drift)
    differ -> analyzer bug is the ONNX export or the manual letterbox/decode

Run on a frame where the analyzer misbehaves, e.g.:

    python tools/yolo_onnx_vs_pt.py \
        --image path/to/frame.png \
        --pt training_runs/yolo/portrait_merged_yolo26n/weights/best.pt \
        --onnx path/to/yolo.onnx \
        --conf 0.25 \
        --imgsz 1280
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any


def _ensure_workspace_paths() -> None:
    root = Path(__file__).resolve().parents[1]
    for path in (root / "src", root / "packages" / "kronos-shared" / "src"):
        path_str = str(path)
        if path_str not in sys.path:
            sys.path.insert(0, path_str)


_ensure_workspace_paths()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="yolo-onnx-vs-pt")
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--pt", required=True, type=Path, help="Ultralytics .pt weights.")
    parser.add_argument("--onnx", required=True, type=Path, help="Exported YOLO .onnx.")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Square inference size used by both PyTorch and ONNX.",
    )
    parser.add_argument("--class-name", default="portrait")
    return parser


def _fmt(box: tuple[float, float, float, float], conf: float, name: str) -> str:
    x1, y1, x2, y2 = box
    return f"  [{x1:7.1f} {y1:7.1f} {x2:7.1f} {y2:7.1f}]  conf={conf:.3f}  {name}"


def run_pt(
    weights: Path,
    image_path: Path,
    conf: float,
    class_name: str,
    imgsz: int = 640,
) -> list[tuple]:
    from ultralytics import YOLO

    model = YOLO(str(weights))
    result = model.predict(
        source=str(image_path),
        conf=conf,
        imgsz=imgsz,
        verbose=False,
    )[0]
    names = getattr(result, "names", {}) or {}
    out = []
    for box in getattr(result, "boxes", []) or []:
        cls_id = int(box.cls.item())
        name = names.get(cls_id, str(cls_id))
        if class_name and name != class_name:
            continue
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        out.append(((x1, y1, x2, y2), float(box.conf.item()), name))
    return sorted(out, key=lambda d: ((d[0][0] + d[0][2]) / 2, (d[0][1] + d[0][3]) / 2))


def run_onnx(
    onnx_path: Path,
    image_path: Path,
    conf: float,
    class_name: str,
    imgsz: int = 640,
) -> list[tuple]:
    import cv2

    from kronos_analyzer.inference_layers import YOLOModelConfig, YOLOModelLayer

    layer = YOLOModelLayer(
        YOLOModelConfig(
            model_path=onnx_path,
            confidence_threshold=conf,
            input_size=(imgsz, imgsz),
        )
    )
    print(f"[onnx] input_size={layer.input_size} classes={layer.class_names} "
          f"providers={layer.active_providers}")
    image: Any = cv2.imread(str(image_path), cv2.IMREAD_COLOR)  # BGR, matches analyzer
    if image is None:
        raise FileNotFoundError(f"cv2 could not read image: {image_path}")
    out = []
    for det in layer.predict(image):
        if class_name and det.class_name != class_name:
            continue
        out.append(((det.x1, det.y1, det.x2, det.y2), det.confidence, det.class_name))
    return sorted(out, key=lambda d: ((d[0][0] + d[0][2]) / 2, (d[0][1] + d[0][3]) / 2))


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    pt = run_pt(args.pt, args.image, args.conf, args.class_name, args.imgsz)
    onnx = run_onnx(
        args.onnx,
        args.image,
        args.conf,
        args.class_name,
        args.imgsz,
    )

    print(f"\n.pt   ({len(pt)} detections):")
    for box, conf, name in pt:
        print(_fmt(box, conf, name))
    print(f"\nonnx  ({len(onnx)} detections):")
    for box, conf, name in onnx:
        print(_fmt(box, conf, name))

    if len(pt) != len(onnx):
        print(f"\n=> DIFFER: detection counts {len(pt)} (.pt) vs {len(onnx)} (onnx). "
              "Bug is in the ONNX export or manual pre/post (check imgsz).")
        return 1

    max_delta = 0.0
    for (b1, _, _), (b2, _, _) in zip(pt, onnx):
        max_delta = max(max_delta, *(abs(a - b) for a, b in zip(b1, b2)))
    print(f"\nmax per-coordinate delta: {max_delta:.2f} px")
    if max_delta <= 3.0:
        print("=> MATCH: ONNX path agrees with .pt on the full image. "
              "The analyzer bug is the ROI (resolve_raid_skill_roi / tracker drift).")
        return 0
    print("=> DIFFER: boxes are misplaced. Bug is the ONNX export or manual "
          "letterbox/decode (check imgsz and box coordinate space).")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
