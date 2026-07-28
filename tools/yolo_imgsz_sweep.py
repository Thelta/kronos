"""Diagnose why the YOLO model 'can't find' the skill cards: sweep inference
imgsz and a low conf on the .pt model, report detection counts + box sizes, and
save annotated images. If higher imgsz suddenly finds the wide cards, the bug is
a scale/resolution mismatch (cards too small at the default 640).

    uv run --project packages/kronos-train python tools/yolo_imgsz_sweep.py \\
        --image D:\\path\\frame.png \\
        --pt D:\\projects\\kronos\\training_runs\\yolo\\portrait_merged_yolo26n\\weights\\best.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> int:
    import cv2
    from ultralytics import YOLO

    parser = argparse.ArgumentParser(prog="yolo-imgsz-sweep")
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--pt", required=True, type=Path)
    parser.add_argument("--conf", type=float, default=0.05)
    parser.add_argument("--sizes", type=int, nargs="+", default=[640, 960, 1280, 1920])
    parser.add_argument("--output", type=Path, default=Path("tmp/yolo_sweep"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    img = cv2.imread(str(args.image))
    if img is None:
        raise FileNotFoundError(args.image)
    print(f"image: {args.image.name}  size={img.shape[1]}x{img.shape[0]} (WxH)\n")

    model = YOLO(str(args.pt))
    for size in args.sizes:
        result = model.predict(source=str(args.image), imgsz=size, conf=args.conf, verbose=False)[0]
        boxes = getattr(result, "boxes", None)
        n = 0 if boxes is None else len(boxes)
        print(f"imgsz={size:<5} conf>={args.conf}  ->  {n} detections")
        if boxes is not None:
            for b in boxes:
                x1, y1, x2, y2 = b.xyxy[0].tolist()
                print(f"    [{x1:7.1f} {y1:7.1f} {x2:7.1f} {y2:7.1f}]  "
                      f"w={x2 - x1:6.1f} h={y2 - y1:6.1f} aspect={(x2 - x1) / max(1e-6, y2 - y1):4.2f}  "
                      f"conf={float(b.conf.item()):.3f}")
        out = args.output / f"{args.image.stem}.imgsz{size}.png"
        cv2.imwrite(str(out), result.plot())
    print(f"\nannotated images saved to {args.output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
