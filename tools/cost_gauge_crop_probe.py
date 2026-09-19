"""Inspect the normal prefab gauge mapping without modifying analyzer output.

Pass --auto-artwork or --auto-ocr as source-pixel LEFT TOP RIGHT BOTTOM.
With neither, find AUTO through OCREngine. --calibrate-artwork measures the
OCR mapping independently of the gauge, writes it to the report, and applies
it to this run. It never overwrites the supplied layout file.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kronos_analyzer.cost_gauge_localization import CostGaugeLayout, calibrate_auto_ocr, resolve_cost_gauge


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--layout", type=Path, default=Path(__file__).resolve().parents[1] / "config/cost_gauge.normal.experimental.json")
    parser.add_argument("--output", type=Path, required=True, help="output directory for report, crop and full-frame overlay")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--auto-artwork", type=float, nargs=4)
    group.add_argument("--auto-ocr", type=float, nargs=4)
    parser.add_argument("--calibrate-artwork", type=float, nargs=4)
    args = parser.parse_args(argv)
    if args.auto_artwork and args.calibrate_artwork:
        parser.error("--calibrate-artwork requires an OCR anchor")
    import cv2
    from kronos_analyzer.cost_bar_recognition import detect_cost_bar

    frame = cv2.imread(str(args.image))
    if frame is None:
        parser.error(f"Unable to read {args.image}")
    layout = CostGaugeLayout.load(args.layout)
    kind = "artwork" if args.auto_artwork else "ocr"
    box = args.auto_artwork or args.auto_ocr
    payload = {"image": str(args.image), "localization": kind, "template_matching_enabled": False}
    if box is None:
        from kronos_analyzer.ocr_engine import OCRBackendConfig, RapidOCREngine
        from kronos_analyzer.raid import find_auto_line, bounds_from_box
        engine = RapidOCREngine(OCRBackendConfig(use_gpu=False, use_tensorrt=False,
                                                rec_preprocess="opencv", log_level="error"))
        try:
            dump = engine.run(frame, args.image.name).dump
        finally:
            engine.close()
        payload["ocr"] = asdict(dump)
        line = find_auto_line(dump.lines)
        if line is not None:
            box = bounds_from_box(line.box)
    if box is not None and args.calibrate_artwork:
        measured = calibrate_auto_ocr(tuple(box), tuple(args.calibrate_artwork), layout)
        payload["measured_ocr_calibration"] = measured
        payload["artwork_reference"] = resolve_cost_gauge(tuple(args.calibrate_artwork),
            (frame.shape[1], frame.shape[0]), layout, anchor_kind="artwork")
        layout = replace(layout, **measured)
    payload["layout"] = asdict(layout)
    proposal = ({"accepted": False, "issue": "auto_missing"} if box is None else
                resolve_cost_gauge(tuple(box), (frame.shape[1], frame.shape[0]), layout, anchor_kind=kind))
    payload["proposal"] = proposal
    args.output.mkdir(parents=True, exist_ok=True)
    overlay = frame.copy()
    def rectangle(bounds, color):
        if bounds is not None:
            l, t, r, b = map(round, bounds)
            cv2.rectangle(overlay, (l, t), (r, b), color, 2)
    rectangle(box, (255, 255, 0))
    rectangle(args.calibrate_artwork, (255, 0, 255))
    rectangle(proposal.get("gauge_xyxy"), (0, 255, 255))
    rectangle(proposal.get("crop_xyxy"), (0, 180, 255))
    if proposal["accepted"]:
        l, t, r, b = proposal["crop_xyxy"]
        crop = frame[t:b, l:r]
        if not cv2.imwrite(str(args.output / "crop.png"), crop):
            raise OSError("Unable to write crop")
        result = detect_cost_bar(crop)
        payload["reader"] = result.diagnostics()
        if result.bar_quad_xy:
            import numpy as np
            points = np.rint([(x+l, y+t) for x, y in result.bar_quad_xy]).astype(np.int32)
            cv2.polylines(overlay, [points], True, (0, 255, 0), 2)
    payload["overlay_legend"] = {"cyan": "AUTO input", "magenta": "annotated artwork",
                                  "yellow": "prefab widget", "orange": "padded crop", "green": "reader fit"}
    if not cv2.imwrite(str(args.output / "overlay.jpg"), overlay):
        raise OSError("Unable to write overlay")
    (args.output / "report.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(args.output), "proposal": proposal,
                      "reader": payload.get("reader")}, indent=2))
    return 0 if proposal["accepted"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
