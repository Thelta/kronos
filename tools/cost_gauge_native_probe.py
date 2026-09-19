"""Validate gauge mapping using AUTO OCR by default.

Native texture matching is retained behind --localization template. Its template
comes from the game's bundle, not a gauge screenshot. Registration
uses only the interior of AUTO; no gauge pixels participate in the fit. This is
an offline calibration probe, not an analyzer integration or presence detector.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kronos_analyzer.cost_gauge_localization import CostGaugeLayout, calibrate_auto_ocr, resolve_cost_gauge


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--localization", choices=("ocr", "template"), default="ocr",
                        help="AUTO anchor source; template matching is disabled by default")
    parser.add_argument("--texture", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--layout", type=Path, default=Path("config/cost_gauge.normal.experimental.json"))
    parser.add_argument("--search", type=int, nargs=4, metavar=("L", "T", "R", "B"))
    parser.add_argument("--scale-range", type=float, nargs=2)
    parser.add_argument("--auto-ocr", type=float, nargs=4)
    parser.add_argument("--min-match-score", type=float, default=0.85)
    parser.add_argument("--template-interior", type=int, nargs=4, default=(45, 34, 215, 94),
                        help="Interior AUTO text patch in the native 256x128 texture")
    args = parser.parse_args(argv)
    if args.localization == "ocr":
        from tools.cost_gauge_crop_probe import main as ocr_main

        forwarded = ["--image", str(args.image), "--output", str(args.output),
                     "--layout", str(args.layout)]
        if args.auto_ocr is not None:
            forwarded.extend(["--auto-ocr", *map(str, args.auto_ocr)])
        return ocr_main(forwarded)
    if args.texture is None or args.search is None or args.scale_range is None:
        parser.error("Template mode requires --texture, --search and --scale-range")
    import cv2
    import numpy as np
    from kronos_analyzer.cost_bar_recognition import detect_cost_bar

    frame = cv2.imread(str(args.image))
    native = cv2.imread(str(args.texture), cv2.IMREAD_UNCHANGED)
    if frame is None or native is None:
        parser.error("Cannot read image or native texture")
    layout = CostGaugeLayout.load(args.layout)
    H, W = frame.shape[:2]
    l, t, r, b = args.search
    if not (0 <= l < r <= W and 0 <= t < b <= H):
        parser.error("Search rectangle must lie in the frame")
    lo, hi = args.scale_range
    if not (0 < lo < hi):
        parser.error("Scale range must be positive and increasing")
    search = cv2.cvtColor(frame[t:b, l:r], cv2.COLOR_BGR2GRAY)
    best = None
    seen = set()
    for s in np.linspace(lo, hi, max(2, int((hi-lo)/0.0005)+1)):
        w = round(layout.auto_artwork_width * layout.auto_artwork_scale * s)
        h = round(layout.auto_artwork_height * layout.auto_artwork_scale * s)
        if (w, h) in seen or min(w, h) < 4:
            continue
        seen.add((w, h))
        tex = cv2.resize(native[:, :, :3], (w, h))
        a, c, e, f = args.template_interior
        x0, x1 = round(a/native.shape[1]*w), round(e/native.shape[1]*w)
        y0, y1 = round(c/native.shape[0]*h), round(f/native.shape[0]*h)
        inner = cv2.cvtColor(tex[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
        if min(inner.shape) < 2 or inner.shape[0] > search.shape[0] or inner.shape[1] > search.shape[1]:
            continue
        scores = cv2.matchTemplate(search, inner, cv2.TM_CCOEFF_NORMED)
        _, score, _, loc = cv2.minMaxLoc(scores)
        if best is None or score > best[0]:
            best = (score, l+loc[0]-x0, t+loc[1]-y0, w, h, x0, y0, x1, y1)
    if best is None:
        parser.error("No template fits the search")
    score, x, y, w, h, x0, y0, x1, y1 = best
    widget = (float(x), float(y), float(x+w), float(y+h))
    # Use the observed interior as the anchor: the full transparent widget may
    # extend outside the recording. No clipping of the synthesized widget occurs.
    anchor = tuple(args.auto_ocr) if args.auto_ocr else (x+x0, y+y0, x+x1, y+y1)
    calibration = calibrate_auto_ocr(anchor, widget, layout)
    proposal = resolve_cost_gauge(anchor, (W, H), replace(layout, **calibration))
    if score < args.min_match_score:
        proposal.update(accepted=False, issue="weak_auto_template_match")
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    overlay = frame.copy()
    cv2.rectangle(overlay, (x, y), (x+w, y+h), (255, 0, 255), 1)
    report = {"image": str(args.image), "localization": "template", "template_matching_enabled": True,
              "texture": str(args.texture), "match_score": score,
              "search": args.search, "auto_widget_xyxy": widget, "layout": asdict(layout),
              "calibration": calibration, "calibration_anchor_kind": "ocr" if args.auto_ocr else "native_interior",
              "proposal": proposal}
    if proposal["accepted"]:
        gl, gt, gr, gb = map(round, proposal["gauge_xyxy"])
        cl, ct, cr, cb = proposal["crop_xyxy"]
        cv2.rectangle(overlay, (gl, gt), (gr, gb), (0, 255, 255), 1)
        crop = frame[ct:cb, cl:cr]
        cv2.imwrite(str(out / "crop.png"), crop)
        report["reader"] = detect_cost_bar(crop).diagnostics()
        detail = overlay[max(0, gt-180):min(H, cb+20), max(0, cl-80):min(W, x+w+20)]
        cv2.imwrite(str(out / "detail.png"), detail)
    cv2.imwrite(str(out / "overlay.jpg"), overlay)
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if proposal["accepted"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
