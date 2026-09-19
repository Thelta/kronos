"""Benchmark OCR-guided AUTO registration; production/default paths are unchanged."""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kronos_analyzer.cost_gauge_localization import CostGaugeLayout, calibrate_auto_ocr, resolve_cost_gauge


from kronos_analyzer.auto_gauge_matching import match_auto_local as match_local


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, nargs="+", required=True)
    parser.add_argument("--texture", type=Path, default=Path("outputs/cost_gauge_native_probe/auto_native.png"))
    parser.add_argument("--layout", type=Path, default=Path("config/cost_gauge.normal.experimental.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--runs", type=int, default=5)
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    import cv2
    from kronos_analyzer.ocr_engine import OCRBackendConfig, RapidOCREngine
    from kronos_analyzer.raid import find_auto_line, bounds_from_box
    from kronos_analyzer.cost_bar_recognition import detect_cost_bar

    native = cv2.imread(str(args.texture), cv2.IMREAD_UNCHANGED)
    if native is None or native.shape[:2] != (128,256):
        parser.error("Expected the 256x128 native AUTO texture")
    layout = CostGaugeLayout.load(args.layout)
    start = perf_counter()
    engine = RapidOCREngine(OCRBackendConfig(use_gpu=False, use_tensorrt=False,
                                            rec_preprocess="opencv", log_level="error"))
    startup_ms = (perf_counter()-start)*1000
    reports = []
    try:
        for path in args.images:
            frame = cv2.imread(str(path))
            if frame is None:
                raise ValueError(f"Cannot read {path}")
            start = perf_counter()
            dump = engine.run(frame, path.name).dump
            ocr_ms = (perf_counter()-start)*1000
            line = find_auto_line(dump.lines)
            report = {"image": str(path), "ocr_ms": ocr_ms, "ocr": asdict(dump)}
            out = args.output/path.stem
            out.mkdir(parents=True, exist_ok=True)
            if line is None:
                report.update(accepted=False, issue="auto_missing")
            else:
                box = bounds_from_box(line.box)
                report["auto_ocr"] = asdict(line)
                overlay = frame.copy()
                for dense in (False, True):
                    match_local(frame, native, box, layout, dense=dense)  # warmup
                    times = []
                    for _ in range(args.runs):
                        start = perf_counter()
                        fit = match_local(frame, native, box, layout, dense=dense)
                        times.append((perf_counter()-start)*1000)
                    name = "dense_local" if dense else "hybrid"
                    fit["median_ms"] = median(times)
                    report[name] = fit
                fit = report["hybrid"]
                if fit["accepted"]:
                    l,t,r,b = fit["proposal"]["crop_xyxy"]
                    crop = frame[t:b,l:r]
                    detect_cost_bar(crop)  # warmup
                    times = []
                    for _ in range(args.runs):
                        start = perf_counter()
                        result = detect_cost_bar(crop)
                        times.append((perf_counter()-start)*1000)
                    report["reader"] = result.diagnostics()
                    report["reader_median_ms"] = median(times)
                    cv2.imwrite(str(out/"crop.png"), crop)
                    for rect, color in ((box,(255,255,0)),(fit["search"],(255,0,0)),
                                        (fit["auto_widget_xyxy"],(255,0,255)),
                                        (fit["proposal"]["crop_xyxy"],(0,255,255))):
                        a,c,e,f = map(round,rect)
                        cv2.rectangle(overlay,(a,c),(e,f),color,1)
                    cv2.imwrite(str(out/"detail.png"), overlay[max(0,t-180):min(frame.shape[0],b+20),max(0,l-80):])
                cv2.imwrite(str(out/"overlay.jpg"), overlay)
            (out/"report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
            reports.append(report)
            print(json.dumps({k:v for k,v in report.items() if k != "ocr"}),flush=True)
    finally:
        engine.close()
    summary = {"ocr_engine_startup_ms": startup_ms, "runs": args.runs,
               "opencv_threads": cv2.getNumThreads(), "frames": reports}
    (args.output/"benchmark.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")


if __name__ == "__main__":
    main()
