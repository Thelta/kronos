"""Replay opt-in flash experiment against stored geometry without DB writes."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def main() -> None:
    import cv2
    import duckdb
    import numpy as np
    from kronos_analyzer.cost_bar_recognition import _GeometryFit
    from kronos_analyzer.cost_gauge_flash_experiment import read_cost_bar_flash_experiment

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--negative-controls", type=int, default=24)
    parser.add_argument("--frames", nargs="+", type=int,
                        default=[28020, 28032, 28044, 28056, 28068, 28080, 28092,
                                 62772, 62784, 62796, 62808, 62820, 62832, 62844])
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(str(args.db), read_only=True) as conn:
        rows = conn.execute("""select frame_index, video_time_ms, cost_gauge_raw,
            scene_diagnostics_json from frame_events order by frame_index""").fetchall()
    # Stable consecutive negative readings provide controls, not ground truth.
    candidates = []
    for i in range(1, len(rows)-1):
        before, row, after = rows[i-1:i+2]
        if (all(r[2] is not None and r[2] < -0.5 for r in (before, row, after))
                and after[1]-before[1] == 400
                and max(before[2], row[2], after[2])-min(before[2], row[2], after[2]) < 0.5):
            candidates.append(row[0])
    selected = set(args.frames)
    if candidates and args.negative_controls > 0:
        selected.update(candidates[i] for i in np.linspace(
            0, len(candidates)-1, args.negative_controls, dtype=int))
    results, tiles = [], []
    for frame_index, timestamp, stored, encoded in rows:
        if frame_index not in selected:
            continue
        gauge = json.loads(encoded or "{}").get("cost_gauge", {})
        if not gauge.get("accepted") or not gauge.get("bar_quad_xy"):
            continue
        path = args.output / f"frame_{frame_index}.jpg"
        subprocess.run(["ffmpeg", "-v", "error", "-ss", str(timestamp/1000),
                        "-i", str(args.video), "-frames:v", "1", "-y", str(path)], check=True)
        frame = cv2.imread(str(path))
        x1, y1, x2, y2 = gauge["region_xyxy"]
        crop = frame[y1:y2, x1:x2]
        (left, top), _, (right, bottom), _ = gauge["bar_quad_xy"]
        geometry = _GeometryFit(gauge["capacity"], gauge["segment_pitch"], left,
                                int(top), right, int(bottom), gauge["geometry_score"],
                                gauge["capacity_margin"])
        started = time.perf_counter()
        result, diagnostics = read_cost_bar_flash_experiment(crop, geometry)
        elapsed = (time.perf_counter()-started)*1000
        results.append({"frame_index": frame_index, "video_time_ms": timestamp,
                        "role": "target_or_neighbor" if frame_index in args.frames else "stable_negative_candidate",
                        "stored_raw": stored, "experimental_raw": result.raw_value,
                        "elapsed_ms": elapsed, "evidence": diagnostics})
        tile = cv2.resize(crop, (986, 93))
        scale = 986/crop.shape[1]
        baseline_front = (geometry.left + abs(diagnostics["baseline_raw_value"])*geometry.pitch
                          if diagnostics["baseline_raw_value"] is not None else None)
        if baseline_front is not None:
            cv2.line(tile, (round(baseline_front*scale), 0),
                     (round(baseline_front*scale), 92), (0, 0, 255), 2)
        if diagnostics["selected"] != "baseline":
            for i, strip in enumerate(diagnostics["strips"]):
                x = round(strip["front_x"]*scale)
                cv2.line(tile, (x, 8+i*26), (x, 30+i*26), (0, 255, 0), 2)
        label = np.zeros((27, 986, 3), np.uint8)
        cv2.putText(label, f"{frame_index} ({timestamp/1000:.1f}s) replay {diagnostics['baseline_raw_value']:.3f} -> {result.raw_value:.3f} {diagnostics['selected']}",
                    (5, 19), cv2.FONT_HERSHEY_SIMPLEX, .48, (255, 255, 255), 1)
        tiles.append(np.vstack((label, tile)))
    (args.output / "comparison.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    for start in range(0, len(tiles), 12):
        cv2.imwrite(str(args.output / f"comparison_{start//12+1}.jpg"), np.vstack(tiles[start:start+12]))
    print(json.dumps({"samples": len(results), "changed": [r["frame_index"] for r in results
                       if r["evidence"]["selected"] != "baseline"],
                      "comparison": str(args.output / "comparison.json")}, indent=2))


if __name__ == "__main__":
    main()
