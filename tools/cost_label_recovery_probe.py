"""Replay cost extraction against saved OCR without rerunning full-frame OCR.

Produces an audit JSON only. The analysis and review databases remain read-only.
Requires ffmpeg and the repository runtime models.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("analysis", type=Path)
    parser.add_argument("video", type=Path)
    parser.add_argument("--model", type=Path, default=Path("outputs/cost2.onnx"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    import duckdb
    import numpy as np
    from kronos_analyzer.analysis_diagnostics import build_raid_diagnostics
    from kronos_analyzer.battle_cost_recognition import BattleCostModelConfig, BattleCostModelLayer
    from kronos_analyzer.ocr_engine import OCRBackendConfig, RapidOCREngine
    from kronos_analyzer.ort_runtime import OrtRuntimeConfig
    from kronos_analyzer.raid_tracker import RaidTracker
    from kronos_analyzer.schemas import OCRDump, OCRLine

    with duckdb.connect(str(args.analysis), read_only=True) as db:
        first, last = db.execute(
            "select started_frame_index, ended_frame_index from raid_team_segments "
            "order by attempt_index, team_index limit 1").fetchone()
        fps = db.execute("select analysis_fps from analysis_run").fetchone()[0]
        rows = db.execute(
            "select frame_index, video_time_ms, scene, image_name, ocr_lines_json, "
            "scene_payload_json from frame_events where frame_index <= ? order by frame_index",
            [last]).fetchall()
    events = {r[0]: r for r in rows}
    metadata = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=width,height,r_frame_rate", "-of", "json", str(args.video),
    ]))["streams"][0]
    w, h = metadata["width"], metadata["height"]
    numerator, denominator = map(int, metadata["r_frame_rate"].split("/"))
    source_fps = numerator / denominator
    interval = round(source_fps / fps)
    if abs(interval - source_fps / fps) > 1e-6 or any(f % interval for f in events):
        raise ValueError("Probe requires uniform integer frame sampling")
    engine = RapidOCREngine(OCRBackendConfig(
        use_gpu=not args.cpu, use_tensorrt=False, log_level="error"))
    classifier = BattleCostModelLayer(BattleCostModelConfig(
        args.model, runtime=OrtRuntimeConfig(preferred_provider="cpu" if args.cpu else "cuda")))
    timings = {"recognition": [], "detection": []}

    class MeasuredEngine:
        def recognize_crops(self, *a, **kw):
            start = time.perf_counter()
            result = engine.recognize_crops(*a, **kw)
            timings["recognition"].append(time.perf_counter() - start)
            return result

        def detect_text(self, *a, **kw):
            start = time.perf_counter()
            result = engine.detect_text(*a, **kw)
            timings["detection"].append(time.perf_counter() - start)
            return result

    tracker = RaidTracker(cost_classifier=classifier)
    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-threads", "4", "-i", str(args.video),
        "-t", str((last + interval) / source_fps), "-an", "-vf",
        f"select=not(mod(n\\,{interval}))", "-fps_mode", "vfr", "-pix_fmt", "bgr24",
        "-f", "rawvideo", "pipe:1",
    ]
    counts, results = Counter(), []
    start = time.perf_counter()
    extraction_seconds = 0.0
    with subprocess.Popen(command, stdout=subprocess.PIPE) as decoder:
        assert decoder.stdout is not None
        for f in range(0, last + 1, interval):
            raw = decoder.stdout.read(w * h * 3)
            if len(raw) != w * h * 3:
                raise RuntimeError(f"Short video frame at {f}")
            event = events.get(f)
            if event is None or event[2] != "raid" or f < first:
                continue
            _, ms, scene, name, raw_lines, raw_payload = event
            lines = [OCRLine(**line) for line in json.loads(raw_lines)]
            dump = OCRDump(name, len(lines), "\n".join(line.text for line in lines), lines)
            image = np.frombuffer(raw, dtype=np.uint8).reshape(h, w, 3)
            before = time.perf_counter()
            result = tracker.extract(dump, image, MeasuredEngine(), frame_index=f, video_time_ms=ms)
            extraction_seconds += time.perf_counter() - before
            old = json.loads(raw_payload).get("cost")
            evidence = build_raid_diagnostics(dump, result, field_evidence=tracker.last_field_diagnostics)
            cost_evidence = next(field for field in evidence["fields"] if field["name"] == "cost")
            counts["frames"] += 1
            counts["old_present"] += old is not None
            counts["new_present"] += result.cost is not None
            counts["recovered"] += old is None and result.cost is not None
            counts["lost"] += old is not None and result.cost is None
            counts["changed"] += old is not None and result.cost is not None and old != result.cost
            results.append({"frame_index":f,"video_time_ms":ms,"old_cost":old,
                            "new_cost":result.cost,"evidence":cost_evidence})
            if counts["frames"] % 100 == 0:
                print(json.dumps(dict(counts)), flush=True)
        # Drain the possible final sample so ffmpeg can close its output cleanly.
        decoder.stdout.read()
        if decoder.wait() != 0:
            raise RuntimeError("ffmpeg decoding failed")
    summary = {
        **dict(counts), "wall_seconds":time.perf_counter()-start,
        "extraction_seconds":extraction_seconds,
        "auxiliary_ocr": {key:{"calls":len(values),"seconds":sum(values)} for key,values in timings.items()},
        "policy":asdict(tracker.cost_label_recoverer.config),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"summary":summary,"frames":results},indent=2), encoding="utf-8")
    print(json.dumps(summary,indent=2),flush=True)
    classifier.close()
    engine.close()


if __name__ == "__main__":
    main()
