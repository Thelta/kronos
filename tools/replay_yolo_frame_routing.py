"""Show which native-resolution crops each reader receives from a frame."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from math import ceil, floor
from pathlib import Path

from kronos_analyzer.inference_layers import Detection, YOLOModelConfig, YOLOModelLayer
from kronos_analyzer.ort_runtime import OrtRuntimeConfig
from kronos_analyzer.ui_frame_routing import RoutingPolicy, route_ui_frame


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--portrait-model", type=Path, help="optional Character ArcFace ONNX model")
    parser.add_argument("--portrait-cache", type=Path, help="matching canonical embedding cache")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--annotations", type=Path, help="JSON mapping image names to normalized xyxy rows")
    source.add_argument("--model", type=Path, help="Kronos-exported YOLO ONNX model")
    args = parser.parse_args()
    if (args.portrait_model is None) != (args.portrait_cache is None):
        parser.error("--portrait-model and --portrait-cache must be used together")

    import cv2

    policy = RoutingPolicy.load(args.policy)
    portrait_recognizer = None
    if args.portrait_model is not None:
        from kronos_analyzer.character_recognition import CharacterRecognizer
        from kronos_analyzer.inference_layers import ArcFaceModelConfig, CharacterArcFaceLayer

        layer = CharacterArcFaceLayer(ArcFaceModelConfig(
            args.portrait_model, runtime=OrtRuntimeConfig(preferred_provider="cpu"),
        ))
        portrait_recognizer = CharacterRecognizer.from_cache(layer, args.portrait_cache)
    if args.annotations is not None:
        annotations = json.loads(args.annotations.read_text(encoding="utf-8"))
        class_ids = {name: index for index, name in enumerate(sorted({
            name for rows in annotations.values() for name, *_ in rows
        }))}
        images = [args.images / name for name in annotations]
    else:
        model = YOLOModelLayer(YOLOModelConfig(args.model, runtime=OrtRuntimeConfig(preferred_provider="cpu")))
        images = sorted(path for path in args.images.iterdir() if path.suffix.lower() in {".jpg", ".jpeg", ".png"})

    if not images:
        parser.error("no frames to replay")
    args.output.mkdir(parents=True, exist_ok=False)
    results = {}
    for path in images:
        frame = cv2.imread(str(path))
        if frame is None:
            raise ValueError(f"Could not read {path}")
        height, width = frame.shape[:2]
        if args.annotations is not None:
            detections = []
            for name, left, top, right, bottom in annotations[path.name]:
                if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
                    raise ValueError(f"Invalid normalized box for {name} in {path.name}")
                detections.append(Detection(
                    left * width, top * height, right * width, bottom * height, 1.0, class_ids[name], name,
                ))
        else:
            detections = model.predict(frame)
        result = route_ui_frame(detections, policy)
        record = asdict(result)
        record["detections"] = [asdict(detection) for detection in detections]
        results[path.name] = record
        groups = [("base", result.scene_inputs)]
        groups.extend((f"panel{index}", panel.inputs) for index, panel in enumerate(result.panels))
        portrait_jobs = []
        for owner, inputs in groups:
            for index, job in enumerate(inputs):
                left, top, right, bottom = job.detection.box
                crop = frame[max(0, floor(top)):min(height, ceil(bottom)),
                             max(0, floor(left)):min(width, ceil(right))]
                if not crop.size:
                    raise ValueError(f"Empty crop for {job.reader} in {path.name}")
                output = args.output / f"{path.stem}_{owner}_{index}_{job.reader}.png"
                if not cv2.imwrite(str(output), crop):
                    raise OSError(f"Could not write {output}")
                if job.detection.class_name == "raid_student_portrait":
                    portrait_jobs.append((owner, job, output.name, crop))
        if portrait_recognizer is not None and portrait_jobs:
            predictions = portrait_recognizer.recognize_batch([crop for _, _, _, crop in portrait_jobs])
            record["portrait_predictions"] = [
                {
                    "owner": owner, "reader": job.reader, "crop": image_name,
                    "character_id": prediction.character_id,
                    "similarity": prediction.similarity, "margin": prediction.similarity_margin,
                }
                for (owner, job, image_name, _), prediction in zip(portrait_jobs, predictions, strict=True)
            ]
    (args.output / "routing.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Routed {len(results)} frames. See {args.output / 'routing.json'}.")


if __name__ == "__main__":
    main()
