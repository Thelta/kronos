"""Export a bounded review sample from a season's prior scene observations."""

from __future__ import annotations

import argparse
import json
import random
import subprocess
from collections import Counter, defaultdict
from pathlib import Path


# OCR observations are search hints. Keep a single representative of the longest
# run per category and video, so one long recording cannot fill a review bucket.
CANDIDATE_QUERY = """
WITH observations AS (
    SELECT frame_index, video_time_ms, coalesce(
        json_extract_string(scene_detection_json, '$.overlay'),
        scene,
        json_extract_string(scene_detection_json, '$.failure_reason'),
        'unknown'
    ) AS hint
    FROM frame_events
), boundaries AS (
    SELECT *, CASE WHEN hint = lag(hint) OVER frames
                    AND video_time_ms - lag(video_time_ms) OVER frames <= 1500
                   THEN 0 ELSE 1 END AS starts_run
    FROM observations
    WINDOW frames AS (ORDER BY video_time_ms, frame_index)
), runs AS (
    SELECT *, sum(starts_run) OVER (ORDER BY video_time_ms, frame_index) AS run_id
    FROM boundaries
), centers AS (
    SELECT *, count(*) OVER (PARTITION BY run_id) AS samples,
           row_number() OVER (PARTITION BY run_id ORDER BY video_time_ms, frame_index) AS offset_in_run
    FROM runs
)
SELECT hint, video_time_ms, frame_index, samples
FROM centers
WHERE offset_in_run = (samples + 1) // 2
QUALIFY row_number() OVER (PARTITION BY hint ORDER BY samples DESC, video_time_ms, frame_index) = 1
ORDER BY hint
"""


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--season", type=Path, required=True, help="directory with analysis/ and videos/")
    parser.add_argument("--output", type=Path, required=True, help="new directory for frames and manifest")
    parser.add_argument("--per-hint", type=positive_int, default=3)
    parser.add_argument("--hint", action="append", help="limit to this prior hint; repeat for more")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    import duckdb

    season = args.season.resolve()
    videos = {path.stem: path for path in (season / "videos").glob("*.mp4")}
    analyses = sorted((season / "analysis").glob("*.analysis.duckdb"))
    random.Random(args.seed).shuffle(analyses)
    available = Counter()
    candidates = defaultdict(list)
    matched = 0
    for analysis in analyses:
        video = videos.get(analysis.name.removesuffix(".analysis.duckdb"))
        if video is None:
            continue
        matched += 1
        with duckdb.connect(str(analysis), read_only=True) as connection:
            rows = connection.execute(CANDIDATE_QUERY).fetchall()
        for hint, time_ms, frame_index, run_samples in rows:
            if args.hint and hint not in args.hint:
                continue
            available[hint] += 1
            if len(candidates[hint]) < args.per_hint:
                candidates[hint].append((video, time_ms, frame_index, run_samples))

    if not candidates:
        parser.error(f"No matching review candidates in {season}")
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "candidates.jsonl").open("w", encoding="utf-8") as manifest:
        for hint, rows in sorted(candidates.items()):
            for video, time_ms, frame_index, run_samples in rows:
                image = f"{video.stem}_{frame_index}.png"
                subprocess.run([
                    "ffmpeg", "-nostdin", "-loglevel", "error", "-ss", f"{time_ms / 1000:.3f}",
                    "-i", str(video), "-frames:v", "1", str(args.output / image),
                ], check=True)
                if not (args.output / image).is_file():
                    raise RuntimeError(f"No frame decoded at {time_ms} ms in {video}")
                manifest.write(json.dumps({
                    "image": image,
                    "video_id": video.stem,
                    "video": str(video),
                    "time_ms": time_ms,
                    "frame_index": frame_index,
                    "prior_hint": hint,
                    "run_samples": run_samples,
                }) + "\n")

    print(f"Matched {matched} of {len(analyses)} analyses to local videos.")
    for hint, rows in sorted(candidates.items()):
        print(f"{hint}: exported {len(rows)}, available in {available[hint]} videos")


if __name__ == "__main__":
    main()
