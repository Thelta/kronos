# Thumbnail roster debugging

The thumbnail roster path deliberately separates **proposal confidence** from
final acceptance. A low YOLO proposal is not a roster member until it survives
NMS, aligns with one of six row slots, and has usable ArcFace evidence.

## Run the debugger

The recommended portrait pair is now
`outputs/kronos_arcface_star_v5_count_s7.onnx` with
`outputs/portrait_embeddings.star_v5_count_s7.duckdb` (see the README section
"Attach thumbnail evidence for a whole season"). Pass them with the debugger's model
and cache options; the example below shows the older July pair.

```powershell
uv run python tools/thumbnail_roster_debug.py `
  --input samples/thumbnails/S87 `
  --cache D:\kronos-training\portrait-canonical\portrait_embeddings.duckdb `
  --students-json D:\projects\shittim\tmp\students.min.json `
  --yolo-canvas-fallback `
  --yolo-fallback-canvas-size 2560x1440
```

An input can be an image, a directory, or a glob, and `--input` can be repeated.
For a directory, all `*.jpg` files are processed by default; use
`--glob "*.png"` to select another extension.

The default output is `tmp/thumbnail-roster-debug`. Each image receives:

- `candidates.jpg`: every YOLO proposal, distinguishing anchors, weak boxes,
  and boxes suppressed by NMS;
- `overlay.jpg`: reconstructed team/slot assignments and YOLO, similarity, and
  margin scores;
- `crops/`: exact ArcFace inputs;
- `comparisons/`: crop beside
  `https://d10ckrrtuobdz8.cloudfront.net/portraits/{student_id}.webp`;
- `result.json`: boxes, slot decisions, top matches, DevName resolution method,
  numeric student ID, ArcFace star-state probabilities, and artifact paths.

The output root also receives:

- `index.html`: a searchable local viewer for the complete run, including
  original/candidate/final views and every team slot;
- `run-summary.json`: the machine-readable payload used to build the report.

Open `index.html` directly in a browser; it does not need a web server or
external JavaScript. Use `--no-html` to skip it and `--no-references` for a
faster detector/recognizer-only run.

### Temporary failed-layout YOLO fallback

`--yolo-canvas-fallback` is opt-in and does not alter a normal pass that
reconstructs at least one team. When the normal pass cannot reconstruct a team:

1. the source image is centered on a black canvas configured with
   `--yolo-fallback-canvas-size` (default `1920x1080`);
2. images larger than the canvas are fitted down without changing aspect ratio;
3. the canvas goes through the same YOLO preprocessing and configured
   `--input-size`;
4. fallback boxes are mapped and clipped back to source-image coordinates
   before roster reconstruction.

The JSON and HTML report expose whether the fallback was attempted. The retry
is intentionally isolated behind the flag so it can be removed with the model
fix. `--yolo-empty-1080p-fallback` remains as a compatibility alias.

The star field comes from the ArcFace model's auxiliary head. It reports
`yellow_1` through `yellow_5` or `blue_1` through `blue_5`, plus the winning
probability, top-two margin, and all ten class probabilities. It is independent
of SchaleDB's fixed base rarity.

The script resolves model labels by case-insensitive SchaleDB `DevName`, then
legacy `PathName`, then the explicit aliases in
`src/kronos_analyzer/data/student_devname_aliases.json`. It reports unresolved
or ambiguous identities instead of guessing.

## Diagnose a low YOLO score

1. Open `candidates.jpg`. Confirm the weak box actually covers the complete
   card and is not a duplicate suppressed by NMS.
2. Inspect the crop dimensions and framing in `crops/`. A box clipped through
   the border, level text, or portrait usually indicates detector localization
   error rather than identity error.
3. Compare the same image at multiple detector sizes:

   ```powershell
   uv run --project packages/kronos-train python tools/yolo_imgsz_sweep.py `
     --image path\to\thumbnail.jpg `
     --pt training_runs/yolo/portrait_merged_yolo26n/weights/best.pt `
     --conf 0.01 `
     --sizes 640 960 1280 1920
   ```

4. Compare the PyTorch checkpoint and ONNX path on the same pixels:

   ```powershell
   uv run --project packages/kronos-train python tools/yolo_onnx_vs_pt.py `
     --image path\to\thumbnail.jpg `
     --pt training_runs/yolo/portrait_merged_yolo26n/weights/best.pt `
     --onnx outputs/yolo.onnx `
     --conf 0.01 `
     --imgsz 1280
   ```

   If PyTorch and ONNX differ, investigate export or preprocessing. If both are
   low, the issue is model calibration or training coverage.

5. Look at ArcFace similarity **and margin** in `overlay.jpg`. Low YOLO with a
   strong identity margin can still be a useful slot proposal. High similarity
   with a weak margin means the nearest identities are ambiguous.
6. Check whether the candidate fills a geometrically missing position in an
   otherwise coherent six-slot row. Low-confidence boxes outside a predicted
   slot are rejected.
7. Add confirmed failures to a held-out thumbnail baseline. Tune thresholds on
   precision/recall from that baseline; do not tune from isolated screenshots.

For current S87 probes, some valid 1280 detections score around `0.16-0.24`.
That is why `0.05` is used only to preserve proposals. The default anchor
threshold remains `0.25`.
