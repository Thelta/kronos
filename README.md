## Kronos Analyzer

Simple RapidOCR pipeline for dumping OCR text and saving visualizations.

### Install

```powershell
uv sync --package kronos-analyzer
```

### Run on a folder

```powershell
uv run --package kronos-analyzer kronos-analyzer dump-ocr --input samples/frames --output outputs/ocr
```

### Run on one image

```powershell
uv run --package kronos-analyzer kronos-analyzer dump-ocr --input samples/frames/raid_01.png --output outputs/ocr
```

### ONNX Runtime and TensorRT cache

Runtime ONNX models use the shared `kronos_analyzer.ort_runtime` binding with this
default provider order:

1. `TensorrtExecutionProvider`
2. `CUDAExecutionProvider`
3. `CPUExecutionProvider`

ORT engine and timing caches are enabled by default under `.cache/kronos/ort-tensorrt/`.
Engine caches are namespaced by ONNX content hash, runtime versions, device, precision,
and dynamic-shape profile. Compatible models share a timing cache. The first inference
for a new namespace compiles TensorRT engines and can take several minutes; later
processes deserialize the cached engines. Do not copy engine files between different
GPU architectures.

`analyze-video` prepares any missing mobile and server OCR engines before it creates
the persistent raid-model sessions. Each missing OCR component is built and warmed in
its own short-lived process so TensorRT receives the available build memory, then the
normal RapidOCR sessions deserialize the completed caches. A failed isolated build
stops analysis with the affected preset, component, model, and cache path.

Use `create_ort_session` for new ONNX models and `bind_ort_session` for an existing ORT
session. `TensorRTShapeProfile` supplies explicit min/optimal/max shapes for dynamic
YOLO or ArcFace exports.

OCR defaults to CUDA through ONNX Runtime. `OCRBackendConfig(use_tensorrt=True)` keeps
RapidOCR on ONNX Runtime and binds each component to `TensorrtExecutionProvider` with
one broad profile: detection spans `32x32` through `2048x2048`, classification spans
batches 1-64 at `48x192`, and recognition spans batches 1-16 and widths 32-2048.
Classification optimizes for batch 6. Recognition processes at most 16 crops per
batch and optimizes for batch 8 at width 320, keeping long-text support while its
server-model engine builds within a 6 GB GPU.
Recognition inputs wider than 2048 are resized to the profile maximum before the
existing TensorRT session runs.
The existing ORT engine cache is reused after its initial build.

### Analyze one video

```powershell
uv run --package kronos-analyzer kronos-analyzer analyze-video `
  --input samples/videos/raid_01.mp4 `
  --output outputs/video `
  --raid-boss Binah `
  --raid-skill-yolo-model outputs/portrait_yolo.onnx `
  --raid-skill-model outputs/skill.onnx `
  --raid-skill-cache D:\kronos-training\skill_canonical\skill_embeddings.duckdb `
  --battle-cost-model outputs/battle_cost.onnx
```

### Scene mode

Use `--identify-scene` to choose how much scene-specific processing runs:

```powershell
uv run --package kronos-analyzer kronos-analyzer dump-ocr --input samples/frames --output outputs/ocr --identify-scene ocr
uv run --package kronos-analyzer kronos-analyzer dump-ocr --input samples/frames --output outputs/ocr --identify-scene auto
uv run --package kronos-analyzer kronos-analyzer dump-ocr --input samples/frames --output outputs/ocr --identify-scene character_select
```

Modes:

- `ocr`: OCR only
- `auto`: detect the scene from OCR text and run the matching scene pipeline
- `character_select`, `raid`, `result`: force a scene pipeline

### Output

For each image, the pipeline writes:

- `<name>.json`: boxes, texts, scores, and combined text
- `<name>.txt`: one OCR line per detection
- `<name>.vis.png`: RapidOCR visualization; for `character_select`, this is the original vis plus star search regions and resolved results
- `<name>.scene.json`: scene request, resolved scene, and scene-specific outputs when `--identify-scene` is not `ocr`

For `character_select`, star values are handled inside the main OCR flow:

- first try the normal full-frame OCR result above each `Lv.*`
- if no digit is found there, crop above `Lv.*`
- run the specialized digit-only fallback on that crop

Character-select crop geometry is configured in [src/kronos_analyzer/config.py](/D:/projects/kronos/src/kronos_analyzer/config.py:1), not through CLI flags.

Scene outputs:

- `character_select`: `students` with `name`, `star_level`, and `level`
- `raid`: `boss_remaining_hp`, `boss_total_hp`, `timer`, `cost`, and selected skill cards
- `raid_pause`: OCR-only pause marker; raid extraction and skill inference are skipped
- `result`: `outcome` (`victory`, `defeat`, or `unknown`), nullable `ranking_point`,
  and nullable `battle_time_ms`

For video analysis, the pipeline writes:

- `<name>.analysis.duckdb`: the canonical per-video analysis artifact. Schema v9
  stores one `frame_events` row for every frame sampled at 5 FPS, including
  unresolved scenes, plus OCR evidence, scene payloads, raid brightness state,
  and every skill detection and normalized embedding in `skill_detections`.
  It retains ordered OCR lines with boxes/confidences and explicit primary/fallback
  field evidence. `raid_timer_resolutions` stores raw OCR text and confidence,
  validation status, deterministic repairs/holds, and neighbor anchors;
  `raid_team_segments` owns authoritative attempt and team boundaries. The boss
  selected by `--raid-boss` supplies the timer maximum.

Session/team aggregation and website-specific tables are intentionally downstream
of video analysis and will be produced by a separate plana-stats database builder.
The skill viewer accepts both unified analysis databases and legacy
`skill-embeddings.duckdb` files.

Upgrade a schema-v8 artifact without modifying the source:

```powershell
uv run kronos-analyzer normalize-analysis `
  --input outputs/video/raid_02.analysis.duckdb `
  --output outputs/video/raid_02.normalized.analysis.duckdb `
  --raid-boss Binah
```

Build the compact Plana-stats schema-v2 projection from normalized analysis:

```powershell
uv run kronos-analyzer build-season-db `
  --season S87 `
  --youtube-analysis VIDEO_ID outputs/video/raid_02.normalized.analysis.duckdb
```

The season database contains resolved site-facing timers and authoritative team
assignments, but not the raw OCR/repair audit trail; that evidence remains in the
analysis artifact.

### Visual analysis debugger

Browse every sampled frame, including unresolved, character-select, pause, and
result frames:

```powershell
uv run kronos-analyzer view-analysis `
  --db outputs/video/raid_01.analysis.duckdb
```

The source video defaults to the path recorded in the artifact; pass `--video`
if it has moved. New schema-v7 artifacts show clickable OCR boxes, confidence
scores, field regions, parser evidence, and the existing skill-card canonical
comparisons. `view-skills` remains as a compatibility alias and still accepts
legacy skill-only databases.

### Discover Total Assault videos

Run a single discovery pass for the active Japanese Total Assault. It records
YouTube metadata in one persistent SQLite history; it does not download or
analyze any videos.

```powershell
uv run --package kronos-analyzer kronos-analyzer discover-videos `
  --raid-season S87 `
  --youtube-api-key $env:YOUTUBE_API_KEY
```

Omit `--raid-season` to use the current JP raid. The default history path is
`outputs/video-discovery/discovery.sqlite3`; use `--db-path` to share a catalog
elsewhere. Query results must have an eight-digit score in the title, and live
or archive results are excluded. Repeated active-season runs reuse a per-query
cursor with a 30-minute overlap. Explicit historical seasons always search the
whole collection window. Discovery accepts up to 200 matching videos per JP/EN
query by default; pass `--max-results-per-query 0` to exhaust all available
pages. Broad historical ranges are split into 168-hour windows by default and
merged by YouTube video ID; use `--query-slice-hours 0` to disable slicing.
Every selected result is then hydrated through YouTube's `videos.list` API before
it is stored, so the catalog keeps the full multiline description rather than
the truncated search snippet.

The YouTube key may instead come from `YOUTUBE_API_KEY`. The season/plana-stats
DuckDB builder is deliberately separate.

### Hydrate existing YouTube descriptions

Catalogs created before full-description hydration can be repaired in place.
This only refreshes videos linked to the requested normalized season; missing,
private, or deleted videos are counted and left unchanged.

```powershell
uv run --package kronos-analyzer kronos-analyzer hydrate-youtube-descriptions `
  --raid-season S87 `
  --youtube-api-key $env:YOUTUBE_API_KEY
```

The command prints JSON with `selected`, `updated`, and `missing` counts. It
uses batches of at most 50 video IDs and commits each successful batch
atomically. Afterwards, rerun `parse-youtube-descriptions --raid-season S87`:
the updated description hashes cause affected videos to reparse automatically.

### Parse YouTube description teams

`parse-youtube-descriptions` consumes the discovery catalog in read-only mode and writes separate description evidence; it never changes discovery data or OCR-derived team members. Download the bilingual SchaleDB catalogs explicitly on first use:

```powershell
kronos-analyzer parse-youtube-descriptions --raid-season S87 --refresh-students
```

The default output is `outputs/youtube-descriptions/S87.sqlite3`. It snapshots descriptions and traces, stores normalized teams/members, and resumes exact terminal parses. Use repeatable `--video-id`, `--limit`, or `--force` as needed. Model reasoning and prompt output are opt-in (`--include-thoughts`, `--prompt-output-dir`); credentials come from `DEEPSEEK_API_KEY` or `OPENAI_API_KEY`.

Generate the ported season summary and diagnostic trace views directly from that
SQLite file:

```powershell
uv run --package kronos-analyzer kronos-analyzer visualize-youtube-descriptions `
  --raid-season S87

uv run --package kronos-analyzer kronos-analyzer visualize-youtube-description-traces `
  --raid-season S87
```

The default outputs are `S87.teams.html` and `S87.trace.html` beside the database.
Both commands render the latest parser run in its original item order. Pass
`--run-id`, `--output`, `--db-path`, or `--exclude-not-present` to select another
run or customize the page.

### Download and analyze YouTube batches

Run one temporary filesystem-backed batch. Candidates are taken from the selected
season, ordered by the eight-digit score in the title from highest to lowest, and
processed 20 at a time. The whole batch downloads before analysis starts.

```powershell
uv run kronos-analyzer youtube-batch `
  --raid-season S87 `
  --raid-skill-yolo-model outputs/yolo.onnx `
  --raid-skill-model outputs/skill.onnx `
  --raid-skill-cache D:\path\to\skill_embeddings.duckdb `
  --battle-cost-model outputs/cost.onnx `
  --max-results-per-query 0 `
  --loop
```

Omit `--loop` to process only one batch. Use `--idle-seconds` to control the
empty-queue polling delay. `yt-dlp`, FFmpeg, and either `--youtube-api-key` or
`YOUTUBE_API_KEY` must be available.

No processing queue or additional database is created. Existing files provide
resume state:

```text
outputs/youtube/S87/videos/VIDEO_ID.mp4
outputs/youtube/S87/analysis/VIDEO_ID.analysis.duckdb
```

An existing analysis artifact skips that video. An existing source video is
analyzed without downloading it again. Source videos are retained permanently
and are placed at their final paths before analysis, so `view-analysis` can use
the recorded `source_video_path` without an explicit `--video` argument.

Season imports accept canonical full-download analysis artifacts only: artifact
`video_time_ms` is persisted directly, where video time zero is YouTube time
zero.

### Workspace

The repo is now a `uv` workspace:

- root package: `kronos-analyzer`
- shared package: `kronos-shared`
- training package: `kronos-train`

Use `uv sync --package kronos-train` to install the heavy ML environment only when needed. Synthetic card training is documented in [docs/synthetic_arcface_training.md](/D:/projects/kronos/docs/synthetic_arcface_training.md).

YOLO26 merged-detector training is documented in [docs/yolo26_training.md](/D:/projects/kronos/docs/yolo26_training.md).

Character, skill, and YOLO checkpoints can be exported with `kronos-train export-onnx`; examples are in [packages/kronos-train/README.md](/D:/projects/kronos/packages/kronos-train/README.md).

### Canonical embedding caches

Build portrait or skill caches directly from canonical WebDataset shards. The command
infers the cache kind from the ONNX `model_kind` metadata:

```powershell
uv run kronos-analyzer build-canonical-cache `
  --model outputs/kronos_skill_arcface.onnx `
  --shards "D:\kronos-training\skill-canonical\skill-canonical-*.tar"
```

The default output is `skill_embeddings.duckdb` or `portrait_embeddings.duckdb`
beside the first resolved shard. Repeat `--shards` for additional patterns. TensorRT is
preferred and retains the normal CUDA/CPU fallback. The builder derives its batch
size from the ONNX input. Dynamic TensorRT cache builds use 512 directly for the
TensorRT profile and inference batches; dynamic CUDA/CPU builds use the exported
`data.inference_batch_size` metadata. There is no runtime batch-size option. Canonical images are
decoded with an automatic bounded thread pool, and the next image batch is prefetched
while the current batch runs through the model. DuckDB writes are deferred until all
inference is complete, then use 4,096-row Arrow bulk inserts. INFO logs report
`files_read`, `inference_done`, `db_write_started`, and `db_written` progress.
Existing output is preserved unless `--rebuild` is passed.

Inference opens the completed DuckDB file read-only, validates it against the ONNX
SHA-256, loads the typed embedding matrix into memory, and closes the database. The
shards are not needed for recognition after the cache is built, but the skill viewer
uses their recorded tar members for canonical comparison thumbnails.

### Character-card prediction

Export the character checkpoint and build a matching portrait cache before running
a single-card diagnostic. The ONNX model and cache must be generated together:

```powershell
uv run --package kronos-train kronos-train export-onnx `
  --kind character `
  --checkpoint training_runs/kronos_arcface/best.pt `
  --output outputs/kronos_arcface.onnx

uv run kronos-analyzer build-canonical-cache `
  --model outputs/kronos_arcface.onnx `
  --shards "D:\kronos-training\portrait-canonical\portrait-canonical-*.tar"

uv run kronos-analyzer predict-character-image `
  --model outputs/kronos_arcface.onnx `
  --cache D:\kronos-training\portrait-canonical\portrait_embeddings.duckdb `
  --image path\to\crop.png `
  --dump-dir tmp\portrait-test
```

### Thumbnail roster debugging

Run the 1280 thumbnail pipeline with permissive YOLO proposal collection,
six-slot geometry recovery, ArcFace retrieval, and SchaleDB portrait
comparisons:

```powershell
uv run python tools/thumbnail_roster_debug.py `
  --input samples/thumbnails/S87/A8hImTJcmY4.jpg `
  --cache D:\kronos-training\portrait-canonical\portrait_embeddings.duckdb `
  --students-json D:\projects\shittim\tmp\students.min.json `
  --students-en-json D:\projects\shittim\tmp\students.en.min.json
```

The output includes all detector candidates, the reconstructed roster overlay,
ArcFace crops, numeric student IDs, and crop/CDN-reference comparison sheets.
Open `tmp/thumbnail-roster-debug/index.html` to browse the original thumbnails,
candidate overlays, final teams, crops, references, scores, and top matches.

Pass a directory once to process every matching image (the default glob is
`*.jpg`):

```powershell
uv run python tools/thumbnail_roster_debug.py `
  --input samples/thumbnails/S87 `
  --cache D:\kronos-training\portrait-canonical\portrait_embeddings.duckdb `
  --students-json D:\projects\shittim\tmp\students.min.json `
  --students-en-json D:\projects\shittim\tmp\students.en.min.json `
  --yolo-canvas-fallback `
  --yolo-fallback-canvas-size 2560x1440
```

The fallback flag is a temporary detector workaround. The analyzer always runs
YOLO normally first. Only when that pass cannot reconstruct a team does it
center the thumbnail on the configured black canvas and retry through the same
YOLO input size. The old `--yolo-empty-1080p-fallback` spelling remains as a
compatibility alias for `--yolo-canvas-fallback`.

See [docs/thumbnail_roster_debugging.md](/D:/projects/kronos/docs/thumbnail_roster_debugging.md)
for score-diagnosis and PyTorch-versus-ONNX commands.
