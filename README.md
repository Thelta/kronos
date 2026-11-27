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

`analyze-video` prepares any missing mobile OCR engines before it creates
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
mobile-model engine runs within a 6 GB GPU.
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

Character-select crop geometry is configured in [src/kronos_analyzer/config.py](/F:/projects/kronos/src/kronos_analyzer/config.py:1), not through CLI flags.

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

### Reviewed season exports

The review index has a **Download reviewed export** action. It snapshots the
current review decisions and downloads a ZIP rooted at the season name. The
folder contains `season.duckdb` (the release tables), the skill-card uses as
one Parquet file per video in `skill_card_uses/<source>/` (query one with DuckDB, e.g.
`FROM 'skill_card_uses/youtube/<video_id>.parquet'`), per-video Parquet timelines
in `timelines/<source>/`, `validation.json`, `skill-inference/<source>/` evidence,
and a standalone `report.html`. `<source>` is the video's `videos.source`
(`youtube` for now); video ids are only unique within one source.
Source media is linked rather than included. Review graphs and reviewed exports
use the same HP/cost correction rules; no raw analysis evidence is overwritten.

The equivalent CLI builds a fresh schema-v6 release:

```powershell
uv run kronos-analyzer build-season-db `
  --season S87 `
  --youtube-analysis VIDEO_ID outputs/youtube/S87/analysis/VIDEO_ID.analysis.duckdb `
  --review-store outputs/roster-review/review.duckdb `
  --bundle outputs/plana-stats/S87-reviewed.zip
```

A reviewed season is identified by `<REGION>/<DATE>`, e.g. `JP/20250527`: the
region and `date` of its Total Assault entry in plana's raid calendar (the
live `/v2/manifest.json`, or `--calendar PATH`). `--season` takes the calendar
label (`S87`) or that key, and the analysis boss must be the calendar entry's
boss. The default output is `outputs/plana-stats/<REGION>/<DATE>/season.duckdb`.

Repeat `--youtube-analysis` for additional videos. CLI access requires the
review server to release its database lock; the download button works while
the server is running. `--students-json` optionally supplies a newer catalog's
`SquadType` metadata. Omitting `--review-store` retains the existing schema-v2,
incremental analysis-only builder.

Only current, settled `confirmed`/`corrected` teams on enabled videos are
published. Other decisions, retired segments, invalid role assignments, and
teams requiring re-review are listed in `validation.json`. The release database
contains only `seasons`, `videos`, `teams` and `team_members`, keyed and
typed like the plana raid databases. Skill-card uses are not a table: they are
one `skill_card_uses/<source>/<video_id>.parquet` file per published video beside
`season.duckdb` (empty when the video has no uses).

| Table | Columns |
|---|---|
| `seasons` | `season_id USMALLINT` (primary key), `season` (`<REGION>/<DATE>`, unique), `label` (calendar season, e.g. `S87`), `boss`, `schema_version`, `created_at`, `exported_at`, `battle_timer_max_ms`, `review_schema_version` |
| `videos` | `video_id`, `source video_source` (ENUM, `youtube` only for now), `season_id` (references `seasons.season_id`, so the season's strings are stored once), `channel_id`, `channel_name`, `description`, `score`, `title` |
| `teams` | `team_id UINTEGER` (1..N per release, numbered by video id then start frame), `video_id`, `start_frame`, `end_frame`, `start_video_time_ms`, `end_video_time_ms`, `sequence_id`, `sequence_order`, `attempt_type`, `outcome`, `battle_time_ms`, `entry_hp`, `exit_hp`, `total_hp`, `damage` |
| `team_members` | `team_id`, `slot UTINYINT`, `sid INTEGER`, `level UTINYINT`, `build student_build`, `assist BOOLEAN`, `mulligan UTINYINT` |
| `skill_card_uses/<source>/<video_id>.parquet` | `team_id`, `frame_index`, `video_time_ms`, `sid INTEGER`, `skill_card` (card id without the `Skill_Portrait_` prefix), `rio_copy`, `auto`, `dim_start_video_time_ms`, `dim_end_video_time_ms`, `cost_reduction` |

Slots are 0-based: strikers occupy slots 0–3 and specials 4–5, including teams
with empty slots. `build` is the `student_build` ENUM of the plana databases:
yellow stars 1–5 are `one`…`five`, blue stars 1–4 are `UE30`, `UE40`, `UE50`,
`UE60`, and NULL means the star is unknown. `assist` and `mulligan` mirror the
plana `students` columns (`mulligan`: 0 kept, n = n-th mulligan) but have no
source yet, so they are NULL (unknown), never false/0. `team_members` holds
exactly the plana `students` columns (our `team_id` in place of `runid`):
student names are looked up from `sid`, role is implied by the slot, and slot
provenance (`slot_source`: which signal or reviewer placed the student, `form`
when the slot is only entry order) stays in the review store's `truth_member`.
In `skill_card_uses`, `sid` is the
student the card belongs to (for a Rio copy, the copied ally; NULL with a
`skill_use_sid_unresolved` warning when the card is unknown). `rio_copy` and `auto`
say whether the play was a Rio copy or happened under AUTO, `dim_*` the
screen-dim span it ended (null when none matches) and `cost_reduction` the cost it
spent (null when unknown); see
[skill-use inference](docs/skill-use-inference.md#per-use-facts-in-the-release).

The bundle's `season.duckdb` is the release database as built, every column
included. Per-video timeline
Parquet, `skill_card_uses/<source>/*.parquet` and `skill-inference/<source>/*.json`
use the same integer `team_id`. `tools/replay_skill_inference.py` and
`tools/score_skill_uses.py` read uses from the `skill_card_uses/` folder beside
the database they are given (per-source folders, or the flat files of an earlier
v5 release), or from the `skill_card_uses` table of an older release.

Older releases (string team ids, `student_id`, star columns, prefixed
`skill_card_id`, names in `team_members`, an in-database `skill_card_uses`
table) are converted in place by
`kronos_analyzer.reviewed_export.migrate_release_to_v5(connection)`, which also
moves the uses table to one `skill_card_uses/<source>/<video_id>.parquet` per video beside the database; per-use
facts a v4 source never recorded become `rio_copy=false`, `auto=false` and null.
It returns the old-to-new team id mapping, which `migrate_release_sidecars(dir, mapping, sources)`
uses to rewrite `timelines/` and `skill-inference/`. With `sources` (video id to
`videos.source`), it also moves flat `<id>` files of an earlier release into their
`<source>/` folders. `tools/replay_skill_inference.py`
migrates its baseline copy automatically.

A v4 or v5 release (one `season_metadata` row, videos without a season) becomes
v6 in place with `migrate-release`, which looks its season up in plana's
calendar, turns `season_metadata` into `seasons` and gives every video that
season. It does not move the release directory.

```powershell
uv run kronos-analyzer migrate-release --database outputs/plana-stats/S91/season.duckdb
```

### Publishing a release to plana (Homework)

`--release ROOT` on `build-season-db` publishes the reviewed release it just
built into plana's Homework layout. It needs `--review-store`,
`--discovery-db` and `--raid-meta`. `publish-release` does the same for a
v6 build that already exists:

```powershell
uv run kronos-analyzer publish-release `
  --database outputs/plana-stats/JP/20260527/season.duckdb `
  --root G:/kronos-release `
  --raid-meta F:/projects/duckba-frontend/data/raid_meta.json
```

```
ROOT/<raid>/<armor>/<REGION>/<DATE>/  season.duckdb, season.duckdb.br (that season only),
                                      skill_card_uses/<source>/<id>.parquet, timelines/<source>/<id>.parquet
ROOT/<raid>/<armor>/all/              season.duckdb, season.duckdb.br (every season, merged)
```

Each `<REGION>/<DATE>/` folder is a complete season release, so a season page
downloads only its own season. `all/` is the union of every season folder's
database, rebuilt on each publish; it has no Parquet files of its own. A video's
`season_id` points at its `seasons` row, whose `season` (`<REGION>/<DATE>`) is
the folder: `<seasons.season>/timelines/<source>/<id>.parquet` below the raid
and armor. A later season of the same raid gets a folder of its own.

- **Team and season ids.** A season's teams and its `season_id` are numbered
  once, when it is published, after the highest ids of the other seasons (a
  republished season keeps its `season_id`). The `all/` union never renumbers,
  so each folder's Parquet files are valid for both its season database and
  `all/`. A build holds one season with `season_id` 1.
- **Republishing** a season replaces its folder; other season folders are not
  touched. A video already published in another season, or a different boss or
  timer, is an error.
- **Removing a season.** Delete its folder, then rebuild `all/` with
  `kronos_analyzer.season_release.rebuild_all_release(ROOT/<raid>/<armor>)`.
- **Raid and armor.** `<raid>` is the `internal` key of the season's JP Total
  Assault calendar entry. `<armor>` is `defense_type` in plana's `raid_meta.json`.
- **Brotli copy.** `season.duckdb.br` is a Brotli (quality 8) copy of
  `season.duckdb`, the same compression shittim uses.
- **Not published.** `validation.json`, `report.html` and `skill-inference/`
  stay out of the tree.

`--push` uploads the season folder (its Parquet files, then its database), then the `all/` database, to S3:

- Each `season.duckdb.br` goes to its folder's `season.duckdb` key with
  `Content-Encoding: br` and `Content-Type: application/octet-stream`.
- Parquet files go up as `application/x-parquet`.
- Keys are `<prefix>/<raid>/<armor>/…`. The prefix defaults to `v2/homework`,
  where plana's data lives (`/v2/homework`). Set it with `--s3-prefix`, or give
  `--s3-path s3://bucket/prefix`.
- The bucket comes from `--s3-bucket` or `S3_BUCKET`.
- `--s3-profile` and `--s3-region` choose the AWS credentials.
- `--cloudfront-distribution-id` invalidates the season folder and `all/`.
- `--dry-run` prints the plan without uploading.
- Remote files are never deleted. Keys under the season folder or `all/` that
  the release no longer has (a republished season's dropped videos) are listed
  as `stale_remote_keys`.

For edited footage, expand **Attempt sequence** on a team. Give a showcase its
own sequence name and choose **Showcase**; later main teams can retain or resume
the original sequence name. Sequence changes are append-only review decisions.
HP boundary mismatches produce warnings rather than automatic regrouping.

Each Parquet timeline contains the stable team ID, frame/video/timer positions,
normalized HP, resolved cost, HP evidence, and reserved nullable `groggy` and
`extras` fields. Raw readings and correction diagnostics remain in analysis and
validation outputs. JSON nests members under teams; CSV preserves release tables
and uses empty cells for null values. Re-export after changing a verdict;
reviewed snapshots replace atomically.

See [HP correction evidence](docs/hp_corrections.md) and
[cost correction policy](docs/cost_corrections.md) for the verified failures,
conservative repair limits, and remaining uncertainty. Yesod analysis is blocked
until its lantern cost mechanics are supported.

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
whole collection window: raid start through 14 days after raid start, capped at
the current time. This includes uploads after the raid ends. Discovery accepts
up to 200 matching videos per JP/EN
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

Batch analysis accepts the same OCR, decoder, and raid-skill batch settings as
`analyze-video`. Pass the same values to reuse the same inference shapes; for
example, `--mobile-ocr-batch-size 1 --ocr-rec-batch-size 32
--ocr-rec-preprocess torch_fused --video-decoder-device cuda
--raid-skill-yolo-batch-size 1 --raid-skill-arcface-batch-size 4`.
`--pipeline-profile` writes a gzip-compressed `VIDEO_ID.pipeline-trace.json.gz`
(open it directly in Perfetto) and a plain `VIDEO_ID.pipeline-summary.json`
beside each analysis artifact. Profiling is opt-in; leave it off for routine
batch runs. Download start/completion and prefetch
pause/resume messages are also printed to the console; a full two-video prefetch
queue deliberately pauses downloading until analysis frees a slot.

The baseline experimental cost gauge reader runs automatically. Add
`--cost-gauge-flash-experiment` to `youtube-batch` to enable its optional
single-frame flash correction for new analyses (default: off). Existing completed
or recovered analyses are reused; use a fresh output root for a clean comparison.

Run one filesystem-backed batch. Candidates are taken from the selected season,
ordered by the eight-digit score in the title from highest to lowest, and processed
20 at a time. One sequential downloader runs in the background: each completed
download begins analysis immediately while the next video downloads. Analysis still
runs one video at a time and retains its OCR engine. Auxiliary YOLO, ArcFace, and
cost sessions are reopened per video using the existing TensorRT cache settings,
because their inference workers release them when each video ends. At most two completed
videos wait in memory for analysis; the downloader waits before fetching more.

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
empty-queue polling delay. Downloads require `yt-dlp` and FFmpeg. Automatic
discovery requires either `--youtube-api-key` or `YOUTUBE_API_KEY`.
Pass `--no-discovery` to disable discovery entirely
without an API key, including when the queue is empty or `--loop` is enabled.

To restrict a season run to specific videos, add repeatable `--video-id`
options to the command above, for example `--video-id VIDEO_ID_1 --video-id VIDEO_ID_2`,
and omit `--loop` for a single batch. With `--no-discovery`, explicit IDs are downloaded
and analyzed directly even without discovery entries. Other videos remain queued. The batch-size limit and existing
completed/failed state still apply, so this does not force a reanalysis.
For example, add `--no-discovery --raid-season S89 --video-id VIDEO_ID_1 --video-id VIDEO_ID_2`
to your batch command with its usual model arguments. The boss is read from local
season metadata; if unavailable, pass `--raid-boss Gregorius` (or the appropriate boss).
No discovery catalog or YouTube API key is needed when the boss is supplied.

Three editable text files track processing state, with one YouTube video ID per
line: `not-analyzed.txt`, `analyzed.txt`, and `failure.txt`, under
`outputs/youtube/S87/`. Discovery adds IDs absent from all three files. Downloads
and analysis failures move to `failure.txt`; successful analysis moves to
`analyzed.txt`. To retry, remove an ID from its current file and put it in
`not-analyzed.txt`. Edit files between runs; run only one batch process per season.
Queue order does not override score ordering or downloaded-backlog priority.
`current-download.txt` and `current-analysis.txt` show the active ID, or are empty
when idle. They are informational: active IDs remain in `not-analyzed.txt` until
they finish. Both current files are reset when a batch starts and cleared when it
ends or is interrupted.

On the first run without queue files, existing canonical analysis artifacts are
imported into `analyzed.txt`. Thereafter the text files control processing state.
Metadata normally comes from the discovery catalog. Explicit IDs with
`--no-discovery` do not need catalog entries.

In loop mode, a historical season stops polling discovery after its 14-day
collection window has ended and a successful discovery pass has completed after
that window. Missing or unpopulated catalogs remain eligible for an initial
discovery, and failed or partial passes retry with bounded backoff. Queue edits
and ban changes are still picked up at each normal idle poll.

Source videos remain at `videos/VIDEO_ID.mp4`, and analysis artifacts remain at
`analysis/VIDEO_ID.analysis.duckdb`. Per-video logs at `logs/VIDEO_ID.log` append
timestamped download/analysis attempts, yt-dlp output, and error tracebacks.
The downloader selects the highest resolution up to 1080 pixels high, preferring
VP9, then H.264, then AV1 at the same resolution. Lower resolutions and ultrawide
videos are accepted. Video analysis fits frames into its 1920x1080 canvas with
centered padding instead of stretching them. If CUDA decoder initialization fails
(for example, unsupported AV1 hardware decoding), it falls back to CPU decoding.
Existing source files are reused; remove a cached low-resolution source file to
download a higher-quality version when retrying its pending video.

To exclude channels manually, create `outputs/youtube/banned-channels.txt` with one
YouTube channel ID per line. It is shared by every season, reread before downloads
and analysis, and leaves excluded videos pending in `not-analyzed.txt`. Removing an
ID makes those videos eligible on the next batch. Ctrl+C stops new scheduling, lets
the active download finish, and leaves interrupted analysis pending for retry.

Season imports accept canonical full-download analysis artifacts only: artifact
`video_time_ms` is persisted directly, where video time zero is YouTube time
zero.

### Workspace

The repo is now a `uv` workspace:

- root package: `kronos-analyzer`
- shared package: `kronos-shared`
- training package: `kronos-train`

Use `uv sync --package kronos-train` to install the heavy ML environment only when needed. Synthetic card training is documented in [docs/synthetic_arcface_training.md](/F:/projects/kronos/docs/synthetic_arcface_training.md).

YOLO26 merged-detector training is documented in [docs/yolo26_training.md](/F:/projects/kronos/docs/yolo26_training.md).

Character, skill, and YOLO checkpoints can be exported with `kronos-train export-onnx`; examples are in [packages/kronos-train/README.md](/F:/projects/kronos/packages/kronos-train/README.md).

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

### Attach thumbnail evidence for a whole season

The review page reads thumbnail evidence from each video's L1 analysis artifact.
`analyze-thumbnail` attaches it for one video; `analyze-thumbnails` does a whole
season, building the YOLO, ArcFace and recognizer models once and then calling the
same analysis and attach code per video. First download the thumbnails with
`tools/download_season_thumbnails.py`, then:

```powershell
uv run kronos-analyzer analyze-thumbnails `
  --thumbnails-dir G:\kronos-analysis\S91\thumbnails `
  --analysis-dir G:\kronos-analysis\S91\analysis `
  --yolo-model outputs/yolo.onnx `
  --character-model outputs/kronos_arcface_star_v5_count_s7.onnx `
  --cache outputs/portrait_embeddings.star_v5_count_s7.duckdb `
  --students-json .cache\schaledb\students.jp.min.json `
  --students-en-json .cache\schaledb\students.en.min.json
```

**Recommended portrait pair for thumbnails (2026-11-05):**
`outputs/kronos_arcface_star_v5_count_s7.onnx` with
`outputs/portrait_embeddings.star_v5_count_s7.duckdb`. The ONNX is the
`star_compress_v5_count_s7` checkpoint (v3 identity weights plus the star reader
retrained on `portrait_cls_v5_count`). The cache is built from it over
`portrait-canonical-v2` plus a small `portrait-canonical-v2-legacy6` shard holding the
six students (Ayane, Chinatsu, Hasumi, Suzumi, Wakamo, Yuuka) that the v2 canonical
set dropped, so it has 278 identities including the newest swimsuit students that
`kronos_arcface.onnx` with the July cache cannot recognise. On S89 thumbnails against
reviewed truth it moved identity recall 0.964 to 0.975 (precision 1.0) and star
accuracy 0.913 to 0.950. Hashes, recipe, evidence and caveats are in
`outputs/kronos_arcface_star_v5_count_s7.provenance.json`. Do not pair this model with
the older `portrait-canonical*` caches: a cache is only valid for the model that built
it. The in-video pipeline still uses `outputs/kronos_arcface.onnx`; this pair has only
been evaluated on thumbnails.

Each `<id>.jpg` is paired with `<id>.analysis.duckdb`; thumbnails without an
analysis file are counted and skipped. Videos that already carry thumbnail evidence
are skipped too, so a rerun resumes. Pass `--force` to attach a fresh current
analysis anyway (for example after changing models), `--video-id` (repeatable) to
restrict the run, and `--artifact-output-dir` to move the `<id>.json` artifacts out
of the thumbnails directory. A failure on one video is logged and the run continues;
the final JSON line lists attached, failed, missing and already-attached counts, and
the exit code is 1 if any video failed. `--dry-run` lists the planned videos without
loading models or writing anything. This writes into the analysis files, so try one
video with `--video-id` first. The `--character-model` and `--cache` must come from
the same training run.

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

See [docs/thumbnail_roster_debugging.md](/F:/projects/kronos/docs/thumbnail_roster_debugging.md)
for score-diagnosis and PyTorch-versus-ONNX commands.

### Export descriptions, scores, and battle time

Reviewed exports read `outputs/video-discovery/discovery.sqlite3` locally; the CLI
can override it with `--discovery-db PATH`. A reviewed release is written as
`<REGION>/<DATE>/season.duckdb` plus one `timelines/<source>/<video_id>.parquet` file per published
video. The database contains only `seasons`, `videos`, `teams` and
`team_members`; skill-card uses and high-volume timeline samples stay in Parquet.

`videos` carries the original title, description, channel ID/name, and one checked
score. A full title score is compared only with observed main-sequence results;
showcase scores cannot satisfy that check. A conflict leaves the published score
null and is recorded in `validation.json` and the HTML report. Missing metadata and
excluded review rows are reported there as well, outside the release database.

Each team keeps only an observed `battle_time_ms`. Consumers may sum known team
times within a sequence; an unknown team time remains null and is never converted
to a zero-duration run. Main and showcase teams stay separated by `attempt_type`
and `sequence_id`.

Native skill state/copy training and artifact regeneration: [contract documentation](docs/native-skill-state.md).
