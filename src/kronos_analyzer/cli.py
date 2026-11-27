from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterable

from .character_select import (
    annotate_vis_image,
    detect_selected_squad_in_dump,
    extract_students,
)
from .battle_cost_recognition import (
    BattleCostAcceptancePolicy,
    BattleCostModelConfig,
    BattleCostModelLayer,
)
from .config import BURST_SAMPLING_CONFIG, CHARACTER_SELECT_CONFIG
from .ocr_engine import OCRBackendConfig, create_ocr_engine
from .ocr_tensorrt_cache import prepare_ocr_tensorrt_caches
from .raid import extract_raid_fields
from .result import extract_result_fields
from .scene_detection import SceneDetectionResult, classify_scene
from .schemas import OCRDump
from .video import analyze_video, create_video_source
from .ort_runtime import OrtRuntimeConfig, TensorRTShapeProfile, configure_cuda_device_schedule
from .video_discovery import DEFAULT_MAX_RESULTS_PER_QUERY, DEFAULT_QUERY_SLICE_HOURS

logger = logging.getLogger(__name__)


def _battle_cost_profile(args: argparse.Namespace) -> TensorRTShapeProfile | None:
    """Fixed 1..COST_BATCH_SIZE TensorRT range so no batch triggers a rebuild."""

    if args.battle_cost_provider != "tensorrt":
        return None
    from .inference_layers import static_image_batch_profile
    from .offline_analyzer import COST_BATCH_SIZE

    return static_image_batch_profile(args.battle_cost_model, COST_BATCH_SIZE)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="kronos-analyzer")
    subparsers = parser.add_subparsers(dest="command", required=True)

    dump_parser = subparsers.add_parser("dump-ocr", help="Run RapidOCR and write dumps plus visualization.")
    dump_parser.add_argument("--input", required=True, help="Image file or directory of images.")
    dump_parser.add_argument("--output", default="outputs/ocr", help="Output directory.")
    dump_parser.add_argument(
        "--glob",
        default="*.png",
        help="Glob used when --input points to a directory.",
    )
    dump_parser.add_argument(
        "--identify-scene",
        default="ocr",
        choices=(
            "ocr",
            "auto",
            "character_select",
            "raid",
            "raid_pause",
            "raid_notification",
            "result",
        ),
        help="Run OCR only, auto-identify the scene, or force a scene-specific pipeline.",
    )
    dump_parser.set_defaults(handler=handle_dump_ocr)

    video_parser = subparsers.add_parser("analyze-video", help="Analyze one video into a unified DuckDB artifact.")
    video_parser.add_argument("--input", required=True, help="Video file to analyze.")
    video_parser.add_argument("--cost-gauge-flash-experiment", action="store_true",
                              help="Enable experimental single-frame gauge flash correction (default: off).")
    video_parser.add_argument("--no-burst-sampling", action="store_true",
                              help="Disable the post-analysis burst pass after skill-use dim ends.")
    video_parser.add_argument("--output", default="outputs/video", help="Output directory.")
    video_parser.add_argument(
        "--raid-boss",
        required=True,
        help="Raid boss name; selects the authoritative battle timer limit.",
    )
    video_parser.add_argument(
        "--raid-skill-yolo-model",
        type=Path,
        required=True,
        help="YOLO ONNX model used to detect raid skill cards.",
    )
    video_parser.add_argument(
        "--raid-skill-model",
        type=Path,
        required=True,
        help="Skill ArcFace ONNX model used to generate embeddings.",
    )
    video_parser.add_argument(
        "--raid-skill-cache",
        type=Path,
        required=True,
        help="Canonical skill embedding DuckDB built for the skill model.",
    )
    video_parser.add_argument(
        "--raid-skill-provider",
        choices=("tensorrt", "cuda", "cpu"),
        default="tensorrt",
        help="ONNX Runtime provider for raid-skill YOLO and ArcFace models.",
    )
    video_parser.add_argument("--raid-skill-device-id", type=int, default=0)
    video_parser.add_argument(
        "--raid-skill-yolo-batch-size", type=int, choices=range(1, 9), default=8,
        metavar="1-8", help="Maximum frames per raid-skill YOLO batch (default: 8).",
    )
    video_parser.add_argument(
        "--raid-skill-arcface-batch-size", type=int, choices=range(1, 33), default=32,
        metavar="1-32", help="Maximum portraits per raid-skill ArcFace call (default: 32).",
    )
    video_parser.add_argument(
        "--battle-cost-model", type=Path, required=True,
        help="Direct 45-class battle-cost ONNX model.",
    )
    video_parser.add_argument("--battle-cost-provider", choices=("tensorrt", "cuda", "cpu"), default="tensorrt")
    video_parser.add_argument("--battle-cost-device-id", type=int, default=0)
    video_parser.add_argument(
        "--cuda-schedule",
        choices=("auto", "blocking"),
        default="blocking",
        help="CUDA host-wait policy; blocking frees CPU threads during GPU synchronization.",
    )
    video_parser.add_argument(
        "--mobile-ocr-batch-size",
        type=_ocr_batch_size,
        default=8,
        help="Cross-frame mobile OCR detection batch size (1-8).",
    )
    video_parser.add_argument(
        "--ocr-rec-batch-size",
        type=int,
        choices=(16, 32, 64),
        default=32,
        help="Maximum OCR recognition bucket batch size.",
    )
    video_parser.add_argument(
        "--ocr-det-postprocess", choices=("rapidocr", "torch_ccl"), default="rapidocr",
        help="Staged CUDA detector postprocessing (torch_ccl is experimental).",
    )
    video_parser.add_argument(
        "--ocr-rec-preprocess",
        choices=("opencv", "torch_two_stage", "torch_fused"),
        default="torch_fused",
        help="Recognition crop preprocessing implementation.",
    )
    video_parser.add_argument(
        "--timer-ctc-policy",
        choices=("off", "shadow", "active"),
        default="shadow",
        help="Mobile grammar-constrained timer refinement policy.",
    )
    video_parser.add_argument(
        "--video-decoder-device",
        choices=("auto", "cuda", "cpu"),
        default="auto",
        help="TorchCodec decode device; auto selects CUDA when available.",
    )
    video_parser.add_argument("--battle-cost-known-threshold", type=float, default=0.70,
                              help="Provisional known-color magnitude confidence threshold.")
    video_parser.add_argument("--battle-cost-unknown-threshold", type=float, default=0.70,
                              help="Provisional unknown-color class confidence threshold.")
    video_parser.add_argument("--battle-cost-min-value", type=int, default=-5)
    video_parser.add_argument("--battle-cost-max-value", type=int, default=11)
    video_parser.set_defaults(handler=handle_analyze_video)

    thumbnail_parser = subparsers.add_parser(
        "analyze-thumbnail",
        help="Recognize ordered thumbnail teams and attach immutable evidence to L1.",
    )
    thumbnail_parser.add_argument("--input", type=Path, required=True, help="Thumbnail image.")
    thumbnail_parser.add_argument("--video-id", required=True, help="YouTube video identifier for the thumbnail.")
    thumbnail_parser.add_argument("--analysis", type=Path, required=True, help="Canonical per-video analysis DuckDB.")
    thumbnail_parser.add_argument("--artifact-output", type=Path, required=True, help="Versioned thumbnail analysis JSON.")
    _add_thumbnail_model_arguments(thumbnail_parser)
    thumbnail_parser.set_defaults(handler=handle_analyze_thumbnail)

    thumbnails_parser = subparsers.add_parser(
        "analyze-thumbnails",
        help="Recognize thumbnail teams for a whole season, loading the models once, and attach them to L1.",
    )
    thumbnails_parser.add_argument("--thumbnails-dir", type=Path, required=True,
                                   help="Directory of <video-id>.jpg thumbnails (see tools/download_season_thumbnails.py).")
    thumbnails_parser.add_argument("--analysis-dir", type=Path, required=True,
                                   help="Directory of <video-id>.analysis.duckdb artifacts; videos without one are skipped.")
    thumbnails_parser.add_argument("--artifact-output-dir", type=Path, default=None,
                                   help="Where <video-id>.json thumbnail artifacts go; defaults to --thumbnails-dir.")
    thumbnails_parser.add_argument("--video-id", action="append", default=[],
                                   help="Only process this video ID; repeatable.")
    thumbnails_parser.add_argument("--force", action="store_true",
                                   help="Reanalyze videos that already carry thumbnail evidence (a new current analysis is attached).")
    thumbnails_parser.add_argument("--dry-run", action="store_true",
                                   help="Report what would be processed without loading models or writing anything.")
    _add_thumbnail_model_arguments(thumbnails_parser)
    thumbnails_parser.set_defaults(handler=handle_analyze_thumbnails)

    discovery_parser = subparsers.add_parser(
        "discover-videos",
        help="Discover YouTube Total Assault videos in one single-shot cycle.",
    )
    discovery_parser.add_argument("--raid-season", help="JP Total Assault season, such as S87; defaults to the active season.")
    discovery_parser.add_argument(
        "--db-path",
        type=Path,
        default=Path("outputs/video-discovery/discovery.sqlite3"),
        help="Persistent SQLite discovery history.",
    )
    discovery_parser.add_argument("--youtube-api-key", default=None, help="YouTube Data API key; defaults to YOUTUBE_API_KEY.")
    discovery_parser.add_argument(
        "--max-results-per-query", type=int, default=DEFAULT_MAX_RESULTS_PER_QUERY,
        help="Accepted videos per JP/EN query; 0 exhausts every result page.",
    )
    discovery_parser.add_argument(
        "--query-slice-hours", type=int, default=DEFAULT_QUERY_SLICE_HOURS,
        help="Split historical search windows to avoid broad-query result truncation; 0 disables slicing.",
    )
    discovery_parser.add_argument("--query-overlap-seconds", type=int, default=1800)
    discovery_parser.set_defaults(handler=handle_discover_videos)

    hydration_parser = subparsers.add_parser(
        "hydrate-youtube-descriptions",
        help="Replace stored YouTube search snippets with full video descriptions.",
    )
    hydration_parser.add_argument("--raid-season", required=True, help="JP Total Assault season, such as S87.")
    hydration_parser.add_argument(
        "--db-path",
        type=Path,
        default=Path("outputs/video-discovery/discovery.sqlite3"),
        help="Existing persistent SQLite discovery history.",
    )
    hydration_parser.add_argument("--youtube-api-key", default=None, help="YouTube Data API key; defaults to YOUTUBE_API_KEY.")
    hydration_parser.set_defaults(handler=handle_hydrate_youtube_descriptions)

    batch_parser = subparsers.add_parser(
        "youtube-batch",
        help="Discover, download, and analyze YouTube videos in score order.",
    )
    batch_parser.add_argument("--raid-season", required=True, help="JP Total Assault season, such as S87.")
    batch_parser.add_argument("--video-id", action="append", default=[],
                              help="Only process this YouTube video ID within the selected season; repeatable.")
    batch_parser.add_argument("--no-discovery", action="store_true",
                              help="Disable YouTube discovery; explicit video IDs can run without catalog entries.")
    batch_parser.add_argument("--raid-boss", default=None,
                              help="Boss for explicit videos when season metadata is unavailable locally.")
    batch_parser.add_argument(
        "--db-path",
        type=Path,
        default=Path("outputs/video-discovery/discovery.sqlite3"),
        help="Existing discovery catalog; it is created on the first discovery pass.",
    )
    batch_parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("outputs/youtube"),
        help="Permanent videos and analysis artifacts are stored below <root>/<season>.",
    )
    batch_parser.add_argument("--batch-size", type=int, default=20)
    batch_parser.add_argument("--cost-gauge-flash-experiment", action="store_true",
                              help="Enable experimental single-frame gauge flash correction (default: off).")
    batch_parser.add_argument("--no-burst-sampling", action="store_true",
                              help="Disable the post-analysis burst pass after skill-use dim ends.")
    batch_parser.add_argument("--loop", action="store_true", help="Keep polling after the current catalog is drained.")
    batch_parser.add_argument("--idle-seconds", type=float, default=300.0)
    batch_parser.add_argument("--yt-dlp", default="yt-dlp", help="yt-dlp executable name or path.")
    batch_parser.add_argument("--youtube-api-key", default=None, help="YouTube Data API key; defaults to YOUTUBE_API_KEY.")
    batch_parser.add_argument(
        "--max-results-per-query", type=int, default=DEFAULT_MAX_RESULTS_PER_QUERY,
        help="Accepted videos per JP/EN query; 0 exhausts every result page.",
    )
    batch_parser.add_argument(
        "--query-slice-hours", type=int, default=DEFAULT_QUERY_SLICE_HOURS,
        help="Split historical search windows to avoid broad-query result truncation; 0 disables slicing.",
    )
    batch_parser.add_argument("--query-overlap-seconds", type=int, default=1800)
    batch_parser.add_argument("--raid-skill-yolo-model", type=Path, required=True)
    batch_parser.add_argument("--raid-skill-model", type=Path, required=True)
    batch_parser.add_argument("--raid-skill-cache", type=Path, required=True)
    batch_parser.add_argument(
        "--raid-skill-provider",
        choices=("tensorrt", "cuda", "cpu"),
        default="tensorrt",
    )
    batch_parser.add_argument("--raid-skill-device-id", type=int, default=0)
    batch_parser.add_argument(
        "--raid-skill-yolo-batch-size", type=int, choices=range(1, 9), default=8,
        metavar="1-8", help="Maximum frames per raid-skill YOLO batch (default: 8).",
    )
    batch_parser.add_argument(
        "--raid-skill-arcface-batch-size", type=int, choices=range(1, 33), default=32,
        metavar="1-32", help="Maximum portraits per raid-skill ArcFace call (default: 32).",
    )
    batch_parser.add_argument(
        "--pipeline-profile", action="store_true",
        help="Write per-video pipeline traces and summaries beside analysis artifacts.",
    )
    batch_parser.add_argument("--battle-cost-model", type=Path, required=True)
    batch_parser.add_argument("--battle-cost-provider", choices=("tensorrt", "cuda", "cpu"), default="tensorrt")
    batch_parser.add_argument("--battle-cost-device-id", type=int, default=0)
    batch_parser.add_argument(
        "--cuda-schedule",
        choices=("auto", "blocking"),
        default="blocking",
    )
    batch_parser.add_argument(
        "--mobile-ocr-batch-size",
        type=_ocr_batch_size,
        default=8,
        help="Cross-frame mobile OCR detection batch size (1-8).",
    )
    batch_parser.add_argument(
        "--ocr-rec-batch-size",
        type=int,
        choices=(16, 32, 64),
        default=32,
    )
    batch_parser.add_argument(
        "--ocr-det-postprocess", choices=("rapidocr", "torch_ccl"), default="rapidocr",
        help="Staged CUDA detector postprocessing (torch_ccl is experimental).",
    )
    batch_parser.add_argument(
        "--ocr-rec-preprocess",
        choices=("opencv", "torch_two_stage", "torch_fused"),
        default="torch_fused",
    )
    batch_parser.add_argument(
        "--timer-ctc-policy",
        choices=("off", "shadow", "active"),
        default="shadow",
    )
    batch_parser.add_argument(
        "--video-decoder-device",
        choices=("auto", "cuda", "cpu"),
        default="auto",
    )
    video_parser.add_argument(
        "--pipeline-profile",
        action="store_true",
        help="Write Perfetto/Chrome pipeline trace and bottleneck summary sidecars.",
    )
    batch_parser.add_argument("--battle-cost-known-threshold", type=float, default=0.70)
    batch_parser.add_argument("--battle-cost-unknown-threshold", type=float, default=0.70)
    batch_parser.add_argument("--battle-cost-min-value", type=int, default=-5)
    batch_parser.add_argument("--battle-cost-max-value", type=int, default=11)
    batch_parser.set_defaults(handler=handle_youtube_batch)

    description_parser = subparsers.add_parser("parse-youtube-descriptions", help="Parse team compositions from the read-only discovery catalog.")
    description_parser.add_argument("--raid-season", required=True, help="JP Total Assault season, for example S87.")
    description_parser.add_argument("--db-path", type=Path, default=Path("outputs/video-discovery/discovery.sqlite3"), help="Read-only discovery SQLite database.")
    description_parser.add_argument("--output", type=Path, default=None, help="Defaults to outputs/youtube-descriptions/<SEASON>.sqlite3.")
    description_parser.add_argument("--limit", type=int, default=None, help="Process at most this many videos; 0 means no limit.")
    description_parser.add_argument("--video-id", action="append", default=[], help="Only process this YouTube video ID; repeatable.")
    description_parser.add_argument("--force", action="store_true", help="Reparse exact terminal results.")
    description_parser.add_argument("--student-cache", type=Path, default=Path(".cache/schaledb"))
    description_parser.add_argument("--refresh-students", action="store_true", help="Refresh both SchaleDB datasets before parsing.")
    description_parser.add_argument("--model", default="deepseek-flash")
    description_parser.add_argument("--base-url", default="")
    description_parser.add_argument("--seed", type=int, default=123)
    description_parser.add_argument("--max-tokens", type=int, default=8192)
    description_parser.add_argument("--temperature", type=float, default=0.0)
    description_parser.add_argument("--top-p", type=float, default=1.0)
    description_parser.add_argument("--model-retries", type=int, default=2)
    description_parser.add_argument("--retry-delay", type=float, default=1.0)
    description_parser.add_argument("--request-timeout", type=float, default=180.0)
    description_parser.add_argument("--request-log", action="store_true")
    description_parser.add_argument("--prompt-output-dir", type=Path, default=None)
    description_parser.add_argument("--include-thoughts", action="store_true", help="Request model reasoning; disabled by default.")
    description_parser.add_argument("--thinking-budget", type=int, default=None)
    description_parser.add_argument("--thinking-level", default=None)
    description_parser.set_defaults(handler=handle_parse_youtube_descriptions)

    description_view_parser = subparsers.add_parser(
        "visualize-youtube-descriptions",
        help="Generate a self-contained HTML view of parsed description teams.",
    )
    _add_description_visualizer_arguments(description_view_parser)
    description_view_parser.set_defaults(handler=handle_visualize_youtube_descriptions)

    description_trace_parser = subparsers.add_parser(
        "visualize-youtube-description-traces",
        help="Generate a self-contained HTML diagnostic view of parser traces.",
    )
    _add_description_visualizer_arguments(description_trace_parser)
    description_trace_parser.set_defaults(handler=handle_visualize_youtube_description_traces)

    review_ingest = subparsers.add_parser("review-ingest", help="Snapshot L1 artifacts and every roster signal into the L2 review store.")
    review_ingest.add_argument("--corpus", required=True, help="Glob of L1 analysis .duckdb artifacts; read-only.")
    review_ingest.add_argument("--store", type=Path, default=Path("outputs/roster-review/review.duckdb"), help="L2 review store; created on first use.")
    review_ingest.add_argument("--description-db", type=Path, default=None, help="Description-parser SQLite store, e.g. outputs/youtube-descriptions/S87.sqlite3.")
    review_ingest.add_argument("--card-floor", type=float, default=0.02, help="Minimum share of segment detections for a skill-card id.")
    review_ingest.add_argument("--card-margin", type=float, default=0.0, help="Minimum ArcFace similarity_margin per detection.")
    review_ingest.add_argument("--force", action="store_true", help="Re-read every artifact, not only changed ones.")
    review_ingest.set_defaults(handler=handle_review_ingest)

    review_serve = subparsers.add_parser(
        "review-serve",
        help="Serve the roster review page for analysis artifacts, ingesting them in the background.",
    )
    review_serve.add_argument(
        "analysis", nargs="*",
        help="Analysis .duckdb paths or globs. Re-read automatically when they change. "
             "Omit to keep tracking whatever --store was built from.")
    review_serve.add_argument(
        "--store", type=Path, default=None,
        help="Review store holding the verdicts. Defaults to <video>.review.duckdb next to a "
             "single analysis, review.duckdb beside several, else outputs/roster-review/review.duckdb.")
    review_serve.add_argument("--description-db", type=Path, default=None,
                              help="Description-parser SQLite store; defaults to the one the store last used.")
    review_serve.add_argument("--discovery-db", type=Path, default=None,
                              help="Video-discovery SQLite supplying title, channel, description and title score "
                                   "for the reviewed export; defaults to outputs/video-discovery/discovery.sqlite3.")
    review_serve.add_argument("--card-floor", type=float, default=None)
    review_serve.add_argument("--card-margin", type=float, default=0.0)
    review_serve.add_argument("--host", default="127.0.0.1")
    review_serve.add_argument("--port", type=int, default=8731)
    review_serve.set_defaults(handler=handle_review_serve)

    skill_review = subparsers.add_parser("skill-review-serve", help="Prepare, review, and export skill training crops in one local web app.")
    skill_review.add_argument("--workspace", type=Path, default=Path("outputs/skill-review"))
    skill_review.add_argument("--host", default="127.0.0.1")
    skill_review.add_argument("--port", type=int, default=8732)
    skill_review.set_defaults(handler=handle_skill_review_serve)

    season_parser = subparsers.add_parser(
        "build-season-db",
        help="Import normalized YouTube analysis artifacts into a Plana-stats season DuckDB.",
    )
    season_parser.add_argument("--season", required=True,
                               help="Season, for example S87. Reviewed exports also take <REGION>/<DATE> "
                                    "(JP/20260902) and resolve either form in plana's calendar.")
    season_parser.add_argument(
        "--youtube-analysis", action="append", nargs=2, metavar=("VIDEO_ID", "PATH"), required=True,
        help="YouTube video ID and read-only per-video analysis DuckDB; repeat for more videos.",
    )
    season_parser.add_argument("--output", type=Path, default=None,
                               help="Defaults to outputs/plana-stats/<SEASON>.duckdb, or "
                                    "outputs/plana-stats/<REGION>/<DATE>/season.duckdb for reviewed releases.")
    season_parser.add_argument("--review-store", type=Path, default=None,
                               help="Publish a fresh snapshot of settled reviewed teams from this review store.")
    season_parser.add_argument("--discovery-db", type=Path, default=None,
                               help="Discovery SQLite database for descriptions and title scores.")
    season_parser.add_argument("--students-json", type=Path, default=None,
                               help="Optional student catalog supplying SquadType roles.")
    season_parser.add_argument("--bundle", type=Path, default=None,
                               help="Also write a ZIP with <SEASON>/tables/*.parquet, per-video Parquet timelines, validation and HTML.")
    season_parser.add_argument("--release", type=Path, default=None, metavar="ROOT",
                               help="Also publish the reviewed release into ROOT in plana's Homework layout "
                                    "(rows upserted into <raid>/<armor>/all/, files into <raid>/<armor>/<REGION>/<DATE>/). "
                                    "Needs --review-store, --discovery-db and --raid-meta.")
    _add_release_arguments(season_parser, raid_meta_required=False)
    season_parser.set_defaults(handler=handle_build_season_db)

    publish_parser = subparsers.add_parser(
        "publish-release",
        help="Upsert an already-built reviewed season into plana's Homework tree "
             "(<raid>/<armor>/all/ database, <raid>/<armor>/<REGION>/<DATE>/ per-video files).",
    )
    publish_parser.add_argument("--database", type=Path, required=True,
                                help="A reviewed schema-v6 season build's season.duckdb.")
    publish_parser.add_argument("--root", type=Path, required=True,
                                help="Homework tree root (<root>/<raid>/<armor>/all/ and <root>/<raid>/<armor>/<REGION>/<DATE>/).")
    _add_release_arguments(publish_parser, raid_meta_required=True)
    publish_parser.set_defaults(handler=handle_publish_release)

    migrate_release_parser = subparsers.add_parser(
        "migrate-release",
        help="Convert a reviewed v4/v5 season release to schema v6 (seasons table, videos.season_id) in place.",
    )
    migrate_release_parser.add_argument("--database", type=Path, required=True,
                                        help="The release's season.duckdb; its per-video folders sit beside it.")
    migrate_release_parser.add_argument("--calendar", type=Path, default=None,
                                        help="Local plana manifest.json (or its calendar) instead of downloading "
                                             "the live /v2/manifest.json.")
    migrate_release_parser.add_argument("--students-json", type=Path, default=None,
                                        help="Student catalog for a v4 release's skill-use sids.")
    migrate_release_parser.set_defaults(handler=handle_migrate_release)

    normalize_parser = subparsers.add_parser(
        "normalize-analysis",
        help="Upgrade a schema-v8 analysis artifact to normalized schema v9.",
    )
    normalize_parser.add_argument("--input", type=Path, required=True)
    normalize_parser.add_argument("--output", type=Path, required=True)
    normalize_parser.add_argument("--raid-boss", required=True)
    normalize_parser.set_defaults(handler=handle_normalize_analysis)

    character_predict_parser = subparsers.add_parser(
        "predict-character-image",
        help="Recognize one character card with an ArcFace ONNX model and canonical cache.",
    )
    character_predict_parser.add_argument("--model", type=Path, required=True, help="Character ArcFace ONNX model.")
    character_predict_parser.add_argument("--cache", type=Path, required=True, help="Matching portrait embedding DuckDB.")
    character_predict_parser.add_argument("--image", type=Path, required=True, help="Character-card image crop.")
    character_predict_parser.add_argument("--provider", choices=("tensorrt", "cuda", "cpu"), default="tensorrt")
    character_predict_parser.add_argument("--device-id", type=int, default=0)
    character_predict_parser.add_argument("--topk", type=int, default=5)
    character_predict_parser.add_argument("--pad-ratio", type=float, default=0.0)
    character_predict_parser.add_argument("--pad-mode", choices=("edge", "reflect", "constant"), default="edge")
    character_predict_parser.add_argument("--dump-dir", type=Path, default=None)
    character_predict_parser.set_defaults(handler=handle_predict_character_image)

    canonical_cache_parser = subparsers.add_parser(
        "build-canonical-cache",
        help="Build a portrait or skill canonical embedding DuckDB from WebDataset shards.",
    )
    canonical_cache_parser.add_argument("--model", type=Path, required=True, help="ArcFace ONNX model.")
    canonical_cache_parser.add_argument(
        "--shards",
        action="append",
        required=True,
        help="Canonical WebDataset shard, glob, or brace pattern; repeat for multiple patterns.",
    )
    canonical_cache_parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output DuckDB path; defaults by model kind beside the first resolved shard.",
    )
    canonical_cache_parser.add_argument(
        "--provider",
        choices=("tensorrt", "cuda", "cpu"),
        default="tensorrt",
    )
    canonical_cache_parser.add_argument("--device-id", type=int, default=0)
    canonical_cache_parser.add_argument("--rebuild", action="store_true")
    canonical_cache_parser.set_defaults(handler=handle_build_canonical_cache)

    analysis_view_parser = subparsers.add_parser(
        "view-analysis",
        help="Visually debug every sampled frame in an analysis DuckDB.",
    )
    analysis_view_parser.add_argument(
        "--db",
        type=Path,
        required=True,
        help="Canonical per-video analysis DuckDB.",
    )
    analysis_view_parser.add_argument(
        "--video",
        type=Path,
        default=None,
        help="Video file; defaults to the source_video_path recorded in the DB.",
    )
    analysis_view_parser.set_defaults(handler=handle_view_analysis)

    view_parser = subparsers.add_parser(
        "view-skills",
        help="Compatibility alias for view-analysis, including legacy skill databases.",
    )
    view_parser.add_argument(
        "--db",
        type=Path,
        required=True,
        help="Per-video analysis DuckDB, or a legacy skill-embeddings DuckDB.",
    )
    view_parser.add_argument(
        "--video",
        type=Path,
        default=None,
        help="Video file; defaults to the source_video_path recorded in the DB.",
    )
    view_parser.set_defaults(handler=handle_view_skills)
    return parser


def _add_description_visualizer_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--raid-season", required=True, help="Raid season, such as S87.")
    parser.add_argument(
        "--db-path",
        type=Path,
        default=None,
        help="Defaults to outputs/youtube-descriptions/<SEASON>.sqlite3.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output HTML path; defaults beside the description SQLite database.",
    )
    parser.add_argument("--run-id", type=int, default=None, help="Parser run to render; defaults to the latest run.")
    parser.add_argument(
        "--exclude-not-present",
        action="store_true",
        help="Do not include videos whose parse status is not_present.",
    )


def ensure_utf8_stdio(streams: Iterable[Any] | None = None) -> None:
    """Write redirected stdout/stderr as UTF-8 instead of the ANSI code page.

    On Windows a pipe or file inherits cp1252, which cannot encode the
    Japanese names in summaries and crashes after the work is done. An
    interactive console is left alone: it already writes UTF-16 natively.
    """
    for stream in streams if streams is not None else (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        encoding = (getattr(stream, "encoding", None) or "").replace("-", "").lower()
        if reconfigure is None or encoding == "utf8" or stream.isatty():
            continue
        reconfigure(encoding="utf-8", errors="backslashreplace")


def main(argv: list[str] | None = None) -> int:
    ensure_utf8_stdio()
    configure_logging()
    parser = build_parser()
    args = parser.parse_args(argv)
    cuda_schedule = getattr(args, "cuda_schedule", None)
    if cuda_schedule is not None:
        configure_cuda_device_schedule(
            cuda_schedule,
            device_ids=(0, getattr(args, "battle_cost_device_id", 0)),
        )
    return args.handler(args)


def handle_dump_ocr(args: argparse.Namespace) -> int:
    input_path = Path(args.input)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    image_paths = collect_images(input_path, args.glob)
    engine = create_ocr_engine(OCRBackendConfig())

    for image_path in image_paths:
        image_array = load_image_array(image_path)
        run = engine.run(image_array, image_path.name)
        dump = run.dump

        json_path = output_dir / f"{image_path.stem}.json"
        txt_path = output_dir / f"{image_path.stem}.txt"
        vis_path = output_dir / f"{image_path.stem}.vis.png"

        json_path.write_text(json.dumps(asdict(dump), indent=2, ensure_ascii=False), encoding="utf-8")
        txt_path.write_text(render_text_dump(dump), encoding="utf-8")
        run.write_visualization(vis_path)

        scene = resolve_scene_mode(args.identify_scene, dump)
        if args.identify_scene != "ocr":
            scene_payload: dict[str, Any] = {"requested": args.identify_scene, "resolved": scene}
            if scene == "character_select":
                students, star_results = extract_students(
                    dump=dump,
                    image_array=image_array,
                    image_stem=image_path.stem,
                    output_dir=output_dir,
                    engine=engine,
                    config=CHARACTER_SELECT_CONFIG,
                )
                scene_payload["students"] = [asdict(item) for item in students]
                scene_payload["star_values"] = [asdict(item) for item in star_results]
                squad = detect_selected_squad_in_dump(dump, image_array, CHARACTER_SELECT_CONFIG)
                scene_payload["selected_squad"] = squad.selected_squad
                scene_payload["squad_tab"] = asdict(squad)
                if star_results:
                    annotate_vis_image(vis_path, star_results)
            elif scene == "raid":
                scene_payload["raid"] = asdict(extract_raid_fields(dump))
            elif scene == "result":
                scene_payload["result"] = asdict(extract_result_fields(dump))
            scene_path = output_dir / f"{image_path.stem}.scene.json"
            scene_path.write_text(json.dumps(scene_payload, indent=2, ensure_ascii=False), encoding="utf-8")

        print(f"{image_path.name} -> {json_path.name}, {txt_path.name}, {vis_path.name}")

    return 0


def handle_analyze_video(args: argparse.Namespace) -> int:
    from .downstream import require_supported_cost_boss

    require_supported_cost_boss(getattr(args, "raid_boss", None))
    started_at = time.perf_counter()
    input_path = Path(args.input)
    if not input_path.is_file():
        raise FileNotFoundError(f"Video input not found: {input_path}")

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    mobile_ocr_batch_size = getattr(args, "mobile_ocr_batch_size", 8)
    ocr_config = OCRBackendConfig(
        det_batch_num=mobile_ocr_batch_size,
        rec_batch_num=getattr(args, "ocr_rec_batch_size", 32),
        rec_preprocess=getattr(args, "ocr_rec_preprocess", "torch_fused"),
        det_postprocess=getattr(args, "ocr_det_postprocess", "rapidocr"),
    )
    prepare_ocr_tensorrt_caches(ocr_config)
    engine = create_ocr_engine(ocr_config)
    from .raid_skills import create_raid_skill_analyzer

    raid_skill_analyzer = create_raid_skill_analyzer(
        yolo_model_path=args.raid_skill_yolo_model,
        skill_model_path=args.raid_skill_model,
        canonical_cache_path=args.raid_skill_cache,
        runtime=OrtRuntimeConfig(
            preferred_provider=getattr(args, "raid_skill_provider", "tensorrt"),
            cuda_device_id=getattr(args, "raid_skill_device_id", 0),
        ),
        yolo_max_batch_size=getattr(args, "raid_skill_yolo_batch_size", 8),
        arcface_max_batch_size=getattr(args, "raid_skill_arcface_batch_size", 32),
    )
    battle_cost_classifier = BattleCostModelLayer(
        BattleCostModelConfig(
            model_path=args.battle_cost_model,
            runtime=OrtRuntimeConfig(
                preferred_provider=args.battle_cost_provider,
                cuda_device_id=args.battle_cost_device_id,
            ),
            profile=_battle_cost_profile(args),
            policy=BattleCostAcceptancePolicy(
                min_value=args.battle_cost_min_value,
                max_value=args.battle_cost_max_value,
                known_color_magnitude_threshold=args.battle_cost_known_threshold,
                unknown_color_value_threshold=args.battle_cost_unknown_threshold,
            ),
        )
    )
    analysis_path = output_dir / f"{input_path.stem}.analysis.duckdb"
    result = analyze_video(
        video_path=input_path,
        cost_gauge_flash_experiment=getattr(args, "cost_gauge_flash_experiment", False),
        burst_sampling=None if getattr(args, "no_burst_sampling", False) else BURST_SAMPLING_CONFIG,
        engine=engine,
        raid_skill_analyzer=raid_skill_analyzer,
        battle_cost_classifier=battle_cost_classifier,
        mobile_ocr_batch_size=mobile_ocr_batch_size,
        raid_skill_yolo_batch_size=getattr(args, "raid_skill_yolo_batch_size", 8),
        raid_skill_arcface_batch_size=getattr(args, "raid_skill_arcface_batch_size", 32),
        timer_ctc_policy=getattr(args, "timer_ctc_policy", "shadow"),
        video_source=create_video_source(
            getattr(args, "video_decoder_device", "auto")
        ),
        analysis_path=analysis_path,
        raid_boss=getattr(args, "raid_boss", "Decagrammaton: Binah"),
        pipeline_profile_path=(
            output_dir / f"{input_path.stem}.pipeline-trace.json.gz"
            if getattr(args, "pipeline_profile", False)
            else None
        ),
    )

    elapsed_seconds = time.perf_counter() - started_at
    logger.info(
        "Video analysis completed for %s: sampled_frames=%d, resolved_events=%d, "
        "skill_detections=%d, total_elapsed_seconds=%.3f",
        input_path.name,
        result.sampled_frame_count,
        result.resolved_event_count,
        result.skill_detection_count,
        elapsed_seconds,
    )
    print(f"{input_path.name} -> {analysis_path.name}")
    return 0


def _add_thumbnail_model_arguments(parser: argparse.ArgumentParser) -> None:
    """Model, cache, student-catalog and threshold options shared by both thumbnail commands."""

    parser.add_argument("--yolo-model", type=Path, required=True)
    parser.add_argument("--character-model", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True, help="Matching portrait embedding cache.")
    parser.add_argument("--students-json", type=Path, required=True, help="Local SchaleDB students.min.json.")
    parser.add_argument(
        "--students-en-json",
        type=Path,
        required=True,
        help="Local English SchaleDB students.min.json paired with --students-json.",
    )
    parser.add_argument("--provider", choices=("tensorrt", "cuda", "cpu"), default="tensorrt")
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--input-size", type=int, default=1280)
    parser.add_argument("--proposal-confidence", type=float, default=0.05)
    parser.add_argument("--anchor-confidence", type=float, default=0.25)
    parser.add_argument("--nms-iou", type=float, default=0.50)
    parser.add_argument("--minimum-similarity", type=float, default=0.45)
    parser.add_argument("--minimum-margin", type=float, default=0.12)
    parser.add_argument("--topk", type=int, default=5)
    parser.add_argument("--yolo-canvas-fallback", action="store_true")


def _build_thumbnail_pipeline(args: argparse.Namespace) -> Any:
    """Load the thumbnail models once and return ``analyze(image_path, video_id, analysis, artifact_output)``."""

    import cv2

    from .character_prediction import CharacterCardPredictor
    from .character_recognition import CharacterRecognitionConfig, CharacterRecognizer
    from .inference_layers import ArcFaceModelConfig, CharacterArcFaceLayer, YOLOModelConfig, YOLOModelLayer
    from .student_identity import StudentIdentityResolver
    from .thumbnail_analysis import build_thumbnail_analysis_artifact, write_thumbnail_analysis_artifact
    from .thumbnail_analysis_store import attach_thumbnail_analysis
    from .thumbnail_roster import ThumbnailRosterAnalyzer, ThumbnailRosterConfig

    runtime = OrtRuntimeConfig(preferred_provider=args.provider, cuda_device_id=args.device_id)
    config = ThumbnailRosterConfig(
        proposal_confidence=args.proposal_confidence,
        anchor_confidence=args.anchor_confidence,
        nms_iou_threshold=args.nms_iou,
        minimum_similarity=args.minimum_similarity,
        minimum_similarity_margin=args.minimum_margin,
        retry_on_failed_layout_canvas=args.yolo_canvas_fallback,
        expected_team_size=6,
    )
    detector = YOLOModelLayer(YOLOModelConfig(
        model_path=args.yolo_model, runtime=runtime, input_size=(args.input_size, args.input_size),
        confidence_threshold=config.proposal_confidence,
    ))
    character_layer = CharacterArcFaceLayer(ArcFaceModelConfig(model_path=args.character_model, runtime=runtime))
    recognizer = CharacterRecognizer.from_cache(
        character_layer, args.cache, CharacterRecognitionConfig(top_k=args.topk),
    )
    analyzer = ThumbnailRosterAnalyzer(detector, CharacterCardPredictor(character_layer), recognizer, config)
    resolver = StudentIdentityResolver.from_json(args.students_json, en_path=args.students_en_json)
    provenance = {"yolo_model": str(args.yolo_model), "character_model": str(args.character_model),
                  "canonical_cache": str(args.cache), "provider": args.provider}

    def analyze(image_path: Path, video_id: str, analysis: Path, artifact_output: Path) -> dict[str, Any]:
        if not image_path.is_file():
            raise FileNotFoundError(f"Thumbnail image was not found: {image_path}")
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"OpenCV could not decode thumbnail image: {image_path}")
        artifact = build_thumbnail_analysis_artifact(
            analyzer.analyze(image), video_id=video_id, source_image_path=image_path,
            resolver=resolver, analyzer_config=asdict(config), model_provenance=provenance,
        )
        artifact_path = write_thumbnail_analysis_artifact(artifact_output, artifact)
        association = attach_thumbnail_analysis(analysis, artifact)
        return {"artifact": str(artifact_path), "analysis": str(analysis), "teams": len(artifact.teams),
                "complete_teams": sum(team.status == "complete" for team in artifact.teams),
                "partial_teams": sum(team.status == "partial" for team in artifact.teams),
                "association": association}

    return analyze


def handle_analyze_thumbnail(args: argparse.Namespace) -> int:
    if not args.input.is_file():
        raise FileNotFoundError(f"Thumbnail image was not found: {args.input}")
    analyze = _build_thumbnail_pipeline(args)
    print(json.dumps(analyze(args.input, args.video_id, args.analysis, args.artifact_output), ensure_ascii=False))
    return 0


def handle_analyze_thumbnails(args: argparse.Namespace) -> int:
    from .thumbnail_analysis_store import load_thumbnail_analysis
    from .thumbnail_batch import plan_thumbnail_batch, run_thumbnail_batch

    plan = plan_thumbnail_batch(
        args.thumbnails_dir, args.analysis_dir, args.artifact_output_dir,
        video_ids=args.video_id, force=args.force,
        is_attached=lambda path: load_thumbnail_analysis(path) is not None,
    )
    if args.dry_run:
        print(json.dumps({"dry_run": True, "to_process": [job.video_id for job in plan.jobs],
                          "already_attached": len(plan.already_attached),
                          "missing_analysis": len(plan.missing_analysis)}, ensure_ascii=False))
        return 0
    if not plan.jobs:
        logger.info("No thumbnails to process")
        analyze = None
    else:
        analyze = _build_thumbnail_pipeline(args)

    def process(job: Any) -> None:
        print(json.dumps(analyze(job.thumbnail, job.video_id, job.analysis, job.artifact_output),
                         ensure_ascii=False), flush=True)

    summary = run_thumbnail_batch(plan, process)
    print(json.dumps(summary.as_dict(), ensure_ascii=False))
    return 1 if summary.failed else 0


def handle_discover_videos(args: argparse.Namespace) -> int:
    from .video_discovery import run_discovery_command

    return run_discovery_command(
        db_path=args.db_path,
        raid_season=args.raid_season,
        youtube_api_key=args.youtube_api_key,
        max_results_per_query=args.max_results_per_query,
        query_overlap_seconds=args.query_overlap_seconds,
        query_slice_hours=args.query_slice_hours,
    )


def handle_hydrate_youtube_descriptions(args: argparse.Namespace) -> int:
    from .video_discovery import hydrate_discovery_descriptions

    result = hydrate_discovery_descriptions(
        db_path=args.db_path,
        raid_season=args.raid_season,
        youtube_api_key=args.youtube_api_key,
    )
    print(json.dumps(result.as_dict(), ensure_ascii=False, separators=(",", ":")))
    return 0


def handle_youtube_batch(args: argparse.Namespace) -> int:
    from .analysis_store import recover_completed_analysis
    from .video_discovery import run_discovery_command
    from .youtube_batch import BatchPaths, BatchRunner, YtDlpDownloader

    season = args.raid_season.strip().upper()
    paths = BatchPaths(args.output_root / season)
    analysis_runtime: tuple[Any, Any, Any] | None = None
    reusable_ocr_engine: Any = None
    analysis_runtime_error: Exception | None = None

    def discover() -> int:
        exit_code = run_discovery_command(
            db_path=args.db_path,
            raid_season=season,
            youtube_api_key=args.youtube_api_key,
            max_results_per_query=args.max_results_per_query,
            query_overlap_seconds=args.query_overlap_seconds,
            query_slice_hours=args.query_slice_hours,
        )
        if exit_code not in (0, 2):
            raise RuntimeError(f"YouTube discovery failed with exit code {exit_code}")
        if exit_code == 2:
            logger.warning("YouTube discovery partially failed; processing the results that were retained")
        return exit_code

    def analyze_candidate(candidate: Any, source_path: Path, analysis_path: Path) -> object:
        nonlocal analysis_runtime, analysis_runtime_error, reusable_ocr_engine
        recovered = recover_completed_analysis(
            analysis_path,
            source_video_path=source_path,
            raid_boss=candidate.raid_label,
        )
        if recovered is not None:
            logger.info(
                "Recovered completed temporary analysis for %s -> %s",
                candidate.video_id,
                recovered,
            )
            return recovered
        if analysis_runtime_error is not None:
            raise RuntimeError("Video analysis runtime initialization previously failed") from analysis_runtime_error
        if analysis_runtime is None:
            try:
                analysis_runtime = _create_video_analysis_runtime(args, engine=reusable_ocr_engine)
            except Exception as exc:
                analysis_runtime_error = exc
                raise
        engine, raid_skill_analyzer, battle_cost_classifier = analysis_runtime
        reusable_ocr_engine = engine
        try:
            return analyze_video(
                video_path=source_path,
                cost_gauge_flash_experiment=getattr(args, "cost_gauge_flash_experiment", False),
                burst_sampling=None if getattr(args, "no_burst_sampling", False) else BURST_SAMPLING_CONFIG,
                engine=engine,
                raid_skill_analyzer=raid_skill_analyzer,
                battle_cost_classifier=battle_cost_classifier,
                mobile_ocr_batch_size=getattr(args, "mobile_ocr_batch_size", 8),
                raid_skill_yolo_batch_size=getattr(args, "raid_skill_yolo_batch_size", 8),
                raid_skill_arcface_batch_size=getattr(args, "raid_skill_arcface_batch_size", 32),
                timer_ctc_policy=getattr(args, "timer_ctc_policy", "shadow"),
                video_source=create_video_source(
                    getattr(args, "video_decoder_device", "auto")
                ),
                analysis_path=analysis_path,
                raid_boss=candidate.raid_label,
                pipeline_profile_path=(
                    analysis_path.parent / f"{candidate.video_id}.pipeline-trace.json.gz"
                    if getattr(args, "pipeline_profile", False) else None
                ),
            )
        finally:
            # Each video releases auxiliary sessions on its inference workers.
            # Their closed bindings cannot be reused for the next video.
            analysis_runtime = None

    runner = BatchRunner(
        args.db_path,
        season=season,
        paths=paths,
        downloader=YtDlpDownloader(args.yt_dlp),
        analyzer=analyze_candidate,
        discover=None if getattr(args, "no_discovery", False) else discover,
        batch_size=args.batch_size,
        video_ids=getattr(args, "video_id", ()),
        direct_video_ids=getattr(args, "no_discovery", False),
        raid_boss=getattr(args, "raid_boss", None),
    )

    try:
        if args.loop:
            for result in runner.run_forever(idle_seconds=args.idle_seconds):
                _log_youtube_batch_result(result, runner)
        else:
            result = runner.run_batch()
            _log_youtube_batch_result(result, runner)
            return 2 if result.failures else 0
    except KeyboardInterrupt:
        logger.info("YouTube batch loop stopped")
    return 0


def _create_video_analysis_runtime(args: argparse.Namespace, *, engine: Any = None) -> tuple[Any, Any, Any]:
    if engine is None:
        ocr_config = OCRBackendConfig(
            det_batch_num=getattr(args, "mobile_ocr_batch_size", 8),
            rec_batch_num=getattr(args, "ocr_rec_batch_size", 32),
            rec_preprocess=getattr(args, "ocr_rec_preprocess", "torch_fused"),
            det_postprocess=getattr(args, "ocr_det_postprocess", "rapidocr"),
        )
        prepare_ocr_tensorrt_caches(ocr_config)
        engine = create_ocr_engine(ocr_config)
    from .raid_skills import create_raid_skill_analyzer

    raid_skill_analyzer = create_raid_skill_analyzer(
        yolo_model_path=args.raid_skill_yolo_model,
        skill_model_path=args.raid_skill_model,
        canonical_cache_path=args.raid_skill_cache,
        runtime=OrtRuntimeConfig(
            preferred_provider=getattr(args, "raid_skill_provider", "tensorrt"),
            cuda_device_id=getattr(args, "raid_skill_device_id", 0),
        ),
        yolo_max_batch_size=getattr(args, "raid_skill_yolo_batch_size", 8),
        arcface_max_batch_size=getattr(args, "raid_skill_arcface_batch_size", 32),
    )
    battle_cost_classifier = BattleCostModelLayer(
        BattleCostModelConfig(
            model_path=args.battle_cost_model,
            runtime=OrtRuntimeConfig(
                preferred_provider=args.battle_cost_provider,
                cuda_device_id=args.battle_cost_device_id,
            ),
            profile=_battle_cost_profile(args),
            policy=BattleCostAcceptancePolicy(
                min_value=args.battle_cost_min_value,
                max_value=args.battle_cost_max_value,
                known_color_magnitude_threshold=args.battle_cost_known_threshold,
                unknown_color_value_threshold=args.battle_cost_unknown_threshold,
            ),
        )
    )
    return engine, raid_skill_analyzer, battle_cost_classifier


def _log_youtube_batch_result(result: Any, runner: Any = None) -> None:
    if runner is not None and result.attempted_count == 0 and not result.failures:
        counts = runner.queue_counts()
        logger.info(
            "Nothing to process: all runnable videos are done (analyzed=%d); remaining are in failures (failed=%d, see failure.txt). Pending=%d",
            counts["analyzed"], counts["failure"], counts["not-analyzed"],
        )
    logger.info(
        "YouTube batch finished attempted=%d downloaded=%d analyzed=%d failures=%d discovery_ran=%s",
        result.attempted_count,
        len(result.downloaded_video_ids),
        len(result.analyzed_video_ids),
        len(result.failures),
        result.discovery_ran,
    )
    for failure in result.failures:
        logger.error("YouTube batch failure video=%s stage=%s error=%s", failure.video_id, failure.stage, failure.message)


def handle_parse_youtube_descriptions(args: argparse.Namespace) -> int:
    from .description_parser.config import ParserConfig
    from .description_parser.discovery import normalize_season
    from .description_parser.runner import parse_descriptions

    season = normalize_season(args.raid_season)
    output = args.output or Path("outputs/youtube-descriptions") / f"{season}.sqlite3"
    config = ParserConfig(
        model_alias=args.model, base_url=args.base_url, seed=args.seed, max_tokens=args.max_tokens,
        temperature=args.temperature, top_p=args.top_p, request_log=args.request_log,
        prompt_output_dir=args.prompt_output_dir, include_thoughts=args.include_thoughts,
        thinking_budget=args.thinking_budget, thinking_level=args.thinking_level,
        model_retries=args.model_retries, retry_delay_seconds=args.retry_delay,
        request_timeout_seconds=args.request_timeout,
    )
    summary = parse_descriptions(
        raid_season=season, discovery_db=args.db_path, output=output, student_cache=args.student_cache,
        refresh_students=args.refresh_students, config=config, limit=args.limit,
        video_ids=tuple(args.video_id), force=args.force,
    )
    print(json.dumps(summary.as_dict(), ensure_ascii=False, separators=(",", ":")))
    return 0


def handle_visualize_youtube_descriptions(args: argparse.Namespace) -> int:
    from .description_parser.discovery import normalize_season
    from .description_parser.visualizer import write_season_visualization

    season = normalize_season(args.raid_season)
    database = args.db_path or Path("outputs/youtube-descriptions") / f"{season}.sqlite3"
    output = args.output or database.with_name(f"{database.stem}.teams.html")
    result = write_season_visualization(
        database,
        output,
        run_id=args.run_id,
        exclude_not_present=args.exclude_not_present,
    )
    print(json.dumps(result.as_dict(), ensure_ascii=False, separators=(",", ":")))
    return 0


def handle_visualize_youtube_description_traces(args: argparse.Namespace) -> int:
    from .description_parser.discovery import normalize_season
    from .description_parser.visualizer import write_trace_visualization

    season = normalize_season(args.raid_season)
    database = args.db_path or Path("outputs/youtube-descriptions") / f"{season}.sqlite3"
    output = args.output or database.with_name(f"{database.stem}.trace.html")
    result = write_trace_visualization(
        database,
        output,
        run_id=args.run_id,
        exclude_not_present=args.exclude_not_present,
    )
    print(json.dumps(result.as_dict(), ensure_ascii=False, separators=(",", ":")))
    return 0


def handle_review_ingest(args: argparse.Namespace) -> int:
    from .roster_review.ingest import ingest
    from .roster_review.join import load_join
    from .roster_review.signals import ExternalSources

    join = load_join()
    summary = ingest(
        corpus=args.corpus,
        store=args.store,
        join=join,
        sources=ExternalSources(description_db=args.description_db),
        card_floor=args.card_floor,
        card_margin=args.card_margin,
        force=args.force,
    )
    _print_review_summary(summary, join)
    return 0


def _print_review_summary(summary: Any, join: Any) -> None:
    print(f"run                : {summary.run_id}")
    print(f"videos read        : {summary.videos_read}")
    dropped = sum(summary.videos_disabled.values())
    reasons = ", ".join(f"{reason} {count}" for reason, count
                        in sorted(summary.videos_disabled.items()))
    # Disabled videos are ingested like any other; the split is reported here so
    # "how many videos does the dataset actually claim, and why not the rest"
    # is answerable from the ingest log alone.
    print(f"  in dataset       : {summary.videos_enabled} enabled, "
          f"{dropped} dropped" + (f"  ({reasons})" if reasons else ""))
    print(f"team segments      : {summary.segments}")
    print(f"  not a team       : {summary.not_a_team_segments}"
          + ("   <- segmentation split out non-team transitions; if this is "
             "large, fix phase_normalization"
             if summary.not_a_team_segments else ""))
    if summary.videos_unreadable:
        print(f"unreadable artifacts ({len(summary.videos_unreadable)}):")
        for path in summary.videos_unreadable:
            print(f"    {path}")
    print("\nsignal                 segments  members  videos  (of "
          f"{summary.segments} segments)")
    for name in sorted(set(summary.coverage_by_signal) | set(summary.video_claims_by_signal)):
        segments = summary.coverage_by_signal.get(name, 0)
        share = 100 * segments / max(1, summary.segments)
        print(f"  {name:20s} {segments:>8} ({share:4.1f}%) {summary.members_by_signal.get(name, 0):>7}"
              f" {summary.video_claims_by_signal.get(name, 0):>7}")
    print(f"\nsegment identity   : {summary.reattach_counts}")
    if summary.name_collisions:
        print(
            f"students sharing a display name ({len(summary.name_collisions)}) "
            f"-- distinct units, NOT merged; text signals cannot separate them:")
        for fold, sids in sorted(summary.name_collisions.items()):
            for sid in sids:
                print(f"    {sid}  {join.name(sid)}  ({join.path_name(sid)})")
    if summary.unresolved_portraits:
        print(f"UNRESOLVED portrait ids ({len(summary.unresolved_portraits)}):")
        for portrait in summary.unresolved_portraits:
            print(f"    {portrait}")


def handle_skill_review_serve(args: argparse.Namespace) -> int:
    from .skill_review.web import serve
    serve(args.workspace, host=args.host, port=args.port)
    return 0


def handle_review_serve(args: argparse.Namespace) -> int:
    from .roster_review.join import load_join
    from .roster_review.web import serve

    store = args.store or _default_review_store(args.analysis)
    serve(
        store=store,
        join=load_join(),
        host=args.host,
        port=args.port,
        corpus=args.analysis or None,
        description_db=args.description_db,
        discovery_db=args.discovery_db,
        card_floor=args.card_floor,
        card_margin=args.card_margin,
    )
    return 0


def _default_review_store(patterns: list[str]) -> Path:
    """Where verdicts live when no --store is given.

    Next to the analysis, so reviewing one artifact needs nothing but its path
    and the verdicts are found again by pointing at the same file. The analysis
    itself is never written: a re-analysis replaces it wholesale and would take
    the verdicts with it.
    """
    from .roster_review.evidence import video_id_for
    from .roster_review.ingest import resolve_corpus

    if not patterns:
        return Path("outputs/roster-review/review.duckdb")
    paths = resolve_corpus(patterns)
    if not paths:
        raise SystemExit(f"no analysis artifacts match: {' '.join(patterns)}")
    if len(paths) == 1:
        path = Path(paths[0])
        return path.with_name(f"{video_id_for(path)}.review.duckdb")
    return Path(os.path.commonpath([os.path.abspath(p) for p in paths])) / "review.duckdb"
def _ocr_batch_size(value: str) -> int:
    batch_size = int(value)
    if not 1 <= batch_size <= 8:
        raise argparse.ArgumentTypeError("mobile OCR batch size must be between 1 and 8")
    return batch_size


def handle_build_season_db(args: argparse.Namespace) -> int:
    from .season_database import SeasonVideoInput, build_season_database

    review_store = getattr(args, "review_store", None)
    bundle = getattr(args, "bundle", None)
    release_root = getattr(args, "release", None)
    if release_root is not None:
        missing = [flag for flag, value in (("--review-store", review_store),
                                            ("--discovery-db", getattr(args, "discovery_db", None)),
                                            ("--raid-meta", getattr(args, "raid_meta", None)))
                   if value is None]
        if missing:
            raise SystemExit("--release needs " + ", ".join(missing))
    push_config = _release_push_config(args)
    if bundle is not None:
        protected = {Path(path).resolve() for _video, path in args.youtube_analysis}
        if review_store is not None:
            protected.add(Path(review_store).resolve())
        if Path(bundle).resolve() in protected:
            raise ValueError("Bundle output must not overwrite an analysis or review database")
    reviewed_options = {}
    if review_store is not None:
        from .roster_review.join import load_join
        from .season_calendar import load_calendar, lookup_season
        reviewed_options = {"calendar_season": lookup_season(load_calendar(getattr(args, "calendar", None)),
                                                             args.season.strip().upper()),
                            "review_store": review_store,
                            "student_join": load_join(students_path=getattr(args, "students_json", None)),
                            "discovery_path": getattr(args, "discovery_db", None)}
    result = build_season_database(
        args.season,
        [SeasonVideoInput(youtube_video_id=video_id, analysis_path=path) for video_id, path in args.youtube_analysis],
        output_path=args.output,
        **reviewed_options,
    )
    if bundle is not None:
        from .season_export_bundle import write_export_bundle
        write_export_bundle(result.output_path, bundle)
    release_summary = None
    if release_root is not None:
        release_summary = _publish_release(result.output_path, release_root, args, push_config)
    print(json.dumps({
        "output": str(result.output_path), "imported_video_ids": result.imported_video_ids,
        "bundle": str(bundle) if bundle is not None else None,
        "release": release_summary,
        "skipped_video_ids": result.skipped_video_ids, "attempt_count": result.attempt_count,
        "skill_card_use_count": result.skill_card_use_count,
    }, indent=2))
    return 0


def _add_release_arguments(parser: argparse.ArgumentParser, *, raid_meta_required: bool) -> None:
    """Options shared by `build-season-db --release` and `publish-release`."""
    parser.add_argument("--raid-meta", type=Path, required=raid_meta_required, default=None,
                        help="plana's data/raid_meta.json; its defense_type gives the armor.")
    parser.add_argument("--calendar", type=Path, default=None,
                        help="Local plana manifest.json (or its calendar) instead of downloading "
                             "the live /v2/manifest.json. Reviewed builds read it for the <REGION>/<DATE> season.")
    parser.add_argument("--push", action="store_true",
                        help="Upload the season folder and the all/ database to S3 (season.duckdb as Brotli, Content-Encoding: br).")
    parser.add_argument("--dry-run", action="store_true", help="With --push: print the uploads, send nothing.")
    parser.add_argument("--s3-bucket", default=None, help="Upload bucket (default: S3_BUCKET).")
    parser.add_argument("--s3-prefix", default=None,
                        help="Key prefix for the Homework tree (default: v2/homework, matching plana's /v2/homework).")
    parser.add_argument("--s3-path", default=None, help="s3://bucket/prefix instead of --s3-bucket/--s3-prefix.")
    parser.add_argument("--s3-profile", default=None, help="AWS profile.")
    parser.add_argument("--s3-region", default=None, help="AWS region.")
    parser.add_argument("--cloudfront-distribution-id", default=None,
                        help="Invalidate the season folder and all/ paths on this distribution.")


def _release_push_config(args: argparse.Namespace):
    """Validated upload settings, before any slow work; None without --push."""
    if getattr(args, "dry_run", False) and not getattr(args, "push", False):
        raise SystemExit("--dry-run only applies with --push")
    if not getattr(args, "push", False):
        return None
    if getattr(args, "release", "unset") is None:
        raise SystemExit("--push needs --release")
    from .season_release import PushConfig, ReleasePublishError
    try:
        return PushConfig.from_destination(
            bucket=args.s3_bucket or (None if args.s3_path else os.environ.get("S3_BUCKET")),
            prefix=args.s3_prefix, s3_path=args.s3_path, profile=args.s3_profile,
            region=args.s3_region, cloudfront_distribution_id=args.cloudfront_distribution_id,
        )
    except ReleasePublishError as error:
        raise SystemExit(str(error)) from error


def _publish_release(database: Path, root: Path, args: argparse.Namespace, push_config) -> dict:
    from .season_release import publish_season_release, push_release
    published = publish_season_release(database, root, raid_meta=args.raid_meta, calendar=args.calendar)
    summary: dict = {
        "all_dir": str(published.all_dir), "season_dir": str(published.season_dir), "all_seasons": list(published.all_seasons),
        "raid": published.key.internal, "armor": published.key.armor,
        "season": published.season.key, "label": published.season.label,
    }
    if push_config is not None:
        pushed = push_release(published, root, push_config, dry_run=args.dry_run)
        summary["push"] = {
            "dry_run": pushed.dry_run, "bucket": push_config.bucket,
            "uploads": [{"file": str(item.path), "key": item.key, "content_type": item.content_type,
                         "content_encoding": item.content_encoding} for item in pushed.uploads],
            "invalidation_paths": pushed.invalidation_paths if push_config.cloudfront_distribution_id else [],
            "invalidation_id": pushed.invalidation_id,
            "stale_remote_keys": pushed.stale_keys,
        }
    return summary


def handle_publish_release(args: argparse.Namespace) -> int:
    push_config = _release_push_config(args)
    print(json.dumps(_publish_release(args.database, args.root, args, push_config), indent=2))
    return 0


def handle_migrate_release(args: argparse.Namespace) -> int:
    import duckdb

    from .reviewed_export import migrate_release_sidecars, migrate_release_to_v5, migrate_release_to_v6
    from .season_calendar import load_calendar, lookup_season

    database = Path(args.database).resolve()
    with duckdb.connect(str(database)) as db:
        tables = {str(row[0]) for row in db.execute("SHOW TABLES").fetchall()}
        if "season_metadata" not in tables:
            label, key = db.execute("SELECT label, season FROM seasons").fetchone()
            print(json.dumps({"database": str(database), "season": key, "label": label, "migrated": False}, indent=2))
            return 0
        label = str(db.execute("SELECT season FROM season_metadata").fetchone()[0])
        season = lookup_season(load_calendar(args.calendar), label)
        join = None
        if args.students_json is not None:
            from .roster_review.join import load_join
            join = load_join(students_path=args.students_json)
        mapping = migrate_release_to_v5(db, join)
        sources = {str(video): str(source) for video, source in
                   db.execute("SELECT video_id, CAST(source AS VARCHAR) FROM videos").fetchall()}
        migrate_release_sidecars(database.parent, mapping, sources)
        migrate_release_to_v6(db, season)
    print(json.dumps({"database": str(database), "season": season.key, "label": season.label,
                      "migrated": True}, indent=2))
    return 0


def handle_normalize_analysis(args: argparse.Namespace) -> int:
    from .analysis_normalization import upgrade_analysis_artifact

    output = upgrade_analysis_artifact(
        args.input,
        args.output,
        raid_boss=args.raid_boss,
    )
    print(output)
    return 0


def handle_predict_character_image(args: argparse.Namespace) -> int:
    import cv2
    import numpy as np

    from .character_prediction import CharacterCardPredictor, star_state_color_value, star_state_label
    from .character_recognition import CharacterRecognitionConfig, CharacterRecognizer
    from .inference_layers import ArcFaceModelConfig, CharacterArcFaceLayer
    from .ort_runtime import OrtRuntimeConfig

    if args.pad_ratio < 0.0:
        raise ValueError("--pad-ratio must be non-negative")
    runtime = OrtRuntimeConfig(preferred_provider=args.provider, cuda_device_id=args.device_id)
    layer = CharacterArcFaceLayer(ArcFaceModelConfig(model_path=args.model, runtime=runtime))
    predictor = CharacterCardPredictor(layer)
    image = load_image_array(args.image)
    image = _pad_character_image(image, args.pad_ratio, args.pad_mode)
    prediction = predictor.predict(image)

    if prediction.empty_probability >= 0.5:
        result = {
            "image": str(args.image),
            "predicted_character_id": "empty",
            "predicted_empty": True,
            "predicted_empty_probability": prediction.empty_probability,
            "predicted_star_state": None,
            "predicted_star_value": None,
            "predicted_star_color": None,
            "predicted_star_confidence": None,
            "predicted_assist": None,
            "top_star_states": [],
            "top_matches": [],
        }
    else:
        recognizer = CharacterRecognizer.from_cache(
            layer,
            args.cache,
            CharacterRecognitionConfig(top_k=args.topk),
        )
        recognition = recognizer.recognize_embedding(prediction.embedding)
        state_probabilities = np.asarray(prediction.star_state_probabilities, dtype=np.float32)
        state_index = int(state_probabilities.argmax())
        star_color, star_value = star_state_color_value(star_state_label(state_index))
        top_indices = np.argsort(state_probabilities)[::-1][: min(3, len(state_probabilities))]
        result = {
            "image": str(args.image),
            "predicted_character_id": recognition.character_id,
            "predicted_empty": False,
            "predicted_empty_probability": prediction.empty_probability,
            "predicted_star_state": star_state_label(state_index),
            "predicted_star_value": star_value,
            "predicted_star_color": star_color,
            "predicted_star_confidence": float(state_probabilities[state_index]),
            "predicted_assist": prediction.assist_probability >= 0.5,
            "top_star_states": [
                {
                    "state": star_state_label(int(index)),
                    "probability": float(state_probabilities[index]),
                }
                for index in top_indices
            ],
            "top_matches": [
                {"character_id": match.character_id, "similarity": match.similarity}
                for match in recognition.top_matches
            ],
        }

    if args.dump_dir is not None:
        args.dump_dir.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(args.dump_dir / "full.png"), image):
            raise RuntimeError(f"Unable to write debug image: {args.dump_dir / 'full.png'}")
        (args.dump_dir / "result.json").write_text(
            json.dumps(result, indent=2), encoding="utf-8"
        )
    print(json.dumps(result, indent=2))
    return 0


def handle_build_canonical_cache(args: argparse.Namespace) -> int:
    from .canonical_embedding_cache import (
        build_canonical_embedding_cache,
        default_canonical_embedding_cache_path,
    )

    metadata = build_canonical_embedding_cache(
        model_path=args.model,
        shard_patterns=args.shards,
        output_path=args.output,
        preferred_provider=args.provider,
        cuda_device_id=args.device_id,
        rebuild=args.rebuild,
    )
    output_path = args.output or default_canonical_embedding_cache_path(args.shards, metadata.model_kind)
    print(
        json.dumps(
            {"output": str(Path(output_path).expanduser().resolve()), **asdict(metadata)},
            indent=2,
        )
    )
    return 0


def handle_view_skills(args: argparse.Namespace) -> int:
    return handle_view_analysis(args)


def handle_view_analysis(args: argparse.Namespace) -> int:
    from .analysis_viewer import run_analysis_viewer

    run_analysis_viewer(
        video_path=args.video,
        database_path=args.db,
    )
    return 0


def _pad_character_image(image: Any, ratio: float, mode: str) -> Any:
    import numpy as np

    if ratio <= 0.0:
        return image
    pad_x = max(1, int(round(image.shape[1] * ratio)))
    pad_y = max(1, int(round(image.shape[0] * ratio)))
    pad_spec = ((pad_y, pad_y), (pad_x, pad_x), (0, 0))
    if mode == "constant":
        return np.pad(image, pad_spec, mode="constant", constant_values=0)
    return np.pad(image, pad_spec, mode="edge" if mode == "edge" else "reflect")


def resolve_scene_mode(mode: str, dump: OCRDump) -> str | None:
    if mode == "ocr":
        return None
    if mode != "auto":
        return mode
    return detect_scene(dump)


def detect_scene(dump: OCRDump) -> str | None:
    return detect_scene_details(dump).scene


def detect_scene_details(dump: OCRDump) -> SceneDetectionResult:
    """Classify one frame from OCR text using ``data/scene_definitions.json``."""
    logger.info("dump %s", " ".join(dump.combined_text.splitlines()))
    return classify_scene(dump)


def format_scene_detection_reason(result: SceneDetectionResult) -> str:
    if result.scene is not None:
        return f"selected={result.scene}"
    return f"unresolved reason={result.failure_reason}"


def summarize_combined_text(text: str, limit: int = 120) -> str:
    collapsed = " ".join(text.split())
    if len(collapsed) <= limit:
        return collapsed
    return f"{collapsed[: limit - 3]}..."


def collect_images(input_path: Path, pattern: str) -> list[Path]:
    if input_path.is_file():
        return [input_path]
    if input_path.is_dir():
        return sorted(path for path in input_path.glob(pattern) if path.is_file())
    raise FileNotFoundError(f"Input not found: {input_path}")


def load_image_array(image_path: Path) -> Any:
    import cv2

    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"Unable to read image: {image_path}")
    return image


def render_text_dump(dump: OCRDump) -> str:
    output_lines: list[str] = [f"image: {dump.image}", f"line_count: {dump.line_count}", ""]
    for index, line in enumerate(dump.lines, start=1):
        output_lines.append(f"[{index}] score={line.score}")
        output_lines.append(line.text)
        output_lines.append(json.dumps(line.box, ensure_ascii=False))
        output_lines.append("")
    return "\n".join(output_lines).strip() + "\n"


def configure_logging() -> None:
    root_logger = logging.getLogger()
    if root_logger.handlers:
        return
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )
