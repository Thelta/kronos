from __future__ import annotations

import argparse
import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .character_select import annotate_vis_image, extract_students
from .battle_cost_recognition import (
    BattleCostAcceptancePolicy,
    BattleCostModelConfig,
    BattleCostModelLayer,
)
from .config import CHARACTER_SELECT_CONFIG
from .ocr_engine import OCRBackendConfig, create_ocr_engine
from .ocr_tensorrt_cache import prepare_ocr_tensorrt_caches
from .raid import extract_raid_fields
from .result import extract_result_fields
from .schemas import OCRDump
from .video import analyze_video
from .ort_runtime import OrtRuntimeConfig
from .video_discovery import DEFAULT_MAX_RESULTS_PER_QUERY, DEFAULT_QUERY_SLICE_HOURS

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SceneDetectionResult:
    scene: str | None
    matched_keywords: dict[str, list[dict[str, object]]]
    matched_scenes: list[str]
    failure_reason: str | None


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
        "--battle-cost-model", type=Path, required=True,
        help="Direct 45-class battle-cost ONNX model.",
    )
    video_parser.add_argument("--battle-cost-provider", choices=("tensorrt", "cuda", "cpu"), default="tensorrt")
    video_parser.add_argument("--battle-cost-device-id", type=int, default=0)
    video_parser.add_argument(
        "--battle-cost-source", choices=("classifier", "ocr"), default="classifier",
        help="Cost source; classifier is the production default and OCR is the rollback path.",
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
    thumbnail_parser.add_argument("--yolo-model", type=Path, required=True)
    thumbnail_parser.add_argument("--character-model", type=Path, required=True)
    thumbnail_parser.add_argument("--cache", type=Path, required=True, help="Matching portrait embedding cache.")
    thumbnail_parser.add_argument("--students-json", type=Path, required=True, help="Local SchaleDB students.min.json.")
    thumbnail_parser.add_argument(
        "--students-en-json",
        type=Path,
        required=True,
        help="Local English SchaleDB students.min.json paired with --students-json.",
    )
    thumbnail_parser.add_argument("--provider", choices=("tensorrt", "cuda", "cpu"), default="tensorrt")
    thumbnail_parser.add_argument("--device-id", type=int, default=0)
    thumbnail_parser.add_argument("--input-size", type=int, default=1280)
    thumbnail_parser.add_argument("--proposal-confidence", type=float, default=0.05)
    thumbnail_parser.add_argument("--anchor-confidence", type=float, default=0.25)
    thumbnail_parser.add_argument("--nms-iou", type=float, default=0.50)
    thumbnail_parser.add_argument("--minimum-similarity", type=float, default=0.45)
    thumbnail_parser.add_argument("--minimum-margin", type=float, default=0.12)
    thumbnail_parser.add_argument("--topk", type=int, default=5)
    thumbnail_parser.add_argument("--yolo-canvas-fallback", action="store_true")
    thumbnail_parser.set_defaults(handler=handle_analyze_thumbnail)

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

    batch_parser = subparsers.add_parser(
        "youtube-batch",
        help="Discover, download, and analyze YouTube videos in score order.",
    )
    batch_parser.add_argument("--raid-season", required=True, help="JP Total Assault season, such as S87.")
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
    batch_parser.add_argument("--battle-cost-model", type=Path, required=True)
    batch_parser.add_argument("--battle-cost-provider", choices=("tensorrt", "cuda", "cpu"), default="tensorrt")
    batch_parser.add_argument("--battle-cost-device-id", type=int, default=0)
    batch_parser.add_argument("--battle-cost-source", choices=("classifier", "ocr"), default="classifier")
    batch_parser.add_argument("--battle-cost-known-threshold", type=float, default=0.70)
    batch_parser.add_argument("--battle-cost-unknown-threshold", type=float, default=0.70)
    batch_parser.add_argument("--battle-cost-min-value", type=int, default=-5)
    batch_parser.add_argument("--battle-cost-max-value", type=int, default=11)
    batch_parser.set_defaults(handler=handle_youtube_batch)

    season_parser = subparsers.add_parser(
        "build-season-db",
        help="Import normalized YouTube analysis artifacts into a Plana-stats season DuckDB.",
    )
    season_parser.add_argument("--season", required=True, help="Season identifier, for example S87.")
    season_parser.add_argument(
        "--youtube-analysis", action="append", nargs=2, metavar=("VIDEO_ID", "PATH"), required=True,
        help="YouTube video ID and read-only per-video analysis DuckDB; repeat for more videos.",
    )
    season_parser.add_argument("--output", type=Path, default=None, help="Defaults to outputs/plana-stats/<SEASON>.duckdb.")
    season_parser.set_defaults(handler=handle_build_season_db)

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


def main(argv: list[str] | None = None) -> int:
    configure_logging()
    parser = build_parser()
    args = parser.parse_args(argv)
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
    input_path = Path(args.input)
    if not input_path.is_file():
        raise FileNotFoundError(f"Video input not found: {input_path}")

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    ocr_config = OCRBackendConfig()
    prepare_ocr_tensorrt_caches(ocr_config)
    engine = create_ocr_engine(ocr_config)
    from .raid_skills import create_raid_skill_analyzer

    raid_skill_analyzer = create_raid_skill_analyzer(
        yolo_model_path=args.raid_skill_yolo_model,
        skill_model_path=args.raid_skill_model,
        canonical_cache_path=args.raid_skill_cache,
    )
    battle_cost_classifier = BattleCostModelLayer(
        BattleCostModelConfig(
            model_path=args.battle_cost_model,
            runtime=OrtRuntimeConfig(
                preferred_provider=args.battle_cost_provider,
                cuda_device_id=args.battle_cost_device_id,
            ),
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
        engine=engine,
        raid_skill_analyzer=raid_skill_analyzer,
        battle_cost_classifier=battle_cost_classifier,
        battle_cost_source=args.battle_cost_source,
        analysis_path=analysis_path,
        raid_boss=getattr(args, "raid_boss", "Decagrammaton: Binah"),
    )

    logger.info(
        "Video analysis completed for %s: sampled_frames=%d, resolved_events=%d, skill_detections=%d",
        input_path.name,
        result.sampled_frame_count,
        result.resolved_event_count,
        result.skill_detection_count,
    )
    print(f"{input_path.name} -> {analysis_path.name}")
    return 0


def handle_analyze_thumbnail(args: argparse.Namespace) -> int:
    import cv2

    from .character_prediction import CharacterCardPredictor
    from .character_recognition import CharacterRecognitionConfig, CharacterRecognizer
    from .inference_layers import ArcFaceModelConfig, CharacterArcFaceLayer, YOLOModelConfig, YOLOModelLayer
    from .student_identity import StudentIdentityResolver
    from .thumbnail_analysis import build_thumbnail_analysis_artifact, write_thumbnail_analysis_artifact
    from .thumbnail_analysis_store import attach_thumbnail_analysis
    from .thumbnail_roster import ThumbnailRosterAnalyzer, ThumbnailRosterConfig

    if not args.input.is_file():
        raise FileNotFoundError(f"Thumbnail image was not found: {args.input}")
    image = cv2.imread(str(args.input), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"OpenCV could not decode thumbnail image: {args.input}")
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
    result = ThumbnailRosterAnalyzer(detector, CharacterCardPredictor(character_layer), recognizer, config).analyze(image)
    artifact = build_thumbnail_analysis_artifact(
        result, video_id=args.video_id, source_image_path=args.input,
        resolver=StudentIdentityResolver.from_json(args.students_json, en_path=args.students_en_json),
        analyzer_config=asdict(config),
        model_provenance={"yolo_model": str(args.yolo_model), "character_model": str(args.character_model),
                          "canonical_cache": str(args.cache), "provider": args.provider},
    )
    artifact_path = write_thumbnail_analysis_artifact(args.artifact_output, artifact)
    association = attach_thumbnail_analysis(args.analysis, artifact)
    print(json.dumps({"artifact": str(artifact_path), "analysis": str(args.analysis), "teams": len(artifact.teams),
                      "complete_teams": sum(team.status == "complete" for team in artifact.teams),
                      "partial_teams": sum(team.status == "partial" for team in artifact.teams),
                      "association": association}, ensure_ascii=False))
    return 0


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


def handle_youtube_batch(args: argparse.Namespace) -> int:
    from .analysis_store import recover_completed_analysis
    from .video_discovery import run_discovery_command
    from .youtube_batch import BatchPaths, BatchRunner, YtDlpDownloader

    season = args.raid_season.strip().upper()
    paths = BatchPaths(args.output_root / season)
    analysis_runtime: tuple[Any, Any, Any] | None = None
    analysis_runtime_error: Exception | None = None

    def discover() -> None:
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

    def analyze_candidate(candidate: Any, source_path: Path, analysis_path: Path) -> object:
        nonlocal analysis_runtime, analysis_runtime_error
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
                analysis_runtime = _create_video_analysis_runtime(args)
            except Exception as exc:
                analysis_runtime_error = exc
                raise
        engine, raid_skill_analyzer, battle_cost_classifier = analysis_runtime
        return analyze_video(
            video_path=source_path,
            engine=engine,
            raid_skill_analyzer=raid_skill_analyzer,
            battle_cost_classifier=battle_cost_classifier,
            battle_cost_source=args.battle_cost_source,
            analysis_path=analysis_path,
            raid_boss=candidate.raid_label,
        )

    runner = BatchRunner(
        args.db_path,
        season=season,
        paths=paths,
        downloader=YtDlpDownloader(args.yt_dlp),
        analyzer=analyze_candidate,
        discover=discover,
        batch_size=args.batch_size,
    )

    try:
        if args.loop:
            for result in runner.run_forever(idle_seconds=args.idle_seconds):
                _log_youtube_batch_result(result)
        else:
            result = runner.run_batch()
            _log_youtube_batch_result(result)
            return 2 if result.failures else 0
    except KeyboardInterrupt:
        logger.info("YouTube batch loop stopped")
    return 0


def _create_video_analysis_runtime(args: argparse.Namespace) -> tuple[Any, Any, Any]:
    ocr_config = OCRBackendConfig()
    prepare_ocr_tensorrt_caches(ocr_config)
    engine = create_ocr_engine(ocr_config)
    from .raid_skills import create_raid_skill_analyzer

    raid_skill_analyzer = create_raid_skill_analyzer(
        yolo_model_path=args.raid_skill_yolo_model,
        skill_model_path=args.raid_skill_model,
        canonical_cache_path=args.raid_skill_cache,
    )
    battle_cost_classifier = BattleCostModelLayer(
        BattleCostModelConfig(
            model_path=args.battle_cost_model,
            runtime=OrtRuntimeConfig(
                preferred_provider=args.battle_cost_provider,
                cuda_device_id=args.battle_cost_device_id,
            ),
            policy=BattleCostAcceptancePolicy(
                min_value=args.battle_cost_min_value,
                max_value=args.battle_cost_max_value,
                known_color_magnitude_threshold=args.battle_cost_known_threshold,
                unknown_color_value_threshold=args.battle_cost_unknown_threshold,
            ),
        )
    )
    return engine, raid_skill_analyzer, battle_cost_classifier


def _log_youtube_batch_result(result: Any) -> None:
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


def handle_build_season_db(args: argparse.Namespace) -> int:
    from .season_database import SeasonVideoInput, build_season_database

    result = build_season_database(
        args.season,
        [SeasonVideoInput(youtube_video_id=video_id, analysis_path=path) for video_id, path in args.youtube_analysis],
        output_path=args.output,
    )
    print(json.dumps({
        "output": str(result.output_path), "imported_video_ids": result.imported_video_ids,
        "skipped_video_ids": result.skipped_video_ids, "attempt_count": result.attempt_count,
        "skill_card_use_count": result.skill_card_use_count,
    }, indent=2))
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

    from .character_prediction import CharacterCardPredictor, star_state_label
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
        top_indices = np.argsort(state_probabilities)[::-1][: min(3, len(state_probabilities))]
        result = {
            "image": str(args.image),
            "predicted_character_id": recognition.character_id,
            "predicted_empty": False,
            "predicted_empty_probability": prediction.empty_probability,
            "predicted_star_state": star_state_label(state_index),
            "predicted_star_value": (state_index % 5) + 1,
            "predicted_star_color": "blue" if state_index >= 5 else "yellow",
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
    keywords = {
        "character_select": ["総力戦編成", "開始スキル", "部隊2", "プリセット"],
        "raid": ["BATTLE BOSS", "COST", "AUTO", "区ギブアップ"],
        "result": ["Battle Complete", "Ranking Point", "DEFEAT", "戦闘時間"]
    }

    from rapidfuzz import fuzz

    logger.info("dump %s", " ".join(dump.combined_text.splitlines()))
    if dump.line_count == 0:
        return SceneDetectionResult(
            scene=None,
            matched_keywords={},
            matched_scenes=[],
            failure_reason="no_ocr_lines",
        )

    notification_matches = [
        (index, line)
        for index, line in enumerate(dump.lines)
        if "通知" in line.text
    ]
    if notification_matches:
        line_index, matched_line = notification_matches[0]
        return SceneDetectionResult(
            scene="raid_notification",
            matched_keywords={
                "raid_notification": [
                    {
                        "keyword": "通知",
                        "score": 100.0,
                        "line_index": line_index,
                        "line_text": matched_line.text,
                    }
                ]
            },
            matched_scenes=["raid_notification"],
            failure_reason=None,
        )

    matched_keywords: dict[str, list[dict[str, object]]] = {}
    for scene, scene_keywords in keywords.items():
        for keyword in scene_keywords:
            line_index, matched_line, score = max(
                [
                    (
                    index,
                    line,
                    100.0
                    if keyword.upper() in line.text.upper()
                    else float(fuzz.ratio(keyword.upper(), line.text.upper())),
                    )
                    for index, line in enumerate(dump.lines)
                ],
                key=lambda match: match[2],
            )
            if score > 80:
                matched_keywords.setdefault(scene, []).append(
                    {
                        "keyword": keyword,
                        "score": float(score),
                        "line_index": line_index,
                        "line_text": matched_line.text,
                    }
                )
                logger.info("%s found.", keyword)

    pause_line_index, pause_line, pause_score = max(
        [
            (
                index,
                line,
                100.0
                if "PAUSE" in line.text.upper()
                else float(fuzz.ratio("PAUSE", line.text.upper())),
            )
            for index, line in enumerate(dump.lines)
        ],
        key=lambda match: match[2],
    )
    pause_matched = pause_score > 80
    matched_scenes = [scene for scene in keywords if scene in matched_keywords]

    confirmation_dialog_visible = all(
        text in dump.combined_text for text in ("OK", "キャンセル")
    )
    if "character_select" in matched_keywords and confirmation_dialog_visible:
        scene = None
    elif "character_select" in matched_keywords:
        scene = "character_select"
    elif "result" in matched_keywords:
        scene = "result"
    elif "raid" in matched_keywords and pause_matched:
        scene = "raid_pause"
        matched_keywords[scene] = [
            {
                "keyword": "PAUSE",
                "score": float(pause_score),
                "line_index": pause_line_index,
                "line_text": pause_line.text,
            }
        ]
        matched_scenes.append(scene)
    elif "raid" in matched_keywords:
        scene = "raid"
    else:
        scene = None

    return SceneDetectionResult(
        scene=scene,
        matched_keywords=matched_keywords,
        matched_scenes=matched_scenes,
        failure_reason=(
            None
            if scene is not None
            else (
                "character_select_confirmation_dialog"
                if "character_select" in matched_keywords and confirmation_dialog_visible
                else "no_scene_keyword_match"
            )
        ),
    )
        
        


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
