from __future__ import annotations

import argparse
from pathlib import Path

from .onnx_export import export_onnx, print_export_summary
from .pipeline import dump_star_crops, evaluate_checkpoint, export_gallery, train_from_config
from .prep import main as prepare_manifest_main
from .skill_pipeline import (
    analyze_skill_confusions,
    evaluate_skill_checkpoint,
    export_skill_gallery,
    predict_skill_image,
    train_skill_from_config,
)
from .skill_training_config import load_skill_config
from .training_config import load_config
from .yolo_config import load_config as load_yolo_config
from .yolo_pipeline import prepare_yolo_dataset, train_yolo_from_config
from .battle_cost_config import load_battle_cost_config
from .battle_cost_pipeline import train_battle_cost_from_config


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="kronos-train")
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare_parser = subparsers.add_parser("prepare-manifest", help="Repartition a shittim synthetic manifest.")
    prepare_parser.add_argument("--input-manifest", type=Path, required=True)
    prepare_parser.add_argument("--output-manifest", type=Path, required=True)
    prepare_parser.add_argument("--seed", type=int, default=7)
    prepare_parser.add_argument("--gallery-count", type=int, default=4)
    prepare_parser.add_argument("--train-count", type=int, default=32)
    prepare_parser.add_argument("--val-count", type=int, default=8)
    prepare_parser.add_argument("--test-count", type=int, default=8)
    prepare_parser.set_defaults(handler=handle_prepare_manifest)

    train_parser = subparsers.add_parser("train", help="Train MobileNetV4-small ArcFace model on prepared synthetic data.")
    train_parser.add_argument("--config", type=Path, required=True)
    train_parser.add_argument("--override", action="append", default=[])
    train_parser.add_argument("--device", default="cuda")
    train_parser.add_argument("--dry-run", action="store_true")
    train_parser.set_defaults(handler=handle_train)

    evaluate_parser = subparsers.add_parser("evaluate", help="Evaluate retrieval and auxiliary heads from a checkpoint.")
    evaluate_parser.add_argument("--checkpoint", type=Path, required=True)
    evaluate_parser.add_argument("--subset", default="test_query")
    evaluate_parser.add_argument("--device", default="cuda")
    evaluate_parser.add_argument("--output", type=Path, default=None)
    evaluate_parser.set_defaults(handler=handle_evaluate)

    export_parser = subparsers.add_parser("export-gallery", help="Export gallery prototypes from a checkpoint.")
    export_parser.add_argument("--checkpoint", type=Path, required=True)
    export_parser.add_argument("--output", type=Path, required=True)
    export_parser.add_argument("--device", default="cuda")
    export_parser.add_argument("--canonical-shards", action="append", default=None)
    export_parser.set_defaults(handler=handle_export_gallery)

    dump_parser = subparsers.add_parser("dump-star-crops", help="Save debug star ROI crops from a manifest subset.")
    dump_parser.add_argument("--config", type=Path, required=True)
    dump_parser.add_argument("--override", action="append", default=[])
    dump_parser.add_argument("--subset", default="val_query")
    dump_parser.add_argument("--output-dir", type=Path, required=True)
    dump_parser.add_argument("--limit", type=int, default=20)
    dump_parser.set_defaults(handler=handle_dump_star_crops)

    skill_train_parser = subparsers.add_parser("train-skill", help="Train ArcFace skill classifier with an empty gate.")
    skill_train_parser.add_argument("--config", type=Path, required=True)
    skill_train_parser.add_argument("--override", action="append", default=[])
    skill_train_parser.add_argument("--device", default="cuda")
    skill_train_parser.add_argument("--dry-run", action="store_true")
    skill_train_parser.set_defaults(handler=handle_train_skill)

    skill_evaluate_parser = subparsers.add_parser("evaluate-skill", help="Evaluate skill retrieval and empty-gate behavior from a checkpoint.")
    skill_evaluate_parser.add_argument("--checkpoint", type=Path, required=True)
    skill_evaluate_parser.add_argument("--subset", default="test_query")
    skill_evaluate_parser.add_argument("--device", default="cuda")
    skill_evaluate_parser.add_argument("--output", type=Path, default=None)
    skill_evaluate_parser.add_argument("--canonical-shards", action="append", default=None)
    skill_evaluate_parser.set_defaults(handler=handle_evaluate_skill)

    skill_confusions_parser = subparsers.add_parser("analyze-skill-confusions", help="Aggregate which skill identities are nearest competitors for a checkpoint.")
    skill_confusions_parser.add_argument("--checkpoint", type=Path, required=True)
    skill_confusions_parser.add_argument("--subset", default="test_query")
    skill_confusions_parser.add_argument("--device", default="cuda")
    skill_confusions_parser.add_argument("--output", type=Path, default=None)
    skill_confusions_parser.add_argument("--canonical-shards", action="append", default=None)
    skill_confusions_parser.add_argument("--topn", type=int, default=10)
    skill_confusions_parser.set_defaults(handler=handle_analyze_skill_confusions)

    skill_export_parser = subparsers.add_parser("export-skill-gallery", help="Export skill gallery prototypes from a checkpoint.")
    skill_export_parser.add_argument("--checkpoint", type=Path, required=True)
    skill_export_parser.add_argument("--output", type=Path, required=True)
    skill_export_parser.add_argument("--device", default="cuda")
    skill_export_parser.add_argument("--canonical-shards", action="append", default=None)
    skill_export_parser.set_defaults(handler=handle_export_skill_gallery)

    skill_predict_parser = subparsers.add_parser("predict-skill-image", help="Run one image through a skill checkpoint and print predictions.")
    skill_predict_parser.add_argument("--checkpoint", type=Path, required=True)
    skill_predict_parser.add_argument("--image", type=Path, required=True)
    skill_predict_parser.add_argument("--device", default="cuda")
    skill_predict_parser.add_argument("--topk", type=int, default=5)
    skill_predict_parser.set_defaults(handler=handle_predict_skill_image)

    yolo_prepare_parser = subparsers.add_parser("prepare-yolo", help="Prepare the merged YOLO26 dataset from synthetic and reviewed-real inputs.")
    yolo_prepare_parser.add_argument("--config", type=Path, required=True)
    yolo_prepare_parser.add_argument("--override", action="append", default=[])
    yolo_prepare_parser.set_defaults(handler=handle_prepare_yolo)

    yolo_train_parser = subparsers.add_parser("train-yolo", help="Train the merged YOLO26 detector from config.")
    yolo_train_parser.add_argument("--config", type=Path, required=True)
    yolo_train_parser.add_argument("--override", action="append", default=[])
    yolo_train_parser.add_argument("--skip-prepare", action="store_true")
    yolo_train_parser.set_defaults(handler=handle_train_yolo)

    onnx_parser = subparsers.add_parser("export-onnx", help="Export a character, skill, or YOLO checkpoint to ONNX.")
    onnx_parser.add_argument("--kind", choices=("character", "skill", "yolo", "battle_cost"), required=True)
    onnx_parser.add_argument("--checkpoint", type=Path, required=True)
    onnx_parser.add_argument("--output", type=Path, required=True)
    onnx_parser.add_argument("--device", default="cpu")
    onnx_parser.add_argument("--opset", type=int, default=17)
    onnx_parser.add_argument("--fixed-batch", action="store_true", help="Export a fixed batch size of one.")
    onnx_parser.add_argument("--image-size", type=int, default=None, help="YOLO input size; ignored for ArcFace models.")
    onnx_parser.add_argument("--simplify", action="store_true", help="Run Ultralytics ONNX simplification for YOLO.")
    onnx_parser.set_defaults(handler=handle_export_onnx)

    battle_cost_parser = subparsers.add_parser("train-battle-cost", help="Train the direct 45-class battle-cost classifier.")
    battle_cost_parser.add_argument("--config", type=Path, required=True)
    battle_cost_parser.add_argument("--override", action="append", default=[])
    battle_cost_parser.add_argument("--device", default="cuda")
    battle_cost_parser.add_argument("--dry-run", action="store_true")
    battle_cost_parser.set_defaults(handler=handle_train_battle_cost)
    return parser


def handle_prepare_manifest(args: argparse.Namespace) -> int:
    prepare_manifest_main(
        [
            "--input-manifest",
            str(args.input_manifest),
            "--output-manifest",
            str(args.output_manifest),
            "--seed",
            str(args.seed),
            "--gallery-count",
            str(args.gallery_count),
            "--train-count",
            str(args.train_count),
            "--val-count",
            str(args.val_count),
            "--test-count",
            str(args.test_count),
        ]
    )
    return 0


def handle_train(args: argparse.Namespace) -> int:
    config = load_config(args.config, args.override)
    train_from_config(config, args.device, dry_run=args.dry_run)
    return 0


def handle_evaluate(args: argparse.Namespace) -> int:
    evaluate_checkpoint(args.checkpoint, args.subset, args.device, args.output)
    return 0


def handle_export_gallery(args: argparse.Namespace) -> int:
    export_gallery(args.checkpoint, args.output, args.device, args.canonical_shards)
    return 0


def handle_dump_star_crops(args: argparse.Namespace) -> int:
    config = load_config(args.config, args.override)
    dump_star_crops(config, args.subset, args.output_dir, args.limit)
    return 0


def handle_train_skill(args: argparse.Namespace) -> int:
    config = load_skill_config(args.config, args.override)
    train_skill_from_config(config, args.device, dry_run=args.dry_run)
    return 0


def handle_evaluate_skill(args: argparse.Namespace) -> int:
    evaluate_skill_checkpoint(args.checkpoint, args.subset, args.device, args.output, args.canonical_shards)
    return 0


def handle_analyze_skill_confusions(args: argparse.Namespace) -> int:
    analyze_skill_confusions(args.checkpoint, args.subset, args.device, args.output, args.canonical_shards, args.topn)
    return 0


def handle_export_skill_gallery(args: argparse.Namespace) -> int:
    export_skill_gallery(args.checkpoint, args.output, args.device, args.canonical_shards)
    return 0


def handle_predict_skill_image(args: argparse.Namespace) -> int:
    predict_skill_image(args.checkpoint, args.image, args.device, args.topk)
    return 0


def handle_prepare_yolo(args: argparse.Namespace) -> int:
    config = load_yolo_config(args.config, args.override)
    prepare_yolo_dataset(config)
    return 0


def handle_train_yolo(args: argparse.Namespace) -> int:
    config = load_yolo_config(args.config, args.override)
    train_yolo_from_config(config, prepare=not args.skip_prepare)
    return 0


def handle_export_onnx(args: argparse.Namespace) -> int:
    summary = export_onnx(
        kind=args.kind,
        checkpoint_path=args.checkpoint,
        output_path=args.output,
        device_name=args.device,
        opset=args.opset,
        dynamic_batch=not args.fixed_batch,
        image_size=args.image_size,
        simplify=args.simplify,
    )
    print_export_summary(summary)
    return 0


def handle_train_battle_cost(args: argparse.Namespace) -> int:
    summary = train_battle_cost_from_config(
        load_battle_cost_config(args.config, args.override), args.device, dry_run=args.dry_run
    )
    print_export_summary(summary)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
