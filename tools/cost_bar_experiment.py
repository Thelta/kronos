r"""Run the experimental crop-local cost-bar reader on one image.

The image should already be an approximate crop. For calibration against a
full screenshot, pass ``--crop LEFT TOP RIGHT BOTTOM`` explicitly.

Example:
    uv run python tools/cost_bar_experiment.py --image D:\path\to\bar.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


def _ensure_workspace_path() -> None:
    source = str(Path(__file__).resolve().parents[1] / "src")
    if source not in sys.path:
        sys.path.insert(0, source)


_ensure_workspace_path()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="cost-bar-experiment")
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument(
        "--crop",
        nargs=4,
        type=int,
        metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"),
        help="optional source-image crop; right and bottom are exclusive",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    import cv2

    from kronos_analyzer.cost_bar_recognition import detect_cost_bar

    args = build_parser().parse_args(argv)
    image = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
    if image is None:
        raise SystemExit(f"Unable to read image: {args.image}")

    offset_x = offset_y = 0
    if args.crop is not None:
        left, top, right, bottom = args.crop
        if not (0 <= left < right <= image.shape[1] and 0 <= top < bottom <= image.shape[0]):
            raise SystemExit(f"Crop is outside the {image.shape[1]}x{image.shape[0]} image")
        image = image[top:bottom, left:right]
        offset_x, offset_y = left, top

    result = detect_cost_bar(image)
    payload = result.diagnostics()
    payload["cost_display"] = None if result.value is None else f"{result.value:.1f}"
    payload["input_crop_shape"] = list(image.shape)
    if result.bar_quad_xy is not None:
        payload["bar_quad_source_xy"] = [
            [x + offset_x, y + offset_y] for x, y in result.bar_quad_xy
        ]
    print(json.dumps(payload, indent=2))
    return 0 if result.accepted else 1


if __name__ == "__main__":
    raise SystemExit(main())
