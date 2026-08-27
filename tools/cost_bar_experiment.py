r"""Run the experimental color-based cost-bar reader on one image.

Example:
    uv run python tools/cost_bar_experiment.py --image D:\path\to\frame.png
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
    return parser


def main(argv: list[str] | None = None) -> int:
    import cv2

    from kronos_analyzer.cost_bar_recognition import read_cost_bar

    args = build_parser().parse_args(argv)
    image = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
    if image is None:
        raise SystemExit(f"Unable to read image: {args.image}")
    reading = read_cost_bar(image)
    if reading is None:
        print(json.dumps({"cost": None, "issue": "cost_bar_not_found"}, indent=2))
        return 1
    payload = reading.diagnostics()
    payload["cost_display"] = f"{reading.cost:.1f}"
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
