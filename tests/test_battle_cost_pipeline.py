from __future__ import annotations

import sys
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[1] / "packages" / "kronos-train" / "src"
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from kronos_train.battle_cost_data import BattleCostRow  # noqa: E402
from kronos_train.battle_cost_pipeline import evaluate_battle_cost_logits  # noqa: E402


def test_schema_v2_roi_metadata_is_reported_as_crop_scale_slices() -> None:
    import torch

    metadata = {
        "animation": {"kind": "static", "progress": None},
        "capture": {"resolution_profile": "1080p_like"},
        "format": "nonnegative_single",
        "roi": {"profile": "ordinary", "scale_x": 1.12, "scale_y": 0.97},
        "augmentation": {"blur_radius": None, "down_up_ratio": None, "noise_intensity": None, "jpeg_quality": 95},
    }
    row = BattleCostRow("sample", "val", 0, 22, metadata)
    logits = torch.full((1, 45), -10.0)
    logits[0, 22] = 10.0

    metrics = evaluate_battle_cost_logits(logits, torch.tensor([22]), [row])

    assert "roi_profile:ordinary" in metrics["slices"]
    assert any(key.startswith("roi_crop_scale_x:") for key in metrics["slices"])
    assert any(key.startswith("roi_crop_scale_y:") for key in metrics["slices"])
    assert not any(key.startswith("foreground_scale:") for key in metrics["slices"])
