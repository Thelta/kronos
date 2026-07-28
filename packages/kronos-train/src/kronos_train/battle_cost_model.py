from __future__ import annotations

from typing import Any, Literal


BATTLE_COST_CLASS_COUNT = 45
BATTLE_COST_MIN_VALUE = -22
BATTLE_COST_MAX_VALUE = 22


def class_id_for_value(value: int) -> int:
    if not BATTLE_COST_MIN_VALUE <= int(value) <= BATTLE_COST_MAX_VALUE:
        raise ValueError(f"battle-cost value must be from {BATTLE_COST_MIN_VALUE} through {BATTLE_COST_MAX_VALUE}")
    return int(value) - BATTLE_COST_MIN_VALUE


def value_for_class_id(class_id: int) -> int:
    if not 0 <= int(class_id) < BATTLE_COST_CLASS_COUNT:
        raise ValueError(f"battle-cost class_id must be from 0 through {BATTLE_COST_CLASS_COUNT - 1}")
    return int(class_id) + BATTLE_COST_MIN_VALUE


def build_battle_cost_model(*, variant: Literal["depthwise", "standard"] = "depthwise", dropout: float = 0.10) -> Any:
    """Small 45-way classifier preserving a 4x5 coarse spatial layout."""
    import torch.nn as nn

    if variant not in {"depthwise", "standard"}:
        raise ValueError(f"Unsupported battle-cost model variant: {variant!r}")
    if not 0.0 <= dropout < 1.0:
        raise ValueError("battle-cost dropout must be from 0 through less than 1")

    def conv(in_channels: int, out_channels: int, *, stride: int) -> nn.Module:
        if variant == "standard":
            return nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
            )
        return nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, stride=stride, padding=1, groups=in_channels, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    class BattleCostNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.stem = nn.Sequential(
                nn.Conv2d(3, 24, 3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(24),
                nn.ReLU(inplace=True),
            )
            self.blocks = nn.Sequential(
                conv(24, 32, stride=2), conv(32, 48, stride=2),
                conv(48, 64, stride=2), conv(64, 96, stride=2),
            )
            self.projection = nn.Sequential(
                nn.Conv2d(96, 128, 1, bias=False), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            )
            # The fixed 5x6 feature map needs the four-by-five overlapping
            # two-by-two averages that AdaptiveAvgPool2d would produce.  This
            # exact AvgPool form is supported by the legacy ONNX exporter.
            self.pool = nn.AvgPool2d(kernel_size=2, stride=1)
            self.classifier = nn.Sequential(
                nn.Flatten(), nn.Linear(128 * 4 * 5, 160), nn.ReLU(inplace=True),
                nn.Dropout(dropout), nn.Linear(160, BATTLE_COST_CLASS_COUNT),
            )

        def forward(self, images: Any) -> Any:
            return self.classifier(self.pool(self.projection(self.blocks(self.stem(images)))))

    return BattleCostNet()


def battle_cost_parameter_count(model: Any) -> int:
    return sum(parameter.numel() for parameter in model.parameters())
