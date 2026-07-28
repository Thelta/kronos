from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .training_config import apply_overrides, load_json


@dataclass
class BattleCostDataConfig:
    webdataset_shards: list[str] = field(default_factory=list)
    image_width: int = 192
    image_height: int = 160
    batch_size: int = 256
    num_workers: int = 2
    pin_memory: bool = True


@dataclass
class BattleCostModelConfig:
    variant: str = "depthwise"
    dropout: float = 0.10


@dataclass
class BattleCostOptimizerConfig:
    lr: float = 3e-3
    weight_decay: float = 1e-4
    min_lr: float = 1e-5
    warmup_epochs: int = 1


@dataclass
class BattleCostTrainerConfig:
    epochs: int = 25
    patience: int = 5
    mixed_precision: str = "fp32"
    output_dir: str = "training_runs/battle_cost_direct"
    seed: int = 7


@dataclass
class BattleCostTrainConfig:
    data: BattleCostDataConfig = field(default_factory=BattleCostDataConfig)
    model: BattleCostModelConfig = field(default_factory=BattleCostModelConfig)
    optimizer: BattleCostOptimizerConfig = field(default_factory=BattleCostOptimizerConfig)
    trainer: BattleCostTrainerConfig = field(default_factory=BattleCostTrainerConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def battle_cost_config_from_dict(payload: dict[str, Any]) -> BattleCostTrainConfig:
    return BattleCostTrainConfig(
        data=BattleCostDataConfig(**payload["data"]),
        model=BattleCostModelConfig(**payload.get("model", {})),
        optimizer=BattleCostOptimizerConfig(**payload.get("optimizer", {})),
        trainer=BattleCostTrainerConfig(**payload.get("trainer", {})),
    )


def load_battle_cost_config(path: Path, overrides: list[str]) -> BattleCostTrainConfig:
    return battle_cost_config_from_dict(apply_overrides(load_json(path), overrides))
