from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from kronos_shared.webdataset_io import MappedShardStore, WebDatasetImageStore, build_index, image_component, json_component

from .battle_cost_model import class_id_for_value


@dataclass(frozen=True)
class BattleCostRow:
    image_path: str
    split: str
    value: int
    class_id: int
    metadata: dict[str, Any]


def _declared_output_size(payload: dict[str, Any]) -> list[Any]:
    """Return the schema-v2 output size, retaining schema-v1 compatibility."""
    return list(payload.get("output_size", payload.get("scene_size", ())))


def load_battle_cost_rows(
    patterns: list[str], *, image_width: int = 192, image_height: int = 160
) -> tuple[list[BattleCostRow], WebDatasetImageStore, Path]:
    index = build_index(patterns)
    mapped = MappedShardStore()
    rows: list[BattleCostRow] = []
    locations = {}
    try:
        for sample in index.samples:
            payload = json_component(sample, mapped)
            if payload.get("mode") != "battle_cost_classification":
                raise ValueError(f"Unexpected battle-cost sample mode for {sample.key!r}")
            expected_size = [image_width, image_height]
            if _declared_output_size(payload) != expected_size:
                raise ValueError(
                    f"Battle-cost sample {sample.key!r} must declare output_size {expected_size}"
                )
            value = payload.get("value")
            class_id = payload.get("value_class_id")
            if isinstance(value, bool) or not isinstance(value, int) or class_id != class_id_for_value(value):
                raise ValueError(f"Battle-cost sample {sample.key!r} has invalid value/class mapping")
            reference = f"__webdataset__/{sample.key}"
            rows.append(BattleCostRow(reference, str(payload.get("split")), value, class_id, payload))
            locations[reference] = image_component(sample)
    except BaseException:
        mapped.close()
        raise
    if not rows:
        mapped.close()
        raise ValueError("Battle-cost WebDataset contains no rows")
    return rows, WebDatasetImageStore(locations=locations, mapped_shards=mapped), index.shard_paths[0].parent


def battle_cost_tensor_from_rgb(image: Any) -> Any:
    import numpy as np
    import torch

    array = np.asarray(image, dtype=np.float32) / 255.0
    array = (array - 0.5) / 0.5
    return torch.from_numpy(array.transpose(2, 0, 1).copy())


class BattleCostDataset:
    def __init__(
        self, rows: list[BattleCostRow], image_store: WebDatasetImageStore, *, image_width: int = 192, image_height: int = 160
    ) -> None:
        self.rows = rows
        self.image_store = image_store
        self.image_size = (image_width, image_height)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        from PIL import Image

        row = self.rows[index]
        image = Image.open(self.image_store.open(row.image_path)).convert("RGB")
        if image.size != self.image_size:
            raise ValueError(f"Battle-cost image {row.image_path!r} has size {image.size}, expected {self.image_size}")
        return {"images": battle_cost_tensor_from_rgb(image), "targets": row.class_id, "row": row}


def collate_battle_cost(samples: list[dict[str, Any]]) -> dict[str, Any]:
    import torch
    return {"images": torch.stack([sample["images"] for sample in samples]), "targets": torch.tensor([sample["targets"] for sample in samples], dtype=torch.long), "rows": [sample["row"] for sample in samples]}
