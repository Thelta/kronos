from __future__ import annotations

import random
from pathlib import Path
from typing import Any

from kronos_shared import SyntheticClassificationRow, load_synthetic_rows
from kronos_shared.synthetic import synthetic_row_from_dict

from kronos_shared.webdataset_io import WebDatasetImageStore, load_classification_shards


EMPTY_CHARACTER_ID = "empty"


def load_rows(manifest_path: Path) -> list[SyntheticClassificationRow]:
    rows = load_synthetic_rows(manifest_path)
    if not rows:
        raise ValueError(f"Manifest is empty: {manifest_path}")
    return rows


def load_webdataset_rows(patterns: list[str]) -> tuple[list[SyntheticClassificationRow], WebDatasetImageStore, Path]:
    return load_classification_shards(patterns, row_factory=synthetic_row_from_dict)


def resolve_image_path(dataset_root: Path, image_path: str) -> Path:
    path = Path(image_path)
    if path.is_absolute():
        return path
    return dataset_root / path


def is_empty_row(row: SyntheticClassificationRow) -> bool:
    return bool(row.empty) or row.character_id.strip().lower() == EMPTY_CHARACTER_ID


def ensure_empty_examples(rows: list[SyntheticClassificationRow]) -> None:
    if not any(is_empty_row(row) for row in rows):
        raise ValueError("Manifest must contain at least one empty-labeled example.")


def build_identity_index(rows: list[SyntheticClassificationRow]) -> list[str]:
    ensure_empty_examples(rows)
    identities = sorted({row.character_id for row in rows if not is_empty_row(row)})
    if not identities:
        raise ValueError("Manifest must contain at least one non-empty identity.")
    return identities


def filter_rows(rows: list[SyntheticClassificationRow], subset: str) -> list[SyntheticClassificationRow]:
    return [row for row in rows if row.subset == subset]


def row_cleanliness_key(row: SyntheticClassificationRow) -> tuple[int, int, int, int, int, int]:
    quality = row.quality_policy
    jpeg_quality = int(quality.get("jpeg_quality", 100))
    resize_ratio = float(quality.get("resize_degrade_ratio", 1.0))
    translation = quality.get("translation_px", [0, 0])
    translation_magnitude = sum(abs(int(value)) for value in translation[:2])
    return (
        len(row.obstructions),
        1 if "blur_radius" in quality else 0,
        2 if jpeg_quality < 60 else (1 if jpeg_quality < 80 else 0),
        2 if resize_ratio < 0.7 else (1 if resize_ratio < 0.85 else 0),
        translation_magnitude,
        row.seed,
    )


def supports_gallery_subset(rows: list[SyntheticClassificationRow], gallery_subset: str) -> bool:
    return any(row.subset == gallery_subset for row in rows)


def prepare_runtime_subsets(
    rows: list[SyntheticClassificationRow],
    *,
    train_subset: str,
    val_subset: str,
    test_subset: str,
    gallery_subset: str,
    gallery_count_per_identity: int,
    seed: int,
) -> dict[str, list[SyntheticClassificationRow]]:
    ensure_empty_examples(rows)
    if supports_gallery_subset(rows, gallery_subset):
        return {
            "gallery": [row for row in filter_rows(rows, gallery_subset) if not is_empty_row(row)],
            "train_query": filter_rows(rows, "train_query") or filter_rows(rows, train_subset),
            "val_query": filter_rows(rows, "val_query") or filter_rows(rows, val_subset),
            "test_query": filter_rows(rows, "test_query") or filter_rows(rows, test_subset),
        }

    train_rows = filter_rows(rows, train_subset)
    empty_train_rows = [row for row in train_rows if is_empty_row(row)]
    grouped_train: dict[str, list[SyntheticClassificationRow]] = {}
    for row in train_rows:
        if is_empty_row(row):
            continue
        grouped_train.setdefault(row.character_id, []).append(row)

    rng = random.Random(seed)
    gallery_rows: list[SyntheticClassificationRow] = []
    train_query_rows: list[SyntheticClassificationRow] = []
    for character_id, character_rows in sorted(grouped_train.items()):
        if len(character_rows) <= gallery_count_per_identity:
            raise ValueError(
                f"Identity {character_id} has only {len(character_rows)} training variants; "
                f"need more than gallery_count_per_identity={gallery_count_per_identity}."
            )
        cleanest = sorted(character_rows, key=row_cleanliness_key)
        gallery_selected = cleanest[:gallery_count_per_identity]
        selected_ids = {id(row) for row in gallery_selected}
        remaining = [row for row in character_rows if id(row) not in selected_ids]
        rng.shuffle(remaining)
        gallery_rows.extend(gallery_selected)
        train_query_rows.extend(remaining)

    train_query_rows.extend(empty_train_rows)
    return {
        "gallery": gallery_rows,
        "train_query": train_query_rows,
        "val_query": filter_rows(rows, val_subset),
        "test_query": filter_rows(rows, test_subset),
    }


def degrade_tiny_card_image(
    image: Any,
    *,
    probability: float,
    sizes: list[list[int]],
    size_jitter: float,
    jpeg_quality: list[int] | tuple[int, int] | None = None,
    rng: random.Random | None = None,
) -> Any:
    from PIL import Image

    if probability <= 0.0 or not sizes:
        return image
    rng = rng or random
    if rng.random() > probability:
        return image

    original_size = image.size
    target_width, target_height = rng.choice(sizes)
    jitter = rng.uniform(1.0 - size_jitter, 1.0 + size_jitter)
    target_width = max(8, int(round(float(target_width) * jitter)))
    target_height = max(8, int(round(float(target_height) * jitter)))

    resample_options = [
        Image.Resampling.BILINEAR,
        Image.Resampling.BICUBIC,
        Image.Resampling.LANCZOS,
        Image.Resampling.NEAREST,
    ]
    downsample = rng.choice(resample_options)
    upsample = rng.choice(resample_options)
    small = image.resize((target_width, target_height), downsample)
    if jpeg_quality:
        # Compress at the capture scale, before enlarging, so the blocking and
        # chroma bleed are as coarse as in the real small thumbnails.
        low, high = int(jpeg_quality[0]), int(jpeg_quality[1])
        small = jpeg_roundtrip(small, rng.randint(low, high))
    return small.resize(original_size, upsample)


def jpeg_roundtrip(image: Any, quality: int) -> Any:
    """Encode and decode as 4:2:0 JPEG; deterministic for a given image and quality."""
    import io

    from PIL import Image

    stream = io.BytesIO()
    image.save(stream, format="JPEG", quality=int(quality), subsampling=2)
    stream.seek(0)
    with Image.open(stream) as decoded:
        return decoded.convert("RGB")


def compress_at_capture_scale(image: Any, *, width: int, quality: int) -> Any:
    """Fixed (non-random) version of the tiny-card degradation: shrink to
    `width` px keeping aspect, JPEG at `quality`, enlarge back. Used for the
    deterministic capture-scale validation slice."""
    from PIL import Image

    original_size = image.size
    height = max(8, int(round(original_size[1] * width / original_size[0])))
    small = image.resize((int(width), height), Image.Resampling.BICUBIC)
    return jpeg_roundtrip(small, quality).resize(original_size, Image.Resampling.BICUBIC)


def build_transforms(image_size: int) -> Any:
    from torchvision import transforms

    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )


def build_train_transforms(image_size: int) -> Any:
    from torchvision import transforms

    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.02),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            transforms.RandomErasing(p=0.15, scale=(0.02, 0.12)),
        ]
    )


def star_color_to_index(star_color: str) -> int:
    normalized = star_color.strip().lower()
    if normalized == "yellow":
        return 0
    if normalized == "blue":
        return 1
    raise ValueError(f"Unsupported star_color value: {star_color!r}")


def build_star_slot_indices(*, star_value: int, star_color: str) -> list[int]:
    if not 1 <= int(star_value) <= 5:
        raise ValueError(f"Unsupported star_value: {star_value!r}")
    filled_class = 1 if star_color_to_index(star_color) == 0 else 2
    filled_count = int(star_value)
    return [filled_class] * filled_count + [0] * (5 - filled_count)


STAR_UNKNOWN_STATE_INDEX = 10
STAR_STATE_COUNT = 11


def star_switch_readability(row: SyntheticClassificationRow, *, low: float, high: float) -> tuple[int, float] | None:
    """For a star-switch frame with recorded opacities: the dominant star's
    state index and how readable it is (0 = unknown, 1 = fully readable).
    None for ordinary rows."""
    if row.star_yellow_alpha is None or row.star_blue_alpha is None:
        return None
    if row.star_yellow_value is None or row.star_blue_value is None:
        raise ValueError(f"Row {row.image_path} records star opacities without both grades")
    if not 0.5 <= low < high <= 1.0:
        raise ValueError("star readability bounds must satisfy 0.5 <= low < high <= 1")
    yellow = row.star_yellow_alpha >= row.star_blue_alpha
    dominance = max(row.star_yellow_alpha, row.star_blue_alpha)
    state = build_star_state_index(
        star_value=row.star_yellow_value if yellow else row.star_blue_value,
        star_color="yellow" if yellow else "blue",
    )
    u = min(1.0, max(0.0, (dominance - low) / (high - low)))
    return state, u * u * (3.0 - 2.0 * u)


def build_star_state_index(*, star_value: int, star_color: str) -> int:
    return star_color_to_index(star_color) * 5 + (int(star_value) - 1)


def is_valid_box(box: list[int] | None) -> bool:
    if box is None or len(box) != 4:
        return False
    return float(box[2]) > float(box[0]) and float(box[3]) > float(box[1])


class SyntheticCardDataset:
    def __init__(
        self,
        *,
        rows: list[SyntheticClassificationRow],
        dataset_root: Path,
        character_to_index: dict[str, int],
        image_size: int,
        star_readable_low: float = 0.5,
        star_readable_high: float = 0.8,
        tiny_card_degrade_prob: float = 0.0,
        tiny_card_sizes: list[list[int]] | None = None,
        tiny_card_size_jitter: float = 0.12,
        tiny_card_jpeg_quality: list[int] | None = None,
        capture_scale: tuple[int, int] | None = None,
        image_store: WebDatasetImageStore | None = None,
    ) -> None:
        self.rows = rows
        self.dataset_root = dataset_root
        self.character_to_index = character_to_index
        self.image_size = image_size
        self.star_readable_low = star_readable_low
        self.star_readable_high = star_readable_high
        self.tiny_card_degrade_prob = tiny_card_degrade_prob
        self.tiny_card_sizes = tiny_card_sizes or []
        self.tiny_card_size_jitter = tiny_card_size_jitter
        self.tiny_card_jpeg_quality = tiny_card_jpeg_quality
        # (width, jpeg quality): always applied, for deterministic validation.
        self.capture_scale = capture_scale
        self.image_store = image_store
        self.transform = build_transforms(image_size)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        from PIL import Image

        row = self.rows[index]
        empty = is_empty_row(row)
        if row.identity_only and row.stars_only:
            raise ValueError("identity_only and stars_only cannot both be set")
        auxiliary = not empty and not row.identity_only
        # Unknown-star rows still supervise the state head (as "unknown") and
        # the star box, but have no digit or colour to learn. Star-switch rows
        # with opacities get a soft target split between the dominant state
        # and "unknown" by readability; they train digit/colour only once fully
        # readable.
        switch = star_switch_readability(row, low=self.star_readable_low, high=self.star_readable_high) if auxiliary else None
        star_target = [0.0] * STAR_STATE_COUNT
        if switch is not None:
            switch_state, readability = switch
            star_target[switch_state] += readability
            star_target[STAR_UNKNOWN_STATE_INDEX] += 1.0 - readability
            star_known = readability >= 1.0
            star_value = (switch_state % 5) + 1
            star_color = "blue" if switch_state >= 5 else "yellow"
        else:
            star_known = auxiliary and not row.star_unknown
            star_value, star_color = row.star_value, row.star_color
            if star_known and (star_value is None or star_color is None):
                raise ValueError(f"Row {row.image_path} has no star label and is not marked star_unknown")
            if auxiliary:
                star_target[
                    build_star_state_index(star_value=int(star_value), star_color=star_color) if star_known else STAR_UNKNOWN_STATE_INDEX
                ] = 1.0
        star_state = max(range(STAR_STATE_COUNT), key=star_target.__getitem__) if auxiliary else 0
        image_source = self.image_store.open(row.image_path) if self.image_store is not None else resolve_image_path(self.dataset_root, row.image_path)
        image = Image.open(image_source).convert("RGB")
        width, height = image.size
        image = degrade_tiny_card_image(
            image,
            probability=self.tiny_card_degrade_prob,
            sizes=self.tiny_card_sizes,
            size_jitter=self.tiny_card_size_jitter,
            jpeg_quality=self.tiny_card_jpeg_quality,
        )
        if self.capture_scale is not None:
            image = compress_at_capture_scale(image, width=self.capture_scale[0], quality=self.capture_scale[1])
        scale_x = self.image_size / width
        scale_y = self.image_size / height
        card_box = row.card_box
        scaled_card_box = [
            float(card_box[0]) * scale_x,
            float(card_box[1]) * scale_y,
            float(card_box[2]) * scale_x,
            float(card_box[3]) * scale_y,
        ]
        if not auxiliary or not is_valid_box(row.star_box):
            scaled_star_box = [float("nan"), float("nan"), float("nan"), float("nan")]
        else:
            star_box = row.star_box or [0, 0, 0, 0]
            scaled_star_box = [
                float(star_box[0]) * scale_x,
                float(star_box[1]) * scale_y,
                float(star_box[2]) * scale_x,
                float(star_box[3]) * scale_y,
            ]
        return {
            "image": self.transform(image),
            "identity_index": -1 if empty else self.character_to_index[row.character_id],
            "empty_label": 1.0 if empty else 0.0,
            "star_index": 0 if not star_known else int(star_value) - 1,
            "star_color_index": 0 if not star_known else star_color_to_index(star_color),
            "star_state_index": star_state,
            "star_state_target": star_target,
            "star_slot_indices": [0, 0, 0, 0, 0]
            if not star_known
            else build_star_slot_indices(star_value=int(star_value), star_color=star_color),
            "assist": 0.0 if not auxiliary else (1.0 if row.assist else 0.0),
            "card_box": scaled_card_box,
            "star_box": scaled_star_box,
            "auxiliary_valid": auxiliary,
            "star_known_valid": star_known,
            "identity_valid": not empty and not row.stars_only,
            "assist_valid": auxiliary and not row.stars_only,
            "row": row,
        }


def collate_samples(batch: list[dict[str, Any]]) -> dict[str, Any]:
    import torch

    identity_indices = torch.tensor([item["identity_index"] for item in batch], dtype=torch.long)
    return {
        "images": torch.stack([item["image"] for item in batch]),
        "identity_indices": identity_indices,
        "empty_labels": torch.tensor([item["empty_label"] for item in batch], dtype=torch.float32),
        "non_empty_mask": identity_indices >= 0,
        "auxiliary_mask": torch.tensor([item.get("auxiliary_valid", item["identity_index"] >= 0) for item in batch], dtype=torch.bool),
        "identity_mask": torch.tensor([item.get("identity_valid", item["identity_index"] >= 0) for item in batch], dtype=torch.bool),
        "assist_mask": torch.tensor([item.get("assist_valid", item.get("auxiliary_valid", item["identity_index"] >= 0)) for item in batch], dtype=torch.bool),
        "star_known_mask": torch.tensor(
            [item.get("star_known_valid", item.get("auxiliary_valid", item["identity_index"] >= 0)) for item in batch], dtype=torch.bool
        ),
        "star_indices": torch.tensor([item["star_index"] for item in batch], dtype=torch.long),
        "star_color_indices": torch.tensor([item["star_color_index"] for item in batch], dtype=torch.long),
        "star_state_indices": torch.tensor([item["star_state_index"] for item in batch], dtype=torch.long),
        "star_state_targets": torch.tensor(
            [item.get("star_state_target", [0.0] * STAR_STATE_COUNT) for item in batch], dtype=torch.float32
        ),
        "star_slot_indices": torch.tensor([item["star_slot_indices"] for item in batch], dtype=torch.long),
        "assist": torch.tensor([item["assist"] for item in batch], dtype=torch.float32),
        "card_boxes": torch.tensor([item["card_box"] for item in batch], dtype=torch.float32),
        "star_boxes": torch.tensor([item["star_box"] for item in batch], dtype=torch.float32),
        "rows": [item["row"] for item in batch],
    }
