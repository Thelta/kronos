from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from kronos_shared import GalleryArtifact, GalleryPrototype, SyntheticClassificationRow, save_gallery_artifact

from .data import (
    STAR_STATE_COUNT,
    SyntheticCardDataset,
    build_identity_index,
    collate_samples,
    ensure_empty_examples,
    is_empty_row,
    load_rows,
    load_webdataset_rows,
    prepare_runtime_subsets,
    star_switch_readability,
)
from .model import build_model
from .training_config import TrainConfig, config_from_dict
from kronos_shared.webdataset_io import MappedShardStore, WebDatasetImageStore, build_index, image_component, json_component


def set_seed(seed: int) -> None:
    random.seed(seed)
    try:
        import numpy as np
        import torch
    except ImportError:
        return
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_training_source(config: TrainConfig) -> tuple[list[SyntheticClassificationRow], WebDatasetImageStore | None, Path]:
    has_manifest = bool(config.data.manifest_path)
    has_shards = bool(config.data.webdataset_shards)
    if has_manifest == has_shards:
        raise ValueError("Configure exactly one of data.manifest_path or data.webdataset_shards for training.")
    if has_shards:
        rows, image_store, dataset_root = load_webdataset_rows(config.data.webdataset_shards)
    else:
        manifest_path = Path(config.data.manifest_path)
        dataset_root = manifest_path.parent
        rows = load_rows(manifest_path)
        image_store = None
    return rows, image_store, dataset_root


def build_loaders(
    config: TrainConfig, *, use_training_gallery: bool = True
) -> tuple[Any, Any | None, Any, list[str], Path]:
    from torch.utils.data import DataLoader

    rows, image_store, dataset_root = load_training_source(config)
    ensure_empty_examples(rows)
    identities = build_identity_index(rows)
    character_to_index = {character_id: index for index, character_id in enumerate(identities)}
    prepared = prepare_runtime_subsets(
        rows,
        train_subset=config.data.train_subset,
        val_subset=config.data.val_subset,
        test_subset=config.data.test_subset,
        gallery_subset=config.data.gallery_subset,
        gallery_count_per_identity=config.data.gallery_count_per_identity,
        seed=config.trainer.seed,
    )
    gallery_rows = prepared["gallery"]
    train_rows = prepared["train_query"]
    val_rows = prepared["val_query"]
    if not train_rows or not val_rows or (use_training_gallery and not gallery_rows):
        required = "gallery, train_query, and val_query" if use_training_gallery else "train_query and val_query"
        raise ValueError(f"Training data must yield non-empty {required} subsets.")

    common = {
        "dataset_root": dataset_root,
        "character_to_index": character_to_index,
        "image_size": config.data.image_size,
        "image_store": image_store,
        "star_readable_low": config.data.star_readable_low,
        "star_readable_high": config.data.star_readable_high,
    }
    gallery_dataset = SyntheticCardDataset(rows=gallery_rows, **common) if use_training_gallery else None
    train_dataset = SyntheticCardDataset(
        rows=train_rows,
        tiny_card_degrade_prob=config.data.tiny_card_degrade_prob,
        tiny_card_sizes=config.data.tiny_card_sizes,
        tiny_card_size_jitter=config.data.tiny_card_size_jitter,
        tiny_card_jpeg_quality=config.data.tiny_card_jpeg_quality or None,
        **common,
    )
    val_dataset = SyntheticCardDataset(rows=val_rows, **common)

    loader_kwargs = {
        "batch_size": config.data.batch_size,
        "num_workers": config.data.num_workers,
        "pin_memory": config.data.pin_memory,
        "collate_fn": collate_samples,
        # Windows spawns workers; keeping them alive avoids a restart every epoch.
        "persistent_workers": config.data.num_workers > 0,
    }
    train_loader = DataLoader(train_dataset, shuffle=True, **loader_kwargs)
    gallery_loader = DataLoader(gallery_dataset, shuffle=False, **loader_kwargs) if gallery_dataset is not None else None
    val_loader = DataLoader(val_dataset, shuffle=False, **loader_kwargs)
    return train_loader, gallery_loader, val_loader, identities, dataset_root


def build_capture_validation_loaders(config: TrainConfig, val_loader: Any) -> dict[str, Any]:
    """Fixed validation slices of readable synthetic cards: native, plus each
    capture width shrunk and JPEG'd at one quality. Same rows every call (seeded
    sample of the independent synthetic val split); never real frames."""
    import random

    from torch.utils.data import DataLoader

    base = val_loader.dataset
    readable = sorted(
        (
            row
            for row in base.rows
            if not is_empty_row(row)
            and not row.identity_only
            and not row.star_unknown
            and (
                (switch := star_switch_readability(row, low=base.star_readable_low, high=base.star_readable_high)) is None
                or switch[1] >= 1.0
            )
        ),
        key=lambda row: row.image_path,
    )
    rng = random.Random(config.data.capture_val_seed)
    rows = rng.sample(readable, min(config.data.capture_val_count, len(readable)))
    scales = {"native": None} | {
        f"w{width}_q{config.data.capture_val_quality}": (int(width), config.data.capture_val_quality)
        for width in config.data.capture_val_widths
    }
    return {
        name: DataLoader(
            SyntheticCardDataset(
                rows=rows,
                dataset_root=base.dataset_root,
                character_to_index=base.character_to_index,
                image_size=base.image_size,
                star_readable_low=base.star_readable_low,
                star_readable_high=base.star_readable_high,
                capture_scale=scale,
                image_store=base.image_store,
            ),
            batch_size=config.data.batch_size,
            shuffle=False,
            num_workers=0,
            collate_fn=collate_samples,
        )
        for name, scale in scales.items()
        if rows
    }


def build_query_loader(config: TrainConfig, subset: str) -> tuple[Any, Any, list[str]]:
    from torch.utils.data import DataLoader

    rows, image_store, dataset_root = load_training_source(config)
    ensure_empty_examples(rows)
    identities = build_identity_index(rows)
    character_to_index = {character_id: index for index, character_id in enumerate(identities)}
    prepared = prepare_runtime_subsets(
        rows,
        train_subset=config.data.train_subset,
        val_subset=config.data.val_subset,
        test_subset=config.data.test_subset,
        gallery_subset=config.data.gallery_subset,
        gallery_count_per_identity=config.data.gallery_count_per_identity,
        seed=config.trainer.seed,
    )
    query_rows = prepared[subset]
    if not query_rows:
        raise ValueError(f"Subset not found or empty: {subset}")
    query_dataset = SyntheticCardDataset(
        rows=query_rows,
        dataset_root=dataset_root,
        character_to_index=character_to_index,
        image_size=config.data.image_size,
        image_store=image_store,
        star_readable_low=config.data.star_readable_low,
        star_readable_high=config.data.star_readable_high,
    )
    query_loader = DataLoader(
        query_dataset,
        batch_size=config.data.batch_size,
        shuffle=False,
        num_workers=config.data.num_workers,
        pin_memory=config.data.pin_memory,
        collate_fn=collate_samples,
    )
    return query_loader, dataset_root, identities


def build_optimizer(config: TrainConfig, model: Any) -> tuple[Any, Any]:
    import torch

    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=config.optimizer.lr,
        weight_decay=config.optimizer.weight_decay,
    )

    def lr_lambda(step: int) -> float:
        total_steps = max(1, config.trainer.epochs)
        progress = min(1.0, step / total_steps)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        min_factor = config.optimizer.min_lr / config.optimizer.lr
        return min_factor + (1.0 - min_factor) * cosine

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    return optimizer, scheduler


def move_batch_to_device(batch: dict[str, Any], device: Any) -> dict[str, Any]:
    moved = {
        "images": batch["images"].to(device, non_blocking=True),
        "identity_indices": batch["identity_indices"].to(device, non_blocking=True),
        "empty_labels": batch["empty_labels"].to(device, non_blocking=True),
        "non_empty_mask": batch["non_empty_mask"].to(device, non_blocking=True),
        "auxiliary_mask": batch.get("auxiliary_mask", batch["non_empty_mask"]).to(device, non_blocking=True),
        "identity_mask": batch.get("identity_mask", batch["non_empty_mask"]).to(device, non_blocking=True),
        "assist_mask": batch.get("assist_mask", batch.get("auxiliary_mask", batch["non_empty_mask"])).to(device, non_blocking=True),
        "star_indices": batch["star_indices"].to(device, non_blocking=True),
        "star_color_indices": batch["star_color_indices"].to(device, non_blocking=True),
        "star_state_indices": batch["star_state_indices"].to(device, non_blocking=True),
        "star_state_targets": batch["star_state_targets"].to(device, non_blocking=True)
        if "star_state_targets" in batch
        else None,
        "star_slot_indices": batch["star_slot_indices"].to(device, non_blocking=True),
        "star_known_mask": batch.get("star_known_mask", batch.get("auxiliary_mask", batch["non_empty_mask"])).to(device, non_blocking=True),
        "assist": batch["assist"].to(device, non_blocking=True),
        "card_boxes": batch["card_boxes"].to(device, non_blocking=True),
        "star_boxes": batch["star_boxes"].to(device, non_blocking=True),
        "rows": batch["rows"],
    }
    return moved


def star_boxes_to_normalized_cxcywh(star_boxes: Any, *, image_size: int) -> tuple[Any, Any]:
    """Convert annotated star boxes from (x0, y0, x1, y1) in network pixels to
    normalized (cx, cy, w, h) targets for the localizer. Rows with non-finite
    boxes (empty cards) are zeroed and flagged invalid."""
    import torch

    valid = torch.isfinite(star_boxes).all(dim=1)
    boxes = torch.where(valid[:, None], star_boxes, torch.zeros_like(star_boxes))
    norm = (boxes / float(image_size)).clamp(0.0, 1.0)
    x0, y0, x1, y1 = norm.unbind(dim=1)
    return torch.stack([(x0 + x1) * 0.5, (y0 + y1) * 0.5, x1 - x0, y1 - y0], dim=1), valid


def compute_losses(config: TrainConfig, outputs: dict[str, Any], batch: dict[str, Any]) -> tuple[Any, dict[str, float]]:
    import torch
    import torch.nn.functional as F

    non_empty_mask = batch["non_empty_mask"]
    auxiliary_mask = batch.get("auxiliary_mask", non_empty_mask) & non_empty_mask
    identity_mask = batch.get("identity_mask", non_empty_mask) & non_empty_mask
    assist_mask = batch.get("assist_mask", auxiliary_mask) & auxiliary_mask
    zero = outputs["empty_logits"].new_zeros(())
    empty_loss = F.binary_cross_entropy_with_logits(outputs["empty_logits"], batch["empty_labels"])
    if bool(identity_mask.any().item()):
        identity_loss = F.cross_entropy(outputs["identity_logits"][identity_mask], batch["identity_indices"][identity_mask])
    else:
        identity_loss = zero
    star_known_mask = batch.get("star_known_mask", auxiliary_mask) & auxiliary_mask
    unknown_state = "star_state_logits" in outputs and outputs["star_state_logits"].shape[1] == 11
    star_loss = zero
    star_color_loss = zero
    if unknown_state and bool(auxiliary_mask.any().item()):
        # One 11-way decision: the readable state, or "unknown" for star-switch
        # frames, against soft targets when the batch carries them.
        star_loss = star_state_loss(outputs["star_state_logits"], batch, auxiliary_mask)
    elif bool(star_known_mask.any().item()):
        star_loss = F.cross_entropy(outputs["star_digit_logits"][star_known_mask], batch["star_indices"][star_known_mask])
    if bool(star_known_mask.any().item()):
        star_color_loss = F.cross_entropy(outputs["star_color_logits"][star_known_mask], batch["star_color_indices"][star_known_mask])
    star_consistency_loss = zero
    # A 10-state reader has no unknown target, so only readable rows apply.
    consistency_mask = auxiliary_mask if unknown_state else star_known_mask
    if "star_state_logits_alt" in outputs and bool(consistency_mask.any().item()):
        star_consistency_loss = star_view_consistency_loss(outputs, batch, consistency_mask)
    assist_loss = F.binary_cross_entropy_with_logits(outputs["assist_logits"][assist_mask], batch["assist"][assist_mask]) if bool(assist_mask.any().item()) else zero

    star_box_loss = zero
    box_target, valid_box = star_boxes_to_normalized_cxcywh(batch["star_boxes"], image_size=config.data.image_size)
    valid = auxiliary_mask & valid_box
    if bool(valid.any().item()):
        star_box_loss = F.l1_loss(outputs["star_box_pred"][valid], box_target[valid])

    total = (
        config.losses.identity_weight * identity_loss
        + config.losses.empty_weight * empty_loss
        + config.losses.star_weight * star_loss
        + config.losses.star_color_weight * star_color_loss
        + config.losses.assist_weight * assist_loss
        + config.losses.star_box_weight * star_box_loss
    )
    if "star_state_logits_alt" in outputs:
        total = total + config.losses.star_consistency_weight * star_consistency_loss
    return total, {
        "identity_loss": float(identity_loss.detach().cpu()),
        "empty_loss": float(empty_loss.detach().cpu()),
        "star_loss": float(star_loss.detach().cpu()),
        "star_color_loss": float(star_color_loss.detach().cpu()),
        "assist_loss": float(assist_loss.detach().cpu()),
        "star_box_loss": float(star_box_loss.detach().cpu()),
        "star_consistency_loss": float(star_consistency_loss.detach().cpu()),
    }


def star_state_loss(logits: Any, batch: dict[str, Any], mask: Any) -> Any:
    """Cross-entropy on the star-state logits: soft targets (star-switch
    readability) when the batch has 11-wide targets, else the hard index."""
    import torch.nn.functional as F

    targets = batch.get("star_state_targets")
    if targets is not None and targets.shape[1] == logits.shape[1]:
        return -(targets[mask] * F.log_softmax(logits[mask].float(), dim=1)).sum(dim=1).mean()
    return F.cross_entropy(logits[mask], batch["star_state_indices"][mask])


def star_view_consistency_loss(outputs: dict[str, Any], batch: dict[str, Any], mask: Any) -> Any:
    """Supervise the shifted view like the main one, and make the two views
    agree on the star state (symmetric KL)."""
    import torch.nn.functional as F

    def symmetric_kl(a: Any, b: Any) -> Any:
        log_a, log_b = F.log_softmax(a.float(), dim=1), F.log_softmax(b.float(), dim=1)
        return 0.5 * (
            F.kl_div(log_a, log_b, log_target=True, reduction="batchmean")
            + F.kl_div(log_b, log_a, log_target=True, reduction="batchmean")
        )

    state, state_alt = outputs["star_state_logits"][mask], outputs["star_state_logits_alt"][mask]
    supervised = star_state_loss(outputs["star_state_logits_alt"], batch, mask)
    return supervised + symmetric_kl(state, state_alt)


def freeze_except(model: Any, prefixes: list[str]) -> list[Any]:
    """Freeze every parameter outside the given module prefixes and return the
    frozen top-level modules, which must also stay in eval mode so BatchNorm
    statistics do not drift during fine-tuning."""
    if not prefixes:
        return []
    trainable = tuple(prefixes)
    for name, parameter in model.named_parameters():
        parameter.requires_grad = name.startswith(trainable)
    if not any(parameter.requires_grad for parameter in model.parameters()):
        raise ValueError(f"trainer.train_only matched no parameters: {prefixes}")
    return [module for name, module in model.named_children() if not name.startswith(trainable)]


def train_one_epoch(
    *,
    model: Any,
    loader: Any,
    optimizer: Any,
    device: Any,
    config: TrainConfig,
) -> dict[str, float]:
    import contextlib
    import torch

    model.train()
    for module in getattr(model, "frozen_modules", []):
        module.eval()
    precision = config.trainer.mixed_precision
    if precision not in {"fp32", "fp16", "bf16"}:
        raise ValueError(f"Unsupported mixed_precision {precision!r}; expected fp32, fp16 or bf16")
    # bf16 has fp32 range, so it needs no loss scaling (Ampere and newer GPUs).
    autocast_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(precision) if device.type == "cuda" else None
    use_fp16 = autocast_dtype is torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16) if use_fp16 else None
    autocast_context = (
        lambda: torch.autocast(device_type="cuda", dtype=autocast_dtype)
        if autocast_dtype is not None
        else contextlib.nullcontext()
    )

    totals = {
        "star_consistency_loss": 0.0,
        "loss": 0.0,
        "identity_loss": 0.0,
        "empty_loss": 0.0,
        "star_loss": 0.0,
        "star_color_loss": 0.0,
        "assist_loss": 0.0,
        "star_box_loss": 0.0,
    }
    total_items = 0
    for batch in loader:
        batch = move_batch_to_device(batch, device)
        safe_identity_indices = batch["identity_indices"].masked_fill(~batch["non_empty_mask"], 0)
        optimizer.zero_grad(set_to_none=True)
        with autocast_context():
            outputs = model(batch["images"], safe_identity_indices, batch["card_boxes"], batch["star_boxes"])
            loss, parts = compute_losses(config, outputs, batch)
        if scaler is not None and scaler.is_enabled():
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        batch_size = batch["images"].shape[0]
        total_items += batch_size
        totals["loss"] += float(loss.detach().cpu()) * batch_size
        for key in ("identity_loss", "empty_loss", "star_loss", "star_color_loss", "assist_loss", "star_box_loss", "star_consistency_loss"):
            totals[key] += parts[key] * batch_size

    return {key: value / total_items for key, value in totals.items()}


def compute_gallery_embeddings(model: Any, loader: Any, identities: list[str], device: Any) -> tuple[Any, dict[str, int]]:
    import torch

    model.eval()
    grouped: dict[str, list[Any]] = {character_id: [] for character_id in identities}
    counts: dict[str, int] = {character_id: 0 for character_id in identities}
    with torch.no_grad():
        for batch in loader:
            batch = move_batch_to_device(batch, device)
            outputs = model(batch["images"], None, batch["card_boxes"], batch["star_boxes"])
            embeddings = outputs["embedding"].detach().cpu()
            for row, embedding in zip(batch["rows"], embeddings):
                grouped[row.character_id].append(embedding)
                counts[row.character_id] += 1

    prototype_vectors = []
    for character_id in identities:
        stacked = torch.stack(grouped[character_id])
        prototype = torch.nn.functional.normalize(stacked.mean(dim=0), dim=0)
        prototype_vectors.append(prototype)
    return torch.stack(prototype_vectors).to(device), counts


@dataclass(frozen=True)
class CanonicalPortraitRecord:
    identity_key: str
    image_path: Path | str
    image_store: WebDatasetImageStore | None = field(default=None, compare=False, repr=False)


@dataclass(frozen=True)
class CanonicalGalleryTensorStore:
    records: list[CanonicalPortraitRecord]
    tensor_batches: list[Any]
    counts: dict[str, int]
    source: str | None = None


def load_canonical_webdataset_records(patterns: list[str]) -> list[CanonicalPortraitRecord]:
    index = build_index(patterns)
    mapped_shards = MappedShardStore()
    locations = {}
    payloads: list[tuple[str, str]] = []
    try:
        for sample in index.samples:
            payload = json_component(sample, mapped_shards)
            identity = payload.get("character_id")
            if not identity:
                raise ValueError(f"Canonical portrait sample {sample.key!r} is missing character_id")
            reference = f"__webdataset__/{sample.key}"
            locations[reference] = image_component(sample)
            payloads.append((str(identity), reference))
    except BaseException:
        mapped_shards.close()
        raise
    if not payloads:
        mapped_shards.close()
        raise ValueError("Canonical WebDataset shards have no usable portrait records")
    image_store = WebDatasetImageStore(locations=locations, mapped_shards=mapped_shards)
    return [
        CanonicalPortraitRecord(identity_key=identity, image_path=reference, image_store=image_store)
        for identity, reference in payloads
    ]


def build_canonical_gallery_tensor_store(
    records: list[CanonicalPortraitRecord],
    config: TrainConfig,
    *,
    source: str | None = None,
) -> CanonicalGalleryTensorStore:
    from PIL import Image
    import torch

    from .data import build_transforms

    transform = build_transforms(config.data.image_size)
    counts: dict[str, int] = {}
    tensor_batches: list[Any] = []
    batch_tensors: list[Any] = []
    stores: dict[int, WebDatasetImageStore] = {}
    try:
        for record in records:
            if record.image_store is None:
                image_source = record.image_path
            else:
                stores[id(record.image_store)] = record.image_store
                image_source = record.image_store.open(str(record.image_path))
            image = Image.open(image_source).convert("RGB")
            batch_tensors.append(transform(image))
            counts[record.identity_key] = counts.get(record.identity_key, 0) + 1
            if len(batch_tensors) >= config.data.batch_size:
                tensor_batches.append(torch.stack(batch_tensors))
                batch_tensors = []
        if batch_tensors:
            tensor_batches.append(torch.stack(batch_tensors))
    finally:
        for image_store in stores.values():
            image_store.close()
    return CanonicalGalleryTensorStore(
        records=records,
        tensor_batches=tensor_batches,
        counts=counts,
        source=source,
    )


def load_canonical_gallery_webdataset_tensor_store(
    patterns: list[str], config: TrainConfig
) -> CanonicalGalleryTensorStore:
    return build_canonical_gallery_tensor_store(
        load_canonical_webdataset_records(patterns),
        config,
        source=", ".join(patterns),
    )


def configured_canonical_gallery_source(config: TrainConfig) -> list[str]:
    return config.data.canonical_gallery_webdataset_shards


def embed_canonical_gallery_tensor_store(
    gallery: CanonicalGalleryTensorStore,
    model: Any,
    device: Any,
) -> tuple[list[CanonicalPortraitRecord], Any, dict[str, int]]:
    import torch

    model.eval()
    embedding_batches = []
    for batch_tensor in gallery.tensor_batches:
        with torch.no_grad():
            outputs = model(batch_tensor.to(device, non_blocking=True), None)
        embedding_batches.append(outputs["embedding"].detach())
    return gallery.records, torch.cat(embedding_batches, dim=0), gallery.counts


def top_unique_identities(similarities: Any, records: list[CanonicalPortraitRecord], limit: int = 3) -> list[str]:
    import torch

    ordered_indices = torch.argsort(similarities, descending=True).tolist()
    identities: list[str] = []
    seen: set[str] = set()
    for index in ordered_indices:
        identity = records[int(index)].identity_key
        if identity in seen:
            continue
        seen.add(identity)
        identities.append(identity)
        if len(identities) >= limit:
            break
    return identities


def row_tags(row: SyntheticClassificationRow) -> list[str]:
    if is_empty_row(row):
        return []
    tags = ["all", "obstructed" if row.obstructions else "clean"]
    quality = row.quality_policy
    if "blur_radius" in quality:
        tags.append("blurred")
    if int(quality.get("jpeg_quality", 100)) <= 60:
        tags.append("jpeg_low")
    if "jpeg_quality" in quality and int(quality.get("jpeg_quality", 100)) > 60:
        tags.append("jpeg_present")
    return tags


def evaluate_retrieval(
    *,
    model: Any,
    gallery_loader: Any,
    query_loader: Any,
    identities: list[str],
    device: Any,
) -> dict[str, Any]:
    import torch

    prototypes, prototype_counts = compute_gallery_embeddings(model, gallery_loader, identities, device)
    index_to_character = {index: character_id for index, character_id in enumerate(identities)}

    model.eval()
    counters: dict[str, dict[str, float]] = {}
    empty_total = 0.0
    empty_correct = 0.0
    empty_true = 0.0
    empty_predicted = 0.0
    empty_true_positive = 0.0

    def ensure(tag: str) -> dict[str, float]:
        if tag not in counters:
            counters[tag] = {
                "count": 0.0,
                "top1": 0.0,
                "top3": 0.0,
                "auxiliary_count": 0.0,
                "identity_count": 0.0,
                "assist_count": 0.0,
                "star": 0.0,
                "star_color": 0.0,
                "assist": 0.0,
            }
        return counters[tag]

    with torch.no_grad():
        for batch in query_loader:
            batch = move_batch_to_device(batch, device)
            outputs = model(batch["images"], None, batch["card_boxes"], batch["star_boxes"])
            embeddings = outputs["embedding"]
            similarities = embeddings @ prototypes.T
            topk_indices = similarities.topk(k=min(3, len(identities)), dim=1).indices
            star_predictions, star_color_predictions = derive_star_predictions(outputs["star_state_logits"])
            assist_predictions = (outputs["assist_logits"].sigmoid() >= 0.5).long()
            empty_predictions = (outputs["empty_logits"].sigmoid() >= 0.5).long()

            for item_index, row in enumerate(batch["rows"]):
                row_is_empty = is_empty_row(row)
                predicted_empty = bool(int(empty_predictions[item_index].detach().cpu()))
                empty_total += 1.0
                empty_true += 1.0 if row_is_empty else 0.0
                empty_predicted += 1.0 if predicted_empty else 0.0
                empty_true_positive += 1.0 if row_is_empty and predicted_empty else 0.0
                empty_correct += 1.0 if row_is_empty == predicted_empty else 0.0
                if row_is_empty:
                    continue
                target_character = row.character_id
                top_characters = [] if predicted_empty else [index_to_character[int(index)] for index in topk_indices[item_index]]
                star_correct = 0
                star_color_correct = 0
                assist_correct = 0
                if not predicted_empty and not row.identity_only:
                    target_count, target_color = star_state_count_color(int(batch["star_state_indices"][item_index]))
                    star_correct = int(int(star_predictions[item_index].detach().cpu()) == target_count)
                    star_color_correct = int(int(star_color_predictions[item_index].detach().cpu()) == target_color)
                    assist_correct = int(int(assist_predictions[item_index].detach().cpu()) == int(bool(row.assist)))
                for tag in row_tags(row):
                    bucket = ensure(tag)
                    bucket["count"] += 1.0
                    bucket["identity_count"] += float(not row.stars_only)
                    bucket["assist_count"] += float(not row.identity_only and not row.stars_only)
                    bucket["top1"] += 1.0 if not row.stars_only and top_characters and top_characters[0] == target_character else 0.0
                    bucket["top3"] += 1.0 if not row.stars_only and target_character in top_characters else 0.0
                    bucket["auxiliary_count"] += float(not row.identity_only)
                    bucket["star"] += float(star_correct)
                    bucket["star_color"] += float(star_color_correct)
                    bucket["assist"] += float(assist_correct) if not row.stars_only else 0.0

    metrics = {
        tag: {
            "count": int(values["count"]),
            "retrieval_top1": values["top1"] / values["identity_count"] if values["identity_count"] else None,
            "retrieval_top3": values["top3"] / values["identity_count"] if values["identity_count"] else None,
            "star_accuracy": values["star"] / values["auxiliary_count"] if values["auxiliary_count"] else None,
            "star_color_accuracy": values["star_color"] / values["auxiliary_count"] if values["auxiliary_count"] else None,
            "assist_accuracy": values["assist"] / values["assist_count"] if values["assist_count"] else None,
        }
        for tag, values in counters.items()
        if values["count"] > 0
    }
    precision = empty_true_positive / empty_predicted if empty_predicted > 0 else 0.0
    recall = empty_true_positive / empty_true if empty_true > 0 else 0.0
    metrics["empty"] = {
        "count": int(empty_total),
        "accuracy": empty_correct / empty_total if empty_total > 0 else 0.0,
        "precision": precision,
        "recall": recall,
    }
    metrics["gallery_sample_count"] = prototype_counts
    return metrics


def evaluate_retrieval_against_canonical(
    *,
    model: Any,
    config: TrainConfig,
    query_loader: Any,
    device: Any,
    canonical_gallery: CanonicalGalleryTensorStore,
) -> dict[str, Any]:
    import torch

    records, gallery_embeddings, gallery_counts = embed_canonical_gallery_tensor_store(canonical_gallery, model, device)

    model.eval()
    counters: dict[str, dict[str, float]] = {}
    empty_total = 0.0
    empty_correct = 0.0
    empty_true = 0.0
    empty_predicted = 0.0
    empty_true_positive = 0.0
    query_identities: set[str] = set()

    def ensure(tag: str) -> dict[str, float]:
        if tag not in counters:
            counters[tag] = {
                "count": 0.0,
                "top1": 0.0,
                "top3": 0.0,
                "auxiliary_count": 0.0,
                "identity_count": 0.0,
                "assist_count": 0.0,
                "star": 0.0,
                "star_color": 0.0,
                "assist": 0.0,
            }
        return counters[tag]

    with torch.no_grad():
        for batch in query_loader:
            batch = move_batch_to_device(batch, device)
            outputs = model(batch["images"], None, batch["card_boxes"], batch["star_boxes"])
            similarities = outputs["embedding"] @ gallery_embeddings.T
            star_predictions, star_color_predictions = derive_star_predictions(outputs["star_state_logits"])
            assist_predictions = (outputs["assist_logits"].sigmoid() >= 0.5).long()
            empty_predictions = (outputs["empty_logits"].sigmoid() >= 0.5).long()

            for item_index, row in enumerate(batch["rows"]):
                row_is_empty = is_empty_row(row)
                predicted_empty = bool(int(empty_predictions[item_index].detach().cpu()))
                empty_total += 1.0
                empty_true += 1.0 if row_is_empty else 0.0
                empty_predicted += 1.0 if predicted_empty else 0.0
                empty_true_positive += 1.0 if row_is_empty and predicted_empty else 0.0
                empty_correct += 1.0 if row_is_empty == predicted_empty else 0.0
                if row_is_empty:
                    continue

                target_character = row.character_id
                query_identities.add(target_character)
                top_characters = [] if predicted_empty else top_unique_identities(similarities[item_index], records, limit=3)
                star_correct = 0
                star_color_correct = 0
                assist_correct = 0
                if not predicted_empty and not row.identity_only:
                    target_count, target_color = star_state_count_color(int(batch["star_state_indices"][item_index]))
                    star_correct = int(int(star_predictions[item_index].detach().cpu()) == target_count)
                    star_color_correct = int(int(star_color_predictions[item_index].detach().cpu()) == target_color)
                    assist_correct = int(int(assist_predictions[item_index].detach().cpu()) == int(bool(row.assist)))
                for tag in row_tags(row):
                    bucket = ensure(tag)
                    bucket["count"] += 1.0
                    bucket["identity_count"] += float(not row.stars_only)
                    bucket["assist_count"] += float(not row.identity_only and not row.stars_only)
                    bucket["top1"] += 1.0 if not row.stars_only and top_characters and top_characters[0] == target_character else 0.0
                    bucket["top3"] += 1.0 if not row.stars_only and target_character in top_characters else 0.0
                    bucket["auxiliary_count"] += float(not row.identity_only)
                    bucket["star"] += float(star_correct)
                    bucket["star_color"] += float(star_color_correct)
                    bucket["assist"] += float(assist_correct) if not row.stars_only else 0.0

    metrics = {
        tag: {
            "count": int(values["count"]),
            "retrieval_top1": values["top1"] / values["identity_count"] if values["identity_count"] else None,
            "retrieval_top3": values["top3"] / values["identity_count"] if values["identity_count"] else None,
            "star_accuracy": values["star"] / values["auxiliary_count"] if values["auxiliary_count"] else None,
            "star_color_accuracy": values["star_color"] / values["auxiliary_count"] if values["auxiliary_count"] else None,
            "assist_accuracy": values["assist"] / values["assist_count"] if values["assist_count"] else None,
        }
        for tag, values in counters.items()
        if values["count"] > 0
    }
    metrics["empty"] = {
        "count": int(empty_total),
        "accuracy": empty_correct / empty_total if empty_total > 0 else 0.0,
        "precision": (empty_true_positive / empty_predicted) if empty_predicted > 0 else 0.0,
        "recall": (empty_true_positive / empty_true) if empty_true > 0 else 0.0,
    }
    metrics["gallery_type"] = "canonical_image"
    metrics["gallery_source"] = canonical_gallery.source
    metrics["gallery_image_count"] = len(records)
    metrics["gallery_sample_count"] = gallery_counts
    canonical_identities = set(gallery_counts)
    metrics["gallery_query_identity_count"] = len(query_identities)
    metrics["gallery_covered_query_identity_count"] = len(query_identities & canonical_identities)
    metrics["gallery_missing_query_identity_count"] = len(query_identities - canonical_identities)
    return metrics


def derive_star_predictions(star_state_logits: Any) -> tuple[Any, Any]:
    """Star count and colour index per row; the unknown state (index 10)
    becomes count 0 and colour 2, matching star_state_count_color()."""
    state_predictions = star_state_logits.argmax(dim=1)
    unknown = state_predictions >= 10
    star_count = ((state_predictions % 5) + 1).masked_fill(unknown, 0)
    star_color = (state_predictions // 5).masked_fill(unknown, 2)
    return star_count, star_color


def star_state_count_color(state_index: int) -> tuple[int, int]:
    if state_index == 10:
        return 0, 2
    return (state_index % 5) + 1, state_index // 5


def star_state_label(state_index: int) -> str:
    if state_index == 10:
        return "unknown"
    color = "blue" if state_index >= 5 else "yellow"
    value = (state_index % 5) + 1
    return f"{color}_{value}"


def save_checkpoint(
    *,
    output_dir: Path,
    filename: str,
    model: Any,
    optimizer: Any,
    scheduler: Any,
    epoch: int,
    best_score: float,
    config: TrainConfig,
    identities: list[str],
) -> None:
    import torch

    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "best_score": best_score,
            "config": config.to_dict(),
            "identities": identities,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
        },
        output_dir / filename,
    )


def load_checkpoint(checkpoint_path: Path, device: Any) -> tuple[TrainConfig, list[str], dict[str, Any]]:
    import torch

    payload = torch.load(checkpoint_path, map_location=device)
    config = config_from_dict(payload["config"])
    return config, list(payload["identities"]), payload


def train_from_config(config: TrainConfig, device_name: str, dry_run: bool = False) -> None:
    import torch

    set_seed(config.trainer.seed)
    # Star-only fine-tuning: identity cannot change, so skip the frozen
    # branches in training and the retrieval evaluation every epoch.
    star_only = bool(config.trainer.train_only) and all(p.startswith("star_") for p in config.trainer.train_only)
    if star_only and config.trainer.selection != "star":
        raise ValueError("Star-only training (train_only = star modules) needs trainer.selection = 'star'")
    canonical_shards = [] if star_only else configured_canonical_gallery_source(config)
    use_canonical_gallery = bool(canonical_shards)
    train_loader, gallery_loader, val_loader, identities, _ = build_loaders(
        config,
        use_training_gallery=not use_canonical_gallery and not star_only,
    )
    if canonical_shards:
        canonical_gallery = load_canonical_gallery_webdataset_tensor_store(canonical_shards, config)
    else:
        canonical_gallery = None
    device = torch.device(device_name if torch.cuda.is_available() or device_name == "cpu" else "cpu")
    model = build_model(config, len(identities)).to(device)
    if config.trainer.init_from:
        payload = torch.load(config.trainer.init_from, map_location=device, weights_only=False)
        if list(payload["identities"]) != identities:
            raise ValueError("trainer.init_from checkpoint was trained on a different identity list")
        current = model.state_dict()
        # Keep only tensors whose shape still matches, so a replaced star
        # encoder starts fresh while everything else is inherited.
        compatible = {k: v for k, v in payload["model_state"].items() if k in current and current[k].shape == v.shape}
        if payload["config"]["model"].get("star_classifier", "pixel") != config.model.star_classifier:
            # Heads trained on another encoder's features would only mislead
            # the new one; the whole star reader starts from scratch.
            reader = ("star_classifier_encoder.", "star_digit_head.", "star_color_head.")
            compatible = {k: v for k, v in compatible.items() if not k.startswith(reader)}
        model.load_state_dict(compatible, strict=False)
        print(f"init_from: loaded {len(compatible)}/{len(current)} tensors from {config.trainer.init_from}")
    model.frozen_modules = freeze_except(model, config.trainer.train_only)
    model.star_only = star_only
    capture_loaders = build_capture_validation_loaders(config, val_loader) if config.trainer.selection == "star" else {}
    optimizer, scheduler = build_optimizer(config, model)
    start_epoch = 0
    if config.trainer.resume_from:
        payload = torch.load(config.trainer.resume_from, map_location=device)
        model.load_state_dict(payload["model_state"], strict=True)
        if "optimizer_state" in payload:
            optimizer.load_state_dict(payload["optimizer_state"])
        if "scheduler_state" in payload:
            scheduler.load_state_dict(payload["scheduler_state"])
        start_epoch = int(payload.get("epoch", -1)) + 1

    best_score = -1.0
    epochs_without_improvement = 0
    patience = config.trainer.patience
    output_dir = Path(config.trainer.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    epochs = start_epoch + 1 if dry_run else config.trainer.epochs
    for epoch in range(start_epoch, epochs):
        train_metrics = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            device=device,
            config=config,
        )
        if star_only:
            val_metrics = {}
        elif canonical_gallery is not None:
            val_metrics = evaluate_retrieval_against_canonical(
                model=model,
                config=config,
                query_loader=val_loader,
                canonical_gallery=canonical_gallery,
                device=device,
            )
        else:
            if gallery_loader is None:
                raise ValueError("Manifest gallery loader is required when no canonical gallery is configured.")
            val_metrics = evaluate_retrieval(
                model=model,
                gallery_loader=gallery_loader,
                query_loader=val_loader,
                identities=identities,
                device=device,
            )
        # Retrieval saturates within a few epochs while the star head keeps
        # improving; selecting and early-stopping on retrieval alone strands the
        # star branch undertrained, so both accuracies drive the score.
        if config.trainer.selection == "identity":
            val_score = float(val_metrics["all"]["retrieval_top1"] or 0.0)
        elif config.trainer.selection == "star":
            val_metrics["star_stability"] = evaluate_star_stability(model=model, loader=val_loader, device=device)
            val_score = val_metrics["star_stability"]["accuracy"] - val_metrics["star_stability"]["flip_rate"]
            if capture_loaders:
                val_metrics["capture_validation"] = {
                    name: {"error": 1.0 - result["accuracy"], "count": result["count"]}
                    for name, result in (
                        (name, evaluate_star_stability(model=model, loader=loader, device=device))
                        for name, loader in capture_loaders.items()
                    )
                }
                errors = [item["error"] for item in val_metrics["capture_validation"].values()]
                val_score -= config.trainer.capture_val_weight * sum(errors) / len(errors)
        else:
            val_score = 0.5 * (
                float(val_metrics["all"]["retrieval_top1"] or 0.0) + float(val_metrics["all"]["star_accuracy"] or 0.0)
            )
        is_best = val_score >= best_score
        if is_best:
            best_score = val_score
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        scheduler.step()
        save_checkpoint(
            output_dir=output_dir,
            filename="last.pt",
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=epoch,
            best_score=best_score,
            config=config,
            identities=identities,
        )
        if is_best:
            save_checkpoint(
                output_dir=output_dir,
                filename="best.pt",
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                best_score=best_score,
                config=config,
                identities=identities,
            )
        with (output_dir / "metrics.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"epoch": epoch, "train": train_metrics, "val": val_metrics}) + "\n")
        print(json.dumps({"epoch": epoch, "train": train_metrics, "val": val_metrics, "best_score": best_score}, indent=2))
        if patience > 0 and epochs_without_improvement >= patience:
            print(f"Early stopping: no improvement for {patience} epochs.")
            break


def evaluate_star_stability(*, model: Any, loader: Any, device: Any, shift: float = 0.06) -> dict[str, float]:
    """Star accuracy on the located crop, and how often the read changes when
    that crop moves by plus or minus shift of the box size along x or y."""
    import torch

    from .model import compose_star_state_logits

    model.eval()
    correct = flips = views = count = skipped = 0
    with torch.no_grad():
        for batch in loader:
            batch = move_batch_to_device(batch, device)
            mask = batch["auxiliary_mask"] & batch["non_empty_mask"]
            if not bool(mask.any().item()):
                continue
            images = batch["images"][mask]
            box = model.locate_star(images)
            state_logits = model.star_forward(images)[0]
            if state_logits.shape[1] != STAR_STATE_COUNT:
                # A 10-state reader has no "unknown" output, so transition and
                # unknown rows are outside its label space; report them apart.
                known = batch["star_known_mask"][mask]
                skipped += int((~known).sum())
                if not bool(known.any().item()):
                    continue
                mask = mask.clone()
                mask[mask.clone()] = known
                images, box, state_logits = images[known], box[known], state_logits[known]
            base = state_logits.argmax(1)
            correct += int((base == batch["star_state_indices"][mask]).sum())
            count += int(images.shape[0])
            for dx, dy in ((shift, 0.0), (-shift, 0.0), (0.0, shift), (0.0, -shift)):
                moved = box.clone()
                moved[:, 0] += dx * box[:, 2]
                moved[:, 1] += dy * box[:, 3]
                read = compose_star_state_logits(*model.classify_star(model.crop_star(images, moved))).argmax(1)
                flips += int((read != base).sum())
                views += int(images.shape[0])
    return {
        "accuracy": correct / max(1, count),
        "flip_rate": flips / max(1, views),
        "count": float(count),
        "excluded_unknown_count": float(skipped),
    }


def load_model_from_checkpoint(checkpoint_path: Path, device_name: str) -> tuple[Any, TrainConfig, list[str], Any]:
    import torch

    device = torch.device(device_name if torch.cuda.is_available() or device_name == "cpu" else "cpu")
    config, identities, payload = load_checkpoint(checkpoint_path, device)
    # Checkpoint state fully initializes the backbone; avoid an unnecessary
    # pretrained-weight download while constructing it for inference/export.
    config.model.pretrained = False
    model = build_model(config, len(identities)).to(device)
    model.load_state_dict(payload["model_state"], strict=True)
    model.eval()
    return model, config, identities, device


def export_gallery(
    checkpoint_path: Path,
    output_path: Path,
    device_name: str,
    canonical_shards: list[str] | None = None,
) -> None:
    from torch.utils.data import DataLoader
    import torch

    model, config, identities, device = load_model_from_checkpoint(checkpoint_path, device_name)
    effective_shards = canonical_shards or config.data.canonical_gallery_webdataset_shards
    if effective_shards:
        gallery = load_canonical_gallery_webdataset_tensor_store(effective_shards, config)
        records, embeddings, counts = embed_canonical_gallery_tensor_store(gallery, model, device)
        grouped: dict[str, list[Any]] = {}
        for record, embedding in zip(records, embeddings, strict=True):
            grouped.setdefault(record.identity_key, []).append(embedding)
        export_identities = sorted(grouped)
        prototypes = torch.stack(
            [torch.nn.functional.normalize(torch.stack(grouped[identity]).mean(dim=0), dim=0) for identity in export_identities]
        )
    else:
        rows, image_store, dataset_root = load_training_source(config)
        if image_store is None:
            raise ValueError("Portrait gallery export requires canonical or training WebDataset shards")
        ensure_empty_examples(rows)
        character_to_index = {character_id: index for index, character_id in enumerate(identities)}
        prepared = prepare_runtime_subsets(
            rows, train_subset=config.data.train_subset, val_subset=config.data.val_subset,
            test_subset=config.data.test_subset, gallery_subset=config.data.gallery_subset,
            gallery_count_per_identity=config.data.gallery_count_per_identity, seed=config.trainer.seed,
        )
        gallery_dataset = SyntheticCardDataset(
            rows=prepared["gallery"], dataset_root=dataset_root, character_to_index=character_to_index,
            image_size=config.data.image_size, image_store=image_store,
        )
        gallery_loader = DataLoader(
            gallery_dataset, batch_size=config.data.batch_size, shuffle=False,
            num_workers=config.data.num_workers, pin_memory=config.data.pin_memory, collate_fn=collate_samples,
        )
        prototypes, counts = compute_gallery_embeddings(model, gallery_loader, identities, device)
        export_identities = identities
    artifact = GalleryArtifact(
        model_name=config.model.model_name,
        embedding_dim=config.model.embedding_dim,
        prototype_strategy="mean_l2",
        prototypes=[
            GalleryPrototype(
                character_id=character_id,
                embedding=prototypes[index].detach().cpu().tolist(),
                sample_count=counts[character_id],
            )
            for index, character_id in enumerate(export_identities)
        ],
    )
    save_gallery_artifact(output_path, artifact)
    print(json.dumps({"output": str(output_path), "identity_count": len(export_identities)}, indent=2))


def evaluate_checkpoint(checkpoint_path: Path, subset: str, device_name: str, output_path: Path | None = None) -> None:
    from torch.utils.data import DataLoader

    model, config, identities, device = load_model_from_checkpoint(checkpoint_path, device_name)
    rows, image_store, dataset_root = load_training_source(config)
    ensure_empty_examples(rows)
    character_to_index = {character_id: index for index, character_id in enumerate(identities)}
    prepared = prepare_runtime_subsets(
        rows,
        train_subset=config.data.train_subset,
        val_subset=config.data.val_subset,
        test_subset=config.data.test_subset,
        gallery_subset=config.data.gallery_subset,
        gallery_count_per_identity=config.data.gallery_count_per_identity,
        seed=config.trainer.seed,
    )
    query_rows = prepared.get(subset)
    if not query_rows:
        raise ValueError(f"Subset not found or empty: {subset}")
    query_dataset = SyntheticCardDataset(
        rows=query_rows,
        dataset_root=dataset_root,
        character_to_index=character_to_index,
        image_size=config.data.image_size,
        image_store=image_store,
    )
    loader_kwargs = {
        "batch_size": config.data.batch_size,
        "shuffle": False,
        "num_workers": config.data.num_workers,
        "pin_memory": config.data.pin_memory,
        "collate_fn": collate_samples,
    }
    query_loader = DataLoader(query_dataset, **loader_kwargs)
    canonical_shards = configured_canonical_gallery_source(config)
    if canonical_shards:
        canonical_gallery = load_canonical_gallery_webdataset_tensor_store(canonical_shards, config)
        metrics = evaluate_retrieval_against_canonical(
            model=model,
            config=config,
            query_loader=query_loader,
            canonical_gallery=canonical_gallery,
            device=device,
        )
    else:
        gallery_rows = prepared["gallery"]
        if not gallery_rows:
            raise ValueError("Training data must yield a non-empty gallery subset when no canonical gallery is configured.")
        gallery_dataset = SyntheticCardDataset(
            rows=gallery_rows,
            dataset_root=dataset_root,
            character_to_index=character_to_index,
            image_size=config.data.image_size,
            image_store=image_store,
        )
        gallery_loader = DataLoader(gallery_dataset, **loader_kwargs)
        metrics = evaluate_retrieval(
            model=model,
            gallery_loader=gallery_loader,
            query_loader=query_loader,
            identities=identities,
            device=device,
        )
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


def dump_star_crops(config: TrainConfig, subset: str, output_dir: Path, limit: int) -> None:
    from PIL import Image
    import torch
    from torch.utils.data import DataLoader

    def crop_with_box(image_tensor: Any, star_box: Any) -> Any:
        height, width = int(image_tensor.shape[-2]), int(image_tensor.shape[-1])
        x0, y0, x1, y1 = (float(value) for value in star_box)
        margin_x = (x1 - x0) * config.model.star_box_expand_x
        margin_y = (y1 - y0) * config.model.star_box_expand_y
        left = min(width - 1, max(0, int(math.floor(x0 - margin_x))))
        top = min(height - 1, max(0, int(math.floor(y0 - margin_y))))
        right = max(left + 1, min(width, int(math.ceil(x1 + margin_x))))
        bottom = max(top + 1, min(height, int(math.ceil(y1 + margin_y))))
        return image_tensor[:, top:bottom, left:right]

    manifest_path = Path(config.data.manifest_path)
    dataset_root = manifest_path.parent
    rows = load_rows(manifest_path)
    identities = build_identity_index(rows)
    character_to_index = {character_id: index for index, character_id in enumerate(identities)}
    prepared = prepare_runtime_subsets(
        rows,
        train_subset=config.data.train_subset,
        val_subset=config.data.val_subset,
        test_subset=config.data.test_subset,
        gallery_subset=config.data.gallery_subset,
        gallery_count_per_identity=config.data.gallery_count_per_identity,
        seed=config.trainer.seed,
    )
    target_rows = prepared[subset]
    dataset = SyntheticCardDataset(
        rows=target_rows,
        dataset_root=dataset_root,
        character_to_index=character_to_index,
        image_size=config.data.image_size,
    )
    loader = DataLoader(
        dataset,
        batch_size=min(config.data.batch_size, max(1, limit)),
        shuffle=False,
        num_workers=config.data.num_workers,
        pin_memory=False,
        collate_fn=collate_samples,
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    saved = 0
    for batch in loader:
        images = batch["images"].cpu()
        star_boxes = batch["star_boxes"].cpu()
        for image_tensor, star_box, row in zip(images, star_boxes, batch["rows"]):
            if is_empty_row(row) or row.star_value is None or row.star_color is None:
                continue
            if not torch.isfinite(star_box).all():
                continue
            crop = crop_with_box(image_tensor, star_box.tolist())
            crop = (crop * std) + mean
            crop = crop.clamp(0.0, 1.0)
            rgb = (crop.permute(1, 2, 0).numpy() * 255.0).round().astype("uint8")
            path = output_dir / f"{saved:03d}_{row.character_id}_v{row.star_value}_{row.star_color}.png"
            Image.fromarray(rgb).save(path)
            saved += 1
            if saved >= limit:
                print(json.dumps({"output_dir": str(output_dir), "saved": saved, "subset": subset}, indent=2))
                return

    print(json.dumps({"output_dir": str(output_dir), "saved": saved, "subset": subset}, indent=2))
