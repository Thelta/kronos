from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from kronos_shared.skill_state import NATIVE_SKILL_STATES, NATIVE_SKILL_STATE_COUNT, EMPTY_SKILL_STATE_INDEX, SKILL_STATE_CONTRACT_VERSION
from kronos_shared import GalleryArtifact, GalleryPrototype, SkillClassificationRow, save_gallery_artifact

from .skill_data import (
    BalancedIdentityModeSampler,
    SkillClassificationDataset,
    build_identity_index,
    collate_samples,
    ensure_empty_examples,
    native_label_coverage,
    filter_rows,
    is_empty_row,
    load_rows,
    load_webdataset_rows,
    prepare_runtime_subsets,
)
from .skill_model import build_skill_model
from .skill_training_config import SkillTrainConfig, skill_config_from_dict
from kronos_shared.webdataset_io import (
    MappedShardStore,
    WebDatasetImageStore,
    build_index,
    image_component,
    json_component,
)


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


def prepare_query_subsets(
    rows: list[Any],
    *,
    train_subset: str,
    val_subset: str,
    test_subset: str,
) -> dict[str, list[Any]]:
    return {
        "train_query": filter_rows(rows, "train_query") or filter_rows(rows, train_subset),
        "val_query": filter_rows(rows, "val_query") or filter_rows(rows, val_subset),
        "test_query": filter_rows(rows, "test_query") or filter_rows(rows, test_subset),
    }


def load_training_source(config: SkillTrainConfig) -> tuple[list[SkillClassificationRow], WebDatasetImageStore | None, Path]:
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


def build_loaders(config: SkillTrainConfig, *, use_training_gallery: bool = True) -> tuple[Any, Any | None, Any, list[str], Path]:
    from torch.utils.data import DataLoader

    rows, image_store, dataset_root = load_training_source(config)
    ensure_empty_examples(rows)
    identities = build_identity_index(rows)
    identity_to_index = {identity: index for index, identity in enumerate(identities)}
    gallery_rows: list[Any] = []
    if use_training_gallery:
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
    else:
        prepared = prepare_query_subsets(
            rows,
            train_subset=config.data.train_subset,
            val_subset=config.data.val_subset,
            test_subset=config.data.test_subset,
        )
    train_rows = prepared["train_query"]
    val_rows = prepared["val_query"]
    if not train_rows or not val_rows or (use_training_gallery and not gallery_rows):
        raise ValueError("Training data must yield non-empty train_query and val_query subsets, plus gallery when required.")

    common = {
        "dataset_root": dataset_root,
        "identity_to_index": identity_to_index,
        "image_size": config.data.image_size,
        "image_store": image_store,
    }
    print(json.dumps({"native_label_coverage": native_label_coverage(train_rows, require_complete=True)}))
    train_dataset = SkillClassificationDataset(rows=train_rows, augment=True, **common)
    val_dataset = SkillClassificationDataset(rows=val_rows, **common)
    gallery_dataset = SkillClassificationDataset(rows=gallery_rows, **common) if use_training_gallery else None

    loader_kwargs = {
        "batch_size": config.data.batch_size,
        "num_workers": config.data.num_workers,
        "pin_memory": config.data.pin_memory,
        "collate_fn": collate_samples,
        # Windows spawns workers, re-pickling the in-memory image store each
        # epoch unless they persist.
        "persistent_workers": config.data.num_workers > 0,
    }
    if config.data.train_sampler == "balanced_identity_mode":
        train_loader = DataLoader(
            train_dataset,
            shuffle=False,
            sampler=BalancedIdentityModeSampler(train_rows, seed=config.trainer.seed),
            **loader_kwargs,
        )
    else:
        train_loader = DataLoader(train_dataset, shuffle=True, **loader_kwargs)
    gallery_loader = DataLoader(gallery_dataset, shuffle=False, **loader_kwargs) if gallery_dataset is not None else None
    val_loader = DataLoader(val_dataset, shuffle=False, **loader_kwargs)
    return train_loader, gallery_loader, val_loader, identities, dataset_root


def build_optimizer(config: SkillTrainConfig, model: Any) -> tuple[Any, Any]:
    import torch

    optimizer = torch.optim.AdamW(
        model.parameters(),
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
    return {
        "images": batch["images"].to(device, non_blocking=True),
        "identity_indices": batch["identity_indices"].to(device, non_blocking=True),
        "empty_labels": batch["empty_labels"].to(device, non_blocking=True),
        "non_empty_mask": batch["non_empty_mask"].to(device, non_blocking=True),
        "card_boxes": batch["card_boxes"].to(device, non_blocking=True),
        **{key: batch[key].to(device, non_blocking=True) for key in ("state_labels", "copy_labels", "state_mask", "copy_mask")},
        "rows": batch["rows"],
    }


def compute_losses(config: SkillTrainConfig, outputs: dict[str, Any], batch: dict[str, Any]) -> tuple[Any, dict[str, float]]:
    import torch.nn.functional as F

    zero = sum(outputs[key].sum() * 0.0 for key in ("identity_logits", "state_logits", "copy_logits"))
    def masked_loss(key: str, targets: str, mask: Any, fn: Any) -> Any:
        return fn(outputs[key][mask], batch[targets][mask]) if bool(mask.any().item()) else zero
    identity_loss = masked_loss("identity_logits", "identity_indices", batch["non_empty_mask"], F.cross_entropy)
    state_loss = masked_loss("state_logits", "state_labels", batch["state_mask"], F.cross_entropy)
    copy_loss = masked_loss("copy_logits", "copy_labels", batch["copy_mask"], F.binary_cross_entropy_with_logits)
    total = config.losses.identity_weight * identity_loss + config.losses.state_weight * state_loss + config.losses.copy_weight * copy_loss
    return total, {name: float(value.detach().cpu()) for name, value in (("identity_loss", identity_loss), ("state_loss", state_loss), ("copy_loss", copy_loss))}


def train_one_epoch(*, model: Any, loader: Any, optimizer: Any, device: Any, config: SkillTrainConfig) -> dict[str, float]:
    import contextlib
    import torch

    model.train()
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

    totals = {"loss": 0.0, "identity_loss": 0.0, "state_loss": 0.0, "copy_loss": 0.0}
    total_items = 0
    for batch in loader:
        batch = move_batch_to_device(batch, device)
        safe_identity_indices = batch["identity_indices"].masked_fill(~batch["non_empty_mask"], 0)
        optimizer.zero_grad(set_to_none=True)
        with autocast_context():
            outputs = model(batch["images"], safe_identity_indices)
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
        totals["identity_loss"] += parts["identity_loss"] * batch_size
        totals["state_loss"] += parts["state_loss"] * batch_size
        totals["copy_loss"] += parts["copy_loss"] * batch_size

    return {key: value / total_items for key, value in totals.items()}


def compute_gallery_embeddings(model: Any, loader: Any, identities: list[str], device: Any) -> tuple[Any, dict[str, int]]:
    import torch

    model.eval()
    grouped: dict[str, list[Any]] = {identity: [] for identity in identities}
    counts: dict[str, int] = {identity: 0 for identity in identities}
    with torch.no_grad():
        for batch in loader:
            batch = move_batch_to_device(batch, device)
            outputs = model(batch["images"], None)
            embeddings = outputs["embedding"].detach().cpu()
            for row, embedding in zip(batch["rows"], embeddings):
                grouped[row.identity_key].append(embedding)
                counts[row.identity_key] += 1

    prototype_vectors = []
    for identity in identities:
        stacked = torch.stack(grouped[identity])
        prototype = torch.nn.functional.normalize(stacked.mean(dim=0), dim=0)
        prototype_vectors.append(prototype)
    return torch.stack(prototype_vectors).to(device), counts


@dataclass(frozen=True)
class CanonicalSkillRecord:
    identity_key: str
    skill_card_id: str
    character_id: str
    image_path: Path | str
    image_store: WebDatasetImageStore | None = field(default=None, compare=False, repr=False)


@dataclass(frozen=True)
class CanonicalGalleryTensorStore:
    records: list[CanonicalSkillRecord]
    tensor_batches: list[Any]
    counts: dict[str, int]
    source: str | None = None


def load_canonical_webdataset_records(patterns: list[str]) -> list[CanonicalSkillRecord]:
    index = build_index(patterns)
    mapped_shards = MappedShardStore()
    locations = {}
    payloads: list[tuple[str, str, str]] = []
    try:
        for sample in index.samples:
            payload = json_component(sample, mapped_shards)
            skill_card_id = payload.get("skill_card_id")
            character_id = payload.get("character_id")
            if not skill_card_id:
                raise ValueError(f"Canonical skill sample {sample.key!r} is missing skill_card_id")
            if not character_id:
                raise ValueError(f"Canonical skill sample {sample.key!r} is missing character_id")
            reference = f"__webdataset__/{sample.key}"
            locations[reference] = image_component(sample)
            payloads.append((str(skill_card_id), str(character_id), reference))
    except BaseException:
        mapped_shards.close()
        raise
    if not payloads:
        mapped_shards.close()
        raise ValueError("Canonical WebDataset shards have no usable skill records")
    image_store = WebDatasetImageStore(locations=locations, mapped_shards=mapped_shards)
    return [
        CanonicalSkillRecord(
            identity_key=skill_card_id,
            skill_card_id=skill_card_id,
            character_id=character_id,
            image_path=reference,
            image_store=image_store,
        )
        for skill_card_id, character_id, reference in payloads
    ]


def run_embedding_tensor_batch(batch_tensor: Any, model: Any, device: Any) -> Any:
    import torch

    stacked = batch_tensor.to(device, non_blocking=True)
    with torch.no_grad():
        outputs = model(stacked, None)
    return outputs["embedding"].detach()


def build_canonical_gallery_tensor_store(
    records: list[CanonicalSkillRecord],
    config: SkillTrainConfig,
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
    patterns: list[str], config: SkillTrainConfig
) -> CanonicalGalleryTensorStore:
    return build_canonical_gallery_tensor_store(
        load_canonical_webdataset_records(patterns),
        config,
        source=", ".join(patterns),
    )


def embed_canonical_gallery_tensor_store(
    gallery: CanonicalGalleryTensorStore,
    model: Any,
    device: Any,
) -> tuple[list[CanonicalSkillRecord], Any, dict[str, int]]:
    import torch

    model.eval()
    embedding_batches = [run_embedding_tensor_batch(batch_tensor, model, device) for batch_tensor in gallery.tensor_batches]
    return gallery.records, torch.cat(embedding_batches, dim=0), gallery.counts


def compute_canonical_gallery_embeddings(
    records: list[CanonicalSkillRecord],
    config: SkillTrainConfig,
    model: Any,
    device: Any,
) -> tuple[list[CanonicalSkillRecord], Any, dict[str, int]]:
    gallery = build_canonical_gallery_tensor_store(records, config)
    return embed_canonical_gallery_tensor_store(gallery, model, device)


def top_unique_identities(similarities: Any, records: list[CanonicalSkillRecord], limit: int = 3) -> list[str]:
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


def canonical_identity_scores(similarities: Any, records: list[CanonicalSkillRecord]) -> dict[str, float]:
    scores: dict[str, float] = {}
    for value, record in zip(similarities.detach().cpu().tolist(), records):
        value = float(value)
        current = scores.get(record.identity_key)
        if current is None or value > current:
            scores[record.identity_key] = value
    return scores


def prototype_identity_scores(similarities: Any, identities: list[str]) -> dict[str, float]:
    return {identity: float(value) for identity, value in zip(identities, similarities.detach().cpu().tolist())}


def row_tags(row: Any) -> list[str]:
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


class NativeSkillMetrics:
    def __init__(self) -> None:
        self.confusion = [[0] * NATIVE_SKILL_STATE_COUNT for _ in NATIVE_SKILL_STATES]
        self.copy_tp = self.copy_fp = self.copy_fn = self.copy_count = 0

    def update(self, outputs: dict[str, Any], rows: list[SkillClassificationRow]) -> None:
        from kronos_shared.skill_state import NATIVE_SKILL_STATES
        predictions = outputs["state_logits"].argmax(dim=1).detach().cpu().tolist()
        copy_predictions = (outputs["copy_logits"].sigmoid() >= 0.5).detach().cpu().tolist()
        for row, prediction, copy_prediction in zip(rows, predictions, copy_predictions, strict=True):
            if row.native_state is not None:
                self.confusion[NATIVE_SKILL_STATES.index(row.native_state)][prediction] += 1
            if not is_empty_row(row) and row.native_copy_state is not None:
                copy_prediction = bool(copy_prediction) and prediction != EMPTY_SKILL_STATE_INDEX
                self.copy_count += 1
                self.copy_tp += int(copy_prediction and row.native_copy_state)
                self.copy_fp += int(copy_prediction and not row.native_copy_state)
                self.copy_fn += int(not copy_prediction and row.native_copy_state)

    def result(self) -> dict[str, Any]:
        from kronos_shared.skill_state import NATIVE_SKILL_STATES
        def ratio(a: int, b: int) -> float:
            return a / b if b else 0.0
        per_class = {}
        for i, state in enumerate(NATIVE_SKILL_STATES):
            tp = self.confusion[i][i]
            precision = ratio(tp, sum(row[i] for row in self.confusion))
            recall = ratio(tp, sum(self.confusion[i]))
            per_class[state] = {"support": sum(self.confusion[i]), "precision": precision, "recall": recall, "f1": ratio(2 * precision * recall, precision + recall)}
        precision = ratio(self.copy_tp, self.copy_tp + self.copy_fp)
        recall = ratio(self.copy_tp, self.copy_tp + self.copy_fn)
        return {"native_state": {"states": list(NATIVE_SKILL_STATES), "confusion_matrix": self.confusion, "per_class": per_class}, "native_copy": {"count": self.copy_count, "precision": precision, "recall": recall, "f1": ratio(2 * precision * recall, precision + recall)}}


def evaluate_retrieval(*, model: Any, gallery_loader: Any, query_loader: Any, identities: list[str], device: Any) -> dict[str, Any]:
    import torch

    prototypes, prototype_counts = compute_gallery_embeddings(model, gallery_loader, identities, device)
    index_to_identity = {index: identity for index, identity in enumerate(identities)}

    model.eval()
    counters: dict[str, dict[str, float]] = {}
    native_metrics = NativeSkillMetrics()
    empty_total = 0.0
    empty_correct = 0.0
    empty_true = 0.0
    empty_predicted = 0.0
    empty_true_positive = 0.0

    def ensure(tag: str) -> dict[str, float]:
        if tag not in counters:
            counters[tag] = {"count": 0.0, "top1": 0.0, "top3": 0.0}
        return counters[tag]

    with torch.no_grad():
        for batch in query_loader:
            batch = move_batch_to_device(batch, device)
            outputs = model(batch["images"], None)
            similarities = outputs["embedding"] @ prototypes.T
            topk_indices = similarities.topk(k=min(3, len(identities)), dim=1).indices
            native_metrics.update(outputs, batch["rows"])
            empty_predictions = (outputs["state_logits"].argmax(dim=1) == EMPTY_SKILL_STATE_INDEX).long()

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

                top_identities = [] if predicted_empty else [index_to_identity[int(index)] for index in topk_indices[item_index]]
                for tag in row_tags(row):
                    bucket = ensure(tag)
                    bucket["count"] += 1.0
                    bucket["top1"] += 1.0 if top_identities and top_identities[0] == row.identity_key else 0.0
                    bucket["top3"] += 1.0 if row.identity_key in top_identities else 0.0

    metrics = {
        tag: {
            "count": int(values["count"]),
            "retrieval_top1": values["top1"] / values["count"],
            "retrieval_top3": values["top3"] / values["count"],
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
    metrics.update(native_metrics.result())
    metrics["gallery_sample_count"] = prototype_counts
    return metrics


def evaluate_retrieval_against_canonical(
    *,
    model: Any,
    config: SkillTrainConfig,
    query_loader: Any,
    device: Any,
    canonical_gallery: CanonicalGalleryTensorStore,
) -> dict[str, Any]:
    import torch

    records, gallery_embeddings, gallery_counts = embed_canonical_gallery_tensor_store(canonical_gallery, model, device)

    model.eval()
    counters: dict[str, dict[str, float]] = {}
    native_metrics = NativeSkillMetrics()
    empty_total = 0.0
    empty_correct = 0.0
    empty_true = 0.0
    empty_predicted = 0.0
    empty_true_positive = 0.0

    def ensure(tag: str) -> dict[str, float]:
        if tag not in counters:
            counters[tag] = {"count": 0.0, "top1": 0.0, "top3": 0.0}
        return counters[tag]

    with torch.no_grad():
        for batch in query_loader:
            batch = move_batch_to_device(batch, device)
            outputs = model(batch["images"], None)
            similarities = outputs["embedding"] @ gallery_embeddings.T
            native_metrics.update(outputs, batch["rows"])
            empty_predictions = (outputs["state_logits"].argmax(dim=1) == EMPTY_SKILL_STATE_INDEX).long()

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

                top_identities = [] if predicted_empty else top_unique_identities(similarities[item_index], records, limit=3)
                for tag in row_tags(row):
                    bucket = ensure(tag)
                    bucket["count"] += 1.0
                    bucket["top1"] += 1.0 if top_identities and top_identities[0] == row.identity_key else 0.0
                    bucket["top3"] += 1.0 if row.identity_key in top_identities else 0.0

    metrics = {
        tag: {
            "count": int(values["count"]),
            "retrieval_top1": values["top1"] / values["count"],
            "retrieval_top3": values["top3"] / values["count"],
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
    metrics.update(native_metrics.result())
    metrics["gallery_sample_count"] = gallery_counts
    return metrics


def summarize_confusion_analysis(
    *,
    gallery_type: str,
    subset: str,
    total_non_empty: int,
    top1_correct: int,
    nearest_competitor_counts: dict[str, int],
    pair_stats: dict[tuple[str, str], dict[str, float]],
    per_identity_stats: dict[str, dict[str, Any]],
    topn: int,
) -> dict[str, Any]:
    overall_competitors = [
        {"skill_card_id": identity, "count": count}
        for identity, count in sorted(nearest_competitor_counts.items(), key=lambda item: (-item[1], item[0]))[:topn]
    ]
    confusion_pairs = []
    for (true_identity, predicted_identity), stats in sorted(
        pair_stats.items(),
        key=lambda item: (-int(item[1]["count"]), item[0][0], item[0][1]),
    )[:topn]:
        confusion_pairs.append(
            {
                "true_skill_card_id": true_identity,
                "predicted_skill_card_id": predicted_identity,
                "count": int(stats["count"]),
                "mean_predicted_score": stats["predicted_score_sum"] / max(1.0, stats["count"]),
                "mean_true_score": stats["true_score_sum"] / max(1.0, stats["count"]),
                "mean_margin": stats["margin_sum"] / max(1.0, stats["count"]),
            }
        )

    identity_payload = []
    for identity, stats in sorted(per_identity_stats.items()):
        sample_count = int(stats["sample_count"])
        competitor_payload = []
        for competitor, competitor_stats in sorted(
            stats["competitors"].items(),
            key=lambda item: (-int(item[1]["count"]), item[0]),
        )[:topn]:
            competitor_payload.append(
                {
                    "skill_card_id": competitor,
                    "count": int(competitor_stats["count"]),
                    "rate": competitor_stats["count"] / max(1.0, stats["sample_count"]),
                    "mean_competitor_score": competitor_stats["competitor_score_sum"] / max(1.0, competitor_stats["count"]),
                    "mean_true_score": competitor_stats["true_score_sum"] / max(1.0, competitor_stats["count"]),
                    "mean_margin": competitor_stats["margin_sum"] / max(1.0, competitor_stats["count"]),
                }
            )
        identity_payload.append(
            {
                "skill_card_id": identity,
                "sample_count": sample_count,
                "top1_accuracy": stats["correct_top1"] / max(1.0, stats["sample_count"]),
                "mean_true_rank": stats["true_rank_sum"] / max(1.0, stats["sample_count"]),
                "closest_competitors": competitor_payload,
            }
        )

    return {
        "subset": subset,
        "gallery_type": gallery_type,
        "sample_count": total_non_empty,
        "top1_accuracy": top1_correct / max(1, total_non_empty),
        "overall_closest_competitors": overall_competitors,
        "confusion_pairs": confusion_pairs,
        "identities": identity_payload,
    }


def analyze_retrieval_confusions(
    *,
    model: Any,
    gallery_loader: Any,
    query_loader: Any,
    identities: list[str],
    device: Any,
    subset: str,
    topn: int,
) -> dict[str, Any]:
    prototypes, _ = compute_gallery_embeddings(model, gallery_loader, identities, device)
    model.eval()

    total_non_empty = 0
    top1_correct = 0
    nearest_competitor_counts: dict[str, int] = {}
    pair_stats: dict[tuple[str, str], dict[str, float]] = {}
    per_identity_stats: dict[str, dict[str, Any]] = {}

    import torch

    with torch.no_grad():
        for batch in query_loader:
            batch = move_batch_to_device(batch, device)
            outputs = model(batch["images"], None)
            similarity_batch = outputs["embedding"] @ prototypes.T
            empty_predictions = (outputs["state_logits"].argmax(dim=1) == EMPTY_SKILL_STATE_INDEX).long()

            for item_index, row in enumerate(batch["rows"]):
                if is_empty_row(row) or bool(int(empty_predictions[item_index].detach().cpu())):
                    continue
                scores = prototype_identity_scores(similarity_batch[item_index], identities)
                update_confusion_stats(
                    scores=scores,
                    true_identity=row.identity_key,
                    nearest_competitor_counts=nearest_competitor_counts,
                    pair_stats=pair_stats,
                    per_identity_stats=per_identity_stats,
                )
                total_non_empty += 1
                ordered = sorted(scores.items(), key=lambda item: item[1], reverse=True)
                if ordered and ordered[0][0] == row.identity_key:
                    top1_correct += 1

    return summarize_confusion_analysis(
        gallery_type="prototype",
        subset=subset,
        total_non_empty=total_non_empty,
        top1_correct=top1_correct,
        nearest_competitor_counts=nearest_competitor_counts,
        pair_stats=pair_stats,
        per_identity_stats=per_identity_stats,
        topn=topn,
    )


def analyze_retrieval_confusions_against_canonical(
    *,
    model: Any,
    config: SkillTrainConfig,
    query_loader: Any,
    device: Any,
    subset: str,
    topn: int,
    canonical_gallery: CanonicalGalleryTensorStore,
) -> dict[str, Any]:
    records, gallery_embeddings, _ = embed_canonical_gallery_tensor_store(canonical_gallery, model, device)
    model.eval()

    total_non_empty = 0
    top1_correct = 0
    nearest_competitor_counts: dict[str, int] = {}
    pair_stats: dict[tuple[str, str], dict[str, float]] = {}
    per_identity_stats: dict[str, dict[str, Any]] = {}

    import torch

    with torch.no_grad():
        for batch in query_loader:
            batch = move_batch_to_device(batch, device)
            outputs = model(batch["images"], None)
            similarity_batch = outputs["embedding"] @ gallery_embeddings.T
            empty_predictions = (outputs["state_logits"].argmax(dim=1) == EMPTY_SKILL_STATE_INDEX).long()

            for item_index, row in enumerate(batch["rows"]):
                if is_empty_row(row) or bool(int(empty_predictions[item_index].detach().cpu())):
                    continue
                scores = canonical_identity_scores(similarity_batch[item_index], records)
                update_confusion_stats(
                    scores=scores,
                    true_identity=row.identity_key,
                    nearest_competitor_counts=nearest_competitor_counts,
                    pair_stats=pair_stats,
                    per_identity_stats=per_identity_stats,
                )
                total_non_empty += 1
                ordered = sorted(scores.items(), key=lambda item: item[1], reverse=True)
                if ordered and ordered[0][0] == row.identity_key:
                    top1_correct += 1

    summary = summarize_confusion_analysis(
        gallery_type="canonical_image",
        subset=subset,
        total_non_empty=total_non_empty,
        top1_correct=top1_correct,
        nearest_competitor_counts=nearest_competitor_counts,
        pair_stats=pair_stats,
        per_identity_stats=per_identity_stats,
        topn=topn,
    )
    summary["gallery_source"] = canonical_gallery.source
    return summary


def update_confusion_stats(
    *,
    scores: dict[str, float],
    true_identity: str,
    nearest_competitor_counts: dict[str, int],
    pair_stats: dict[tuple[str, str], dict[str, float]],
    per_identity_stats: dict[str, dict[str, Any]],
) -> None:
    ordered = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    predicted_identity, predicted_score = ordered[0]
    true_score = float(scores[true_identity])
    true_rank = next(index for index, (identity, _) in enumerate(ordered, start=1) if identity == true_identity)
    competitor_identity, competitor_score = next(
        (identity, score) for identity, score in ordered if identity != true_identity
    )
    margin = float(competitor_score - true_score)

    nearest_competitor_counts[competitor_identity] = nearest_competitor_counts.get(competitor_identity, 0) + 1
    identity_stats = per_identity_stats.setdefault(
        true_identity,
        {"sample_count": 0.0, "correct_top1": 0.0, "true_rank_sum": 0.0, "competitors": {}},
    )
    identity_stats["sample_count"] += 1.0
    identity_stats["correct_top1"] += 1.0 if predicted_identity == true_identity else 0.0
    identity_stats["true_rank_sum"] += float(true_rank)
    competitor_stats = identity_stats["competitors"].setdefault(
        competitor_identity,
        {"count": 0.0, "competitor_score_sum": 0.0, "true_score_sum": 0.0, "margin_sum": 0.0},
    )
    competitor_stats["count"] += 1.0
    competitor_stats["competitor_score_sum"] += competitor_score
    competitor_stats["true_score_sum"] += true_score
    competitor_stats["margin_sum"] += margin

    if predicted_identity != true_identity:
        pair = pair_stats.setdefault(
            (true_identity, predicted_identity),
            {"count": 0.0, "predicted_score_sum": 0.0, "true_score_sum": 0.0, "margin_sum": 0.0},
        )
        pair["count"] += 1.0
        pair["predicted_score_sum"] += predicted_score
        pair["true_score_sum"] += true_score
        pair["margin_sum"] += float(predicted_score - true_score)


def save_checkpoint(
    *,
    output_dir: Path,
    filename: str,
    model: Any,
    optimizer: Any,
    scheduler: Any,
    epoch: int,
    best_top1: float,
    config: SkillTrainConfig,
    identities: list[str],
) -> None:
    import torch

    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "skill_state_contract_version": SKILL_STATE_CONTRACT_VERSION,
            "native_skill_states": list(NATIVE_SKILL_STATES),
            "epoch": epoch,
            "best_top1": best_top1,
            "config": config.to_dict(),
            "identities": identities,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
        },
        output_dir / filename,
    )


def load_checkpoint(checkpoint_path: Path, device: Any) -> tuple[SkillTrainConfig, list[str], dict[str, Any]]:
    import torch

    payload = torch.load(checkpoint_path, map_location=device)
    if payload.get("skill_state_contract_version") != SKILL_STATE_CONTRACT_VERSION or payload.get("native_skill_states") != list(NATIVE_SKILL_STATES):
        raise ValueError("Obsolete skill checkpoint. Retrain with native state/copy labels, re-export ONNX, and regenerate canonical caches and analysis artifacts.")
    config = skill_config_from_dict(payload["config"])
    return config, list(payload["identities"]), payload


def train_skill_from_config(config: SkillTrainConfig, device_name: str, dry_run: bool = False) -> None:
    import torch

    skill_config_from_dict(config.to_dict())
    set_seed(config.trainer.seed)
    canonical_shards = config.data.canonical_gallery_webdataset_shards
    use_canonical_gallery = bool(canonical_shards)
    train_loader, gallery_loader, val_loader, identities, _ = build_loaders(
        config,
        use_training_gallery=not use_canonical_gallery,
    )
    if canonical_shards:
        canonical_gallery = load_canonical_gallery_webdataset_tensor_store(canonical_shards, config)
    else:
        canonical_gallery = None
    device = torch.device(device_name if torch.cuda.is_available() or device_name == "cpu" else "cpu")
    model = build_skill_model(config, len(identities)).to(device)
    optimizer, scheduler = build_optimizer(config, model)
    start_epoch = 0
    if config.trainer.resume_from:
        _, _, payload = load_checkpoint(Path(config.trainer.resume_from), device)
        model.load_state_dict(payload["model_state"], strict=True)
        if "optimizer_state" in payload:
            optimizer.load_state_dict(payload["optimizer_state"])
        if "scheduler_state" in payload:
            scheduler.load_state_dict(payload["scheduler_state"])
        start_epoch = int(payload.get("epoch", -1)) + 1

    best_top1 = -1.0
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
        if canonical_gallery is not None:
            val_metrics = evaluate_retrieval_against_canonical(
                model=model,
                config=config,
                query_loader=val_loader,
                canonical_gallery=canonical_gallery,
                device=device,
            )
        else:
            if gallery_loader is None:
                raise ValueError("Manifest gallery loader is required when no canonical gallery manifest is configured.")
            val_metrics = evaluate_retrieval(
                model=model,
                gallery_loader=gallery_loader,
                query_loader=val_loader,
                identities=identities,
                device=device,
            )
        val_top1 = float(val_metrics["all"]["retrieval_top1"])
        is_best = val_top1 > best_top1
        if is_best:
            best_top1 = val_top1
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
            best_top1=best_top1,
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
                best_top1=best_top1,
                config=config,
                identities=identities,
            )
        with (output_dir / "metrics.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"epoch": epoch, "train": train_metrics, "val": val_metrics}) + "\n")
        print(json.dumps({"epoch": epoch, "train": train_metrics, "val": val_metrics, "best_top1": best_top1}, indent=2))
        if patience > 0 and epochs_without_improvement >= patience:
            print(f"Early stopping: no improvement for {patience} epochs.")
            break


def load_model_from_checkpoint(checkpoint_path: Path, device_name: str) -> tuple[Any, SkillTrainConfig, list[str], Any]:
    import torch

    device = torch.device(device_name if torch.cuda.is_available() or device_name == "cpu" else "cpu")
    config, identities, payload = load_checkpoint(checkpoint_path, device)
    # Checkpoint state fully initializes the backbone; avoid an unnecessary
    # pretrained-weight download while constructing it for inference/export.
    config.model.pretrained = False
    model = build_skill_model(config, len(identities)).to(device)
    try:
        model.load_state_dict(payload["model_state"], strict=True)
    except RuntimeError as exc:
        raise ValueError("Skill checkpoint heads do not match the native state/copy contract. Retrain and re-export the model and regenerate caches.") from exc
    model.eval()
    return model, config, identities, device


def export_skill_gallery(
    checkpoint_path: Path,
    output_path: Path,
    device_name: str,
    canonical_shards: list[str] | None = None,
) -> None:
    from torch.utils.data import DataLoader
    import torch

    model, config, identities, device = load_model_from_checkpoint(checkpoint_path, device_name)
    effective_shards = canonical_shards or config.data.canonical_gallery_webdataset_shards
    character_by_skill: dict[str, str] = {}
    if effective_shards:
        gallery = load_canonical_gallery_webdataset_tensor_store(effective_shards, config)
        records, embeddings, counts = embed_canonical_gallery_tensor_store(gallery, model, device)
        grouped: dict[str, list[Any]] = {}
        for record, embedding in zip(records, embeddings, strict=True):
            grouped.setdefault(record.skill_card_id, []).append(embedding)
            character_by_skill[record.skill_card_id] = record.character_id
        export_identities = sorted(grouped)
        prototypes = torch.stack(
            [torch.nn.functional.normalize(torch.stack(grouped[identity]).mean(dim=0), dim=0) for identity in export_identities]
        )
    else:
        rows, image_store, dataset_root = load_training_source(config)
        if image_store is None:
            raise ValueError("Skill gallery export requires canonical or training WebDataset shards")
        ensure_empty_examples(rows)
        identity_to_index = {identity: index for index, identity in enumerate(identities)}
        prepared = prepare_runtime_subsets(
            rows,
            train_subset=config.data.train_subset,
            val_subset=config.data.val_subset,
            test_subset=config.data.test_subset,
            gallery_subset=config.data.gallery_subset,
            gallery_count_per_identity=config.data.gallery_count_per_identity,
            seed=config.trainer.seed,
        )
        gallery_dataset = SkillClassificationDataset(
            rows=prepared["gallery"], dataset_root=dataset_root, identity_to_index=identity_to_index,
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
                character_id=character_by_skill.get(identity, identity),
                skill_card_id=identity,
                embedding=prototypes[index].detach().cpu().tolist(),
                sample_count=counts[identity],
            )
            for index, identity in enumerate(export_identities)
        ],
    )
    save_gallery_artifact(output_path, artifact)
    print(json.dumps({"output": str(output_path), "identity_count": len(export_identities)}, indent=2))


def evaluate_skill_checkpoint(
    checkpoint_path: Path,
    subset: str,
    device_name: str,
    output_path: Path | None = None,
    canonical_shards: list[str] | None = None,
) -> None:
    from torch.utils.data import DataLoader

    model, config, identities, device = load_model_from_checkpoint(checkpoint_path, device_name)
    rows, image_store, dataset_root = load_training_source(config)
    ensure_empty_examples(rows)
    identity_to_index = {identity: index for index, identity in enumerate(identities)}
    effective_shards = canonical_shards or config.data.canonical_gallery_webdataset_shards
    if effective_shards:
        prepared = prepare_query_subsets(
            rows,
            train_subset=config.data.train_subset,
            val_subset=config.data.val_subset,
            test_subset=config.data.test_subset,
        )
    else:
        prepared = prepare_runtime_subsets(
            rows,
            train_subset=config.data.train_subset,
            val_subset=config.data.val_subset,
            test_subset=config.data.test_subset,
            gallery_subset=config.data.gallery_subset,
            gallery_count_per_identity=config.data.gallery_count_per_identity,
            seed=config.trainer.seed,
        )
    query_dataset = SkillClassificationDataset(
        rows=prepared[subset],
        dataset_root=dataset_root,
        identity_to_index=identity_to_index,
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
    if effective_shards:
        canonical_gallery = load_canonical_gallery_webdataset_tensor_store(effective_shards, config)
        metrics = evaluate_retrieval_against_canonical(
            model=model,
            config=config,
            query_loader=query_loader,
            canonical_gallery=canonical_gallery,
            device=device,
        )
    else:
        gallery_dataset = SkillClassificationDataset(
            rows=prepared["gallery"],
            dataset_root=dataset_root,
            identity_to_index=identity_to_index,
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


def analyze_skill_confusions(
    checkpoint_path: Path,
    subset: str,
    device_name: str,
    output_path: Path | None = None,
    canonical_shards: list[str] | None = None,
    topn: int = 10,
) -> None:
    from torch.utils.data import DataLoader

    model, config, identities, device = load_model_from_checkpoint(checkpoint_path, device_name)
    rows, image_store, dataset_root = load_training_source(config)
    ensure_empty_examples(rows)
    identity_to_index = {identity: index for index, identity in enumerate(identities)}
    effective_shards = canonical_shards or config.data.canonical_gallery_webdataset_shards
    if effective_shards:
        prepared = prepare_query_subsets(
            rows,
            train_subset=config.data.train_subset,
            val_subset=config.data.val_subset,
            test_subset=config.data.test_subset,
        )
    else:
        prepared = prepare_runtime_subsets(
            rows,
            train_subset=config.data.train_subset,
            val_subset=config.data.val_subset,
            test_subset=config.data.test_subset,
            gallery_subset=config.data.gallery_subset,
            gallery_count_per_identity=config.data.gallery_count_per_identity,
            seed=config.trainer.seed,
        )
    query_dataset = SkillClassificationDataset(
        rows=prepared[subset],
        dataset_root=dataset_root,
        identity_to_index=identity_to_index,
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
    if effective_shards:
        canonical_gallery = load_canonical_gallery_webdataset_tensor_store(effective_shards, config)
        summary = analyze_retrieval_confusions_against_canonical(
            model=model,
            config=config,
            query_loader=query_loader,
            canonical_gallery=canonical_gallery,
            device=device,
            subset=subset,
            topn=topn,
        )
    else:
        gallery_dataset = SkillClassificationDataset(
            rows=prepared["gallery"],
            dataset_root=dataset_root,
            identity_to_index=identity_to_index,
            image_size=config.data.image_size,
            image_store=image_store,
        )
        gallery_loader = DataLoader(gallery_dataset, **loader_kwargs)
        summary = analyze_retrieval_confusions(
            model=model,
            gallery_loader=gallery_loader,
            query_loader=query_loader,
            identities=identities,
            device=device,
            subset=subset,
            topn=topn,
        )
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


def predict_skill_image(checkpoint_path: Path, image_path: Path, device_name: str, topk: int = 5) -> None:
    from PIL import Image
    import torch
    from torch.utils.data import DataLoader

    model, config, identities, device = load_model_from_checkpoint(checkpoint_path, device_name)
    manifest_path = Path(config.data.manifest_path)
    dataset_root = manifest_path.parent
    rows = load_rows(manifest_path)
    ensure_empty_examples(rows)
    identity_to_index = {identity: index for index, identity in enumerate(identities)}
    prepared = prepare_runtime_subsets(
        rows,
        train_subset=config.data.train_subset,
        val_subset=config.data.val_subset,
        test_subset=config.data.test_subset,
        gallery_subset=config.data.gallery_subset,
        gallery_count_per_identity=config.data.gallery_count_per_identity,
        seed=config.trainer.seed,
    )

    from .data import build_transforms

    image = Image.open(image_path).convert("RGB")
    transform = build_transforms(config.data.image_size)
    image_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(image_tensor, None)
        state_probabilities = outputs["state_logits"].softmax(dim=1)[0].tolist()
        from kronos_shared.skill_state import NATIVE_SKILL_STATES
        native_state = NATIVE_SKILL_STATES[int(outputs["state_logits"].argmax(dim=1).item())]
        empty_probability = state_probabilities[EMPTY_SKILL_STATE_INDEX]
        predicted_empty = native_state == "empty"
        copy_probability = float(outputs["copy_logits"].sigmoid().item())

    if predicted_empty:
        print(
            json.dumps(
                {
                    "image": str(image_path),
                    "predicted_character_id": "empty",
                    "predicted_empty": True,
                    "predicted_empty_probability": empty_probability,
                    "native_state": native_state, "state_probabilities": state_probabilities,
                    "copy_probability": copy_probability, "copy_flag": copy_probability >= 0.5 and not predicted_empty,
                    "top_matches": [],
                },
                indent=2,
            )
        )
        return

    gallery_dataset = SkillClassificationDataset(
        rows=prepared["gallery"],
        dataset_root=dataset_root,
        identity_to_index=identity_to_index,
        image_size=config.data.image_size,
    )
    gallery_loader = DataLoader(
        gallery_dataset,
        batch_size=config.data.batch_size,
        shuffle=False,
        num_workers=config.data.num_workers,
        pin_memory=config.data.pin_memory,
        collate_fn=collate_samples,
    )
    prototypes, _ = compute_gallery_embeddings(model, gallery_loader, identities, device)
    with torch.no_grad():
        similarities = (outputs["embedding"] @ prototypes.T).squeeze(0)
        k = max(1, min(int(topk), len(identities)))
        top_values, top_indices = similarities.topk(k=k)
    print(
        json.dumps(
            {
                "image": str(image_path),
                "predicted_character_id": identities[int(top_indices[0].item())],
                "predicted_empty": False,
                "predicted_empty_probability": empty_probability,
                    "native_state": native_state, "state_probabilities": state_probabilities,
                    "copy_probability": copy_probability, "copy_flag": copy_probability >= 0.5 and not predicted_empty,
                "top_matches": [
                    {
                        "character_id": identities[int(index.item())],
                        "similarity": float(value.item()),
                    }
                    for value, index in zip(top_values, top_indices)
                ],
            },
            indent=2,
        )
    )
