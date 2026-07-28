from __future__ import annotations

import json
import math
import random
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .battle_cost_config import BattleCostTrainConfig, battle_cost_config_from_dict
from .battle_cost_data import BattleCostDataset, BattleCostRow, collate_battle_cost, load_battle_cost_rows
from .battle_cost_model import BATTLE_COST_CLASS_COUNT, build_battle_cost_model, class_id_for_value, value_for_class_id


def set_battle_cost_seed(seed: int) -> None:
    random.seed(seed)
    import numpy as np
    import torch
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_battle_cost_loaders(config: BattleCostTrainConfig) -> tuple[Any, Any, Any, Any]:
    from torch.utils.data import DataLoader

    print("battle-cost indexing WebDataset records...", flush=True)
    rows, store, _ = load_battle_cost_rows(
        config.data.webdataset_shards,
        image_width=config.data.image_width,
        image_height=config.data.image_height,
    )
    by_split: dict[str, list[BattleCostRow]] = defaultdict(list)
    for row in rows:
        by_split[row.split].append(row)
    required = ("train", "val", "test")
    if any(not by_split[name] for name in required):
        raise ValueError("Battle-cost dataset must have non-empty train, val, and test splits")
    print(
        "battle-cost records loaded "
        f"train={len(by_split['train'])} val={len(by_split['val'])} test={len(by_split['test'])}",
        flush=True,
    )
    kwargs = dict(batch_size=config.data.batch_size, num_workers=config.data.num_workers, pin_memory=config.data.pin_memory, collate_fn=collate_battle_cost)
    return (
        DataLoader(BattleCostDataset(by_split["train"], store, image_width=config.data.image_width, image_height=config.data.image_height), shuffle=True, **kwargs),
        DataLoader(BattleCostDataset(by_split["val"], store, image_width=config.data.image_width, image_height=config.data.image_height), shuffle=False, **kwargs),
        DataLoader(BattleCostDataset(by_split["test"], store, image_width=config.data.image_width, image_height=config.data.image_height), shuffle=False, **kwargs),
        store,
    )


def _device(name: str) -> Any:
    import torch
    return torch.device(name)


def _run_logits(model: Any, loader: Any, device: Any) -> tuple[Any, Any, list[BattleCostRow]]:
    import torch
    logits, targets, rows = [], [], []
    model.eval()
    with torch.inference_mode():
        for batch in loader:
            logits.append(model(batch["images"].to(device, non_blocking=True)).cpu())
            targets.append(batch["targets"])
            rows.extend(batch["rows"])
    return torch.cat(logits), torch.cat(targets), rows


def calibrate_temperature(logits: Any, targets: Any) -> float:
    """Fit one post-hoc temperature on the validation split only."""
    import torch
    import torch.nn.functional as F

    log_temperature = torch.zeros((), dtype=torch.float64, requires_grad=True)
    source_logits = logits.detach().to(torch.float64)
    source_targets = targets.detach()
    if not torch.isfinite(source_logits).all():
        raise ValueError("Cannot calibrate battle-cost temperature from non-finite logits")
    optimizer = torch.optim.LBFGS([log_temperature], lr=0.1, max_iter=50, line_search_fn="strong_wolfe")

    def closure() -> Any:
        optimizer.zero_grad()
        temperature = log_temperature.exp().clamp(0.05, 20.0)
        loss = F.cross_entropy(source_logits / temperature, source_targets)
        if not torch.isfinite(loss):
            raise ValueError("Battle-cost temperature calibration produced a non-finite loss")
        loss.backward()
        return loss

    optimizer.step(closure)
    result = float(log_temperature.detach().exp().clamp(0.05, 20.0))
    if not math.isfinite(result):
        raise ValueError("Battle-cost temperature calibration produced a non-finite temperature")
    return result


def _ece(probabilities: Any, targets: Any, bins: int = 15) -> float:
    import torch
    confidence, predictions = probabilities.max(dim=1)
    accuracy = predictions.eq(targets).float()
    value = torch.zeros((), dtype=torch.float64)
    for index in range(bins):
        lower, upper = index / bins, (index + 1) / bins
        mask = (confidence >= lower) & (confidence < upper if index + 1 < bins else confidence <= upper)
        if mask.any():
            value += mask.float().mean() * (accuracy[mask].mean() - confidence[mask].mean()).abs()
    return float(value)


def evaluate_battle_cost_logits(logits: Any, targets: Any, rows: list[BattleCostRow], *, temperature: float = 1.0) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F

    probabilities = torch.softmax(logits / temperature, dim=1)
    predictions = probabilities.argmax(dim=1)
    raw_values = predictions - 22
    target_values = targets - 22
    magnitude_predictions = raw_values.abs()
    magnitude_targets = target_values.abs()
    raw_accuracy = float(predictions.eq(targets).float().mean())
    sign_accuracy = float(((raw_values < 0) == (target_values < 0)).float().mean())
    magnitude_accuracy = float(magnitude_predictions.eq(magnitude_targets).float().mean())
    value_correct = predictions.eq(targets)
    confusion = torch.zeros((BATTLE_COST_CLASS_COUNT, BATTLE_COST_CLASS_COUNT), dtype=torch.int64)
    for actual, predicted in zip(targets.tolist(), predictions.tolist(), strict=True):
        confusion[actual, predicted] += 1
    per_value = {}
    slices: dict[str, Counter[str]] = defaultdict(Counter)
    for index, row in enumerate(rows):
        target, predicted = int(targets[index]), int(predictions[index])
        value = value_for_class_id(target)
        entry = per_value.setdefault(str(value), [0, 0])
        entry[0] += 1
        entry[1] += int(target == predicted)
        fields = {
            "animation_kind": row.metadata["animation"]["kind"],
            "resolution_profile": row.metadata["capture"]["resolution_profile"],
            "format": row.metadata["format"],
            "augmentation_severity": _augmentation_bin(row.metadata["augmentation"]),
        }
        roi = row.metadata.get("roi", {})
        if "scale_x" in roi and "scale_y" in roi:
            # Schema v2 models detector-crop error, not a separately jittered
            # foreground.  Keep the independently sampled axes visible in
            # metrics rather than conflating them as a foreground scale.
            fields["roi_profile"] = str(roi.get("profile", "unknown"))
            fields["roi_crop_scale_x"] = _numeric_bin(float(roi["scale_x"]))
            fields["roi_crop_scale_y"] = _numeric_bin(float(roi["scale_y"]))
        elif "foreground_scale" in row.metadata.get("capture", {}):
            # Accept older generated datasets whose scale jitter preceded the
            # schema-v2 detector-crop refactor.
            fields["foreground_scale"] = _numeric_bin(
                float(row.metadata["capture"]["foreground_scale"])
            )
        progress = row.metadata["animation"].get("progress")
        if progress is not None:
            fields["animation_progress"] = _numeric_bin(float(progress), width=0.2)
        for field, bucket in fields.items():
            slices[f"{field}:{bucket}"]["total"] += 1
            slices[f"{field}:{bucket}"]["correct"] += int(target == predicted)
    return {
        "sample_count": len(rows),
        "temperature": temperature,
        "raw_exact_accuracy": raw_accuracy,
        "magnitude_accuracy": magnitude_accuracy,
        "sign_accuracy": sign_accuracy,
        "nll": float(F.cross_entropy(logits / temperature, targets)),
        "ece": _ece(probabilities, targets),
        "confusion_matrix": confusion.tolist(),
        "per_value_accuracy": {key: correct / total for key, (total, correct) in sorted(per_value.items(), key=lambda item: int(item[0]))},
        "slices": {key: {"total": int(value["total"]), "accuracy": value["correct"] / value["total"]} for key, value in sorted(slices.items())},
        "focused_confusions": {str(value): {str(value_for_class_id(index)): int(count) for index, count in enumerate(confusion[class_id_for_value(value)].tolist()) if count} for value in (-9, -7, -4, -1, 1, 4, 7, 9)},
    }


def _numeric_bin(value: float, *, width: float = 0.05) -> str:
    return f"{math.floor(value / width) * width:.2f}-{(math.floor(value / width) + 1) * width:.2f}"


def _augmentation_bin(augmentation: dict[str, Any]) -> str:
    score = int(augmentation.get("blur_radius") is not None) + int(augmentation.get("down_up_ratio") is not None) + int(augmentation.get("noise_intensity") is not None) + int(int(augmentation.get("jpeg_quality", 100)) < 80)
    return f"severity_{score}"


def train_battle_cost_from_config(config: BattleCostTrainConfig, device_name: str, *, dry_run: bool = False) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F

    set_battle_cost_seed(config.trainer.seed)
    train_loader, val_loader, test_loader, store = build_battle_cost_loaders(config)
    device = _device(device_name)
    model = build_battle_cost_model(variant=config.model.variant, dropout=config.model.dropout).to(device)
    if dry_run:
        return {"train_samples": len(train_loader.dataset), "val_samples": len(val_loader.dataset), "test_samples": len(test_loader.dataset), "parameter_count": sum(item.numel() for item in model.parameters())}
    output_dir = Path(config.trainer.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.optimizer.lr, weight_decay=config.optimizer.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=config.trainer.mixed_precision == "fp16" and device.type == "cuda")
    best: tuple[float, float] = (-1.0, float("inf"))
    stale_epochs = 0
    global_step = 0
    checkpoint_path = output_dir / "best.pt"
    for epoch in range(config.trainer.epochs):
        import time
        started = time.perf_counter()
        model.train()
        total_loss = 0.0
        batch_count = 0
        for batch in train_loader:
            if epoch < config.optimizer.warmup_epochs:
                warmup_progress = (global_step + 1) / max(1, len(train_loader) * config.optimizer.warmup_epochs)
                for group in optimizer.param_groups:
                    group["lr"] = config.optimizer.lr * warmup_progress
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=scaler.is_enabled()):
                loss = F.cross_entropy(model(batch["images"].to(device, non_blocking=True)), batch["targets"].to(device, non_blocking=True))
            if not torch.isfinite(loss):
                raise RuntimeError(f"Battle-cost loss became non-finite at epoch {epoch + 1}, batch {batch_count + 1}")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer); scaler.update()
            total_loss += float(loss.detach())
            batch_count += 1
            global_step += 1
            if batch_count % 50 == 0:
                print(
                    f"battle-cost epoch={epoch + 1}/{config.trainer.epochs} "
                    f"batch={batch_count}/{len(train_loader)} "
                    f"train_loss={total_loss / batch_count:.5f} "
                    f"elapsed_s={time.perf_counter() - started:.1f}",
                    flush=True,
                )
        # one-epoch linear warmup then cosine decay, stepping once per epoch.
        if epoch >= config.optimizer.warmup_epochs:
            progress = (epoch - config.optimizer.warmup_epochs + 1) / max(1, config.trainer.epochs - config.optimizer.warmup_epochs)
            factor = config.optimizer.min_lr / config.optimizer.lr + (1 - config.optimizer.min_lr / config.optimizer.lr) * 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))
            for group in optimizer.param_groups:
                group["lr"] = config.optimizer.lr * factor
        val_logits, val_targets, val_rows = _run_logits(model, val_loader, device)
        if not torch.isfinite(val_logits).all():
            raise RuntimeError(f"Battle-cost validation logits became non-finite after epoch {epoch + 1}")
        val_metrics = evaluate_battle_cost_logits(val_logits, val_targets, val_rows)
        rank = (val_metrics["raw_exact_accuracy"], -val_metrics["nll"])
        improved = rank > best
        if rank > best:
            best = rank
            stale_epochs = 0
            torch.save({"model_state": model.state_dict(), "config": config.to_dict(), "epoch": epoch, "validation": val_metrics}, checkpoint_path)
        else:
            stale_epochs += 1
        print(
            f"battle-cost epoch={epoch + 1}/{config.trainer.epochs} "
            f"train_loss={total_loss / max(1, batch_count):.5f} "
            f"val_exact={val_metrics['raw_exact_accuracy']:.4f} "
            f"val_nll={val_metrics['nll']:.5f} lr={optimizer.param_groups[0]['lr']:.7f} "
            f"best={improved} elapsed_s={time.perf_counter() - started:.1f}",
            flush=True,
        )
        if config.trainer.patience and stale_epochs >= config.trainer.patience:
            print(
                f"battle-cost early_stop epoch={epoch + 1} "
                f"patience={config.trainer.patience}",
                flush=True,
            )
            break
    payload = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(payload["model_state"])
    val_logits, val_targets, val_rows = _run_logits(model, val_loader, device)
    temperature = calibrate_temperature(val_logits, val_targets)
    payload["temperature"] = temperature
    torch.save(payload, checkpoint_path)
    test_logits, test_targets, test_rows = _run_logits(model, test_loader, device)
    metrics = {"validation": evaluate_battle_cost_logits(val_logits, val_targets, val_rows, temperature=temperature), "test": evaluate_battle_cost_logits(test_logits, test_targets, test_rows, temperature=temperature), "temperature": temperature, "checkpoint": str(checkpoint_path.resolve())}
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    store.close()
    return metrics


def load_battle_cost_checkpoint(checkpoint_path: Path, device_name: str) -> tuple[Any, BattleCostTrainConfig, float, Any]:
    import torch
    payload = torch.load(checkpoint_path, map_location=device_name, weights_only=False)
    config = battle_cost_config_from_dict(payload["config"])
    model = build_battle_cost_model(variant=config.model.variant, dropout=config.model.dropout)
    model.load_state_dict(payload["model_state"])
    model.eval()
    temperature = float(payload.get("temperature", payload.get("validation", {}).get("temperature", 1.0)))
    return model.to(device_name), config, temperature, payload
