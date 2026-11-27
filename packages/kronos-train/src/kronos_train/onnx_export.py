from __future__ import annotations

import json
import math
import shutil
import tempfile
from pathlib import Path
from typing import Any, Literal


ModelKind = Literal["character", "skill", "yolo", "battle_cost"]


def _require_onnx_path(path: Path) -> Path:
    if path.suffix.lower() != ".onnx":
        raise ValueError(f"ONNX output path must end in .onnx: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _roi_slices(roi: tuple[float, float, float, float], image_size: int) -> tuple[slice, slice]:
    x0, y0, x1, y1 = roi
    left = max(0, min(image_size - 1, math.floor(x0 * image_size)))
    top = max(0, min(image_size - 1, math.floor(y0 * image_size)))
    right = max(left + 1, min(image_size, math.ceil(x1 * image_size)))
    bottom = max(top + 1, min(image_size, math.ceil(y1 * image_size)))
    return slice(top, bottom), slice(left, right)


def _character_export_wrapper(model: Any, image_size: int) -> Any:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    assist_y, assist_x = _roi_slices(model.assist_roi, image_size)

    class CharacterExportWrapper(nn.Module):
        """Inference graph without training-only boxes or Python crop loops."""

        def __init__(self) -> None:
            super().__init__()
            self.model = model

        def forward(self, images: Any) -> tuple[Any, Any, Any, Any, Any]:
            feature_map = self.model.backbone.forward_features(images)
            if isinstance(feature_map, (list, tuple)):
                feature_map = feature_map[-1]
            pooled_features = self.model.backbone.forward_head(feature_map, pre_logits=True)
            if isinstance(pooled_features, (list, tuple)):
                pooled_features = pooled_features[-1]
            if pooled_features.ndim > 2:
                pooled_features = torch.flatten(pooled_features, 1)

            embedding = self.model.embedding_bn(self.model.embedding_layer(pooled_features))
            embedding = F.normalize(embedding, dim=1)
            identity_logits = self.model.arcface(embedding, None)

            # Star branch self-localizes: regress the badge box, grid_sample a
            # zoomed crop at input resolution, classify color and digit.
            star_state_logits, _ = self.model.star_forward(images)
            assist_images = F.interpolate(
                images[:, :, assist_y, assist_x],
                size=(self.model.roi_input_size, self.model.roi_input_size),
                mode="bilinear",
                align_corners=False,
            )
            assist_features = F.adaptive_avg_pool2d(
                self.model.assist_encoder(assist_images), output_size=1
            ).flatten(1)
            return (
                embedding,
                identity_logits,
                self.model.empty_head(pooled_features).squeeze(1),
                star_state_logits,
                self.model.assist_head(assist_features).squeeze(1),
            )

    return CharacterExportWrapper()


def _skill_export_wrapper(model: Any) -> Any:
    import torch.nn as nn

    class SkillExportWrapper(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = model

        def forward(self, images: Any) -> tuple[Any, Any, Any, Any]:
            outputs = self.model(images, None)
            return outputs["embedding"], outputs["identity_logits"], outputs["state_logits"], outputs["copy_logits"]

    return SkillExportWrapper()


def _add_metadata_and_validate(path: Path, metadata: dict[str, Any]) -> None:
    import onnx

    model = onnx.load(path)
    merged_metadata = {
        entry.key: entry.value
        for entry in model.metadata_props
    }
    merged_metadata.update(
        {
            key: (
                json.dumps(value, separators=(",", ":"))
                if not isinstance(value, str)
                else value
            )
            for key, value in metadata.items()
        }
    )
    del model.metadata_props[:]
    for key in sorted(merged_metadata):
        entry = model.metadata_props.add()
        entry.key = key
        entry.value = merged_metadata[key]
    onnx.checker.check_model(model)
    onnx.save(model, path)


def _normalize_class_names(raw_names: Any) -> list[str]:
    if isinstance(raw_names, dict):
        try:
            keys = sorted(raw_names, key=int)
        except (TypeError, ValueError):
            keys = sorted(raw_names, key=str)
        return [str(raw_names[key]) for key in keys]
    if isinstance(raw_names, (list, tuple)):
        return [str(name) for name in raw_names]
    raise ValueError(f"Ultralytics model did not expose usable class names: {raw_names!r}")


def _detect_arcface_checkpoint_kind(checkpoint_path: Path) -> Literal["character", "skill"] | None:
    """Identify Kronos ArcFace checkpoints without loading an Ultralytics model."""
    import torch

    try:
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    except Exception:
        # Ultralytics checkpoints contain model classes that the safe weights-only
        # loader intentionally rejects. Leave those for Ultralytics to validate.
        return None
    if not isinstance(payload, dict):
        return None
    config = payload.get("config")
    if not isinstance(config, dict):
        return None
    model_config = config.get("model")
    if not isinstance(model_config, dict):
        return None
    if "head_hidden_dim" in model_config:
        return "skill"
    if "star_roi" in model_config or "assist_roi" in model_config:
        return "character"
    return None


def _arcface_metadata(
    *,
    kind: Literal["character", "skill"],
    config: Any,
    identities: list[str],
    output_names: list[str],
    checkpoint_path: Path,
) -> dict[str, Any]:
    from kronos_shared.skill_state import NATIVE_SKILL_STATES, SKILL_STATE_CONTRACT_VERSION
    return {
        **({"skill_state_contract_version": SKILL_STATE_CONTRACT_VERSION, "native_skill_states": list(NATIVE_SKILL_STATES)} if kind == "skill" else {}),
        "model_kind": kind,
        "image_size": config.data.image_size,
        "batch_size": config.data.inference_batch_size,
        "input_layout": "NCHW",
        "input_color": "RGB",
        "input_mean": [0.485, 0.456, 0.406],
        "input_std": [0.229, 0.224, 0.225],
        "identities": identities,
        "output_names": output_names,
        "source_checkpoint": checkpoint_path.name,
    }


def export_arcface_onnx(
    *,
    kind: Literal["character", "skill"],
    checkpoint_path: Path,
    output_path: Path,
    device_name: str,
    opset: int,
    dynamic_batch: bool,
) -> dict[str, Any]:
    import torch

    if kind == "character":
        from .pipeline import load_model_from_checkpoint

        if opset < 16:
            raise ValueError(f"Character export uses grid_sample, which requires ONNX opset >= 16; got {opset}")
        model, config, identities, device = load_model_from_checkpoint(checkpoint_path, device_name)
        wrapper = _character_export_wrapper(model, config.data.image_size)
        output_names = [
            "embedding",
            "identity_logits",
            "empty_logits",
            "star_state_logits",
            "assist_logits",
        ]
    else:
        from .skill_pipeline import load_model_from_checkpoint

        model, config, identities, device = load_model_from_checkpoint(checkpoint_path, device_name)
        wrapper = _skill_export_wrapper(model)
        output_names = ["embedding", "identity_logits", "state_logits", "copy_logits"]

    output_path = _require_onnx_path(output_path)
    wrapper = wrapper.to(device).eval()
    sample = torch.zeros(1, 3, config.data.image_size, config.data.image_size, device=device)
    dynamic_axes = None
    if dynamic_batch:
        dynamic_axes = {"images": {0: "batch"}}
        dynamic_axes.update({name: {0: "batch"} for name in output_names})

    with torch.inference_mode():
        torch.onnx.export(
            wrapper,
            (sample,),
            output_path,
            input_names=["images"],
            output_names=output_names,
            dynamic_axes=dynamic_axes,
            opset_version=opset,
            do_constant_folding=True,
            dynamo=False,
        )

    metadata = _arcface_metadata(
        kind=kind,
        config=config,
        identities=identities,
        output_names=output_names,
        checkpoint_path=checkpoint_path,
    )
    _add_metadata_and_validate(output_path, metadata)
    return {
        "model_kind": kind,
        "output": str(output_path.resolve()),
        "image_size": config.data.image_size,
        "batch_size": config.data.inference_batch_size,
        "dynamic_batch": dynamic_batch,
        "opset": opset,
        "inputs": ["images"],
        "outputs": output_names,
        "identity_count": len(identities),
    }


def export_yolo_onnx(
    *,
    checkpoint_path: Path,
    output_path: Path,
    device_name: str,
    opset: int,
    dynamic_batch: bool,
    image_size: int | None,
    simplify: bool,
) -> dict[str, Any]:
    from ultralytics import YOLO

    output_path = _require_onnx_path(output_path)
    export_args: dict[str, Any] = {
        "format": "onnx",
        "opset": opset,
        "dynamic": dynamic_batch,
        "simplify": simplify,
        "device": device_name,
    }
    if image_size is not None:
        export_args["imgsz"] = image_size
    # Ultralytics writes beside its checkpoint. Export from a temporary copy so
    # choosing a separate --output never creates or overwrites a sibling file.
    with tempfile.TemporaryDirectory(prefix="kronos-onnx-") as temp_dir:
        temporary_checkpoint = Path(temp_dir) / checkpoint_path.name
        shutil.copy2(checkpoint_path, temporary_checkpoint)
        model = YOLO(temporary_checkpoint)
        generated_path = Path(model.export(**export_args))
        shutil.copy2(generated_path, output_path)

    class_names = _normalize_class_names(model.names)
    yolo_metadata: dict[str, Any] = {
        "model_kind": "yolo",
        "input_layout": "NCHW",
        "input_color": "RGB",
        "input_scale": 1.0 / 255.0,
        "output_format": "yolo26_end2end",
        "class_names": class_names,
        "source_checkpoint": checkpoint_path.name,
    }
    if image_size is not None:
        yolo_metadata["input_size"] = [image_size, image_size]
    _add_metadata_and_validate(
        output_path,
        yolo_metadata,
    )
    return {
        "model_kind": "yolo",
        "output": str(output_path.resolve()),
        "image_size": image_size,
        "dynamic_batch": dynamic_batch,
        "opset": opset,
        "simplified": simplify,
        "class_names": class_names,
        "output_format": "yolo26_end2end",
    }


def export_battle_cost_onnx(
    *,
    checkpoint_path: Path,
    output_path: Path,
    device_name: str,
    opset: int,
    dynamic_batch: bool,
) -> dict[str, Any]:
    import torch

    from .battle_cost_model import BATTLE_COST_CLASS_COUNT, BATTLE_COST_MAX_VALUE, BATTLE_COST_MIN_VALUE
    from .battle_cost_pipeline import load_battle_cost_checkpoint

    model, config, temperature, _ = load_battle_cost_checkpoint(checkpoint_path, device_name)
    output_path = _require_onnx_path(output_path)
    input_height, input_width = config.data.image_height, config.data.image_width
    dynamic_axes = {"images": {0: "batch"}, "logits": {0: "batch"}} if dynamic_batch else None
    with torch.inference_mode():
        torch.onnx.export(
            model.eval(),
            torch.zeros(1, 3, input_height, input_width, device=device_name),
            output_path,
            input_names=["images"], output_names=["logits"], dynamic_axes=dynamic_axes,
            opset_version=opset, do_constant_folding=True, dynamo=False,
        )
    metadata = {
        "model_kind": "battle_cost_direct",
        "input_layout": "NCHW",
        "input_color": "RGB",
        "input_size": [input_width, input_height],
        "input_scale": 1.0 / 255.0,
        "input_mean": [0.5, 0.5, 0.5],
        "input_std": [0.5, 0.5, 0.5],
        "class_count": BATTLE_COST_CLASS_COUNT,
        "value_min": BATTLE_COST_MIN_VALUE,
        "value_max": BATTLE_COST_MAX_VALUE,
        "temperature": temperature,
        "output_names": ["logits"],
        "source_checkpoint": checkpoint_path.name,
    }
    _add_metadata_and_validate(output_path, metadata)
    return {"model_kind": "battle_cost_direct", "output": str(output_path.resolve()), "input_size": [input_width, input_height], "class_count": BATTLE_COST_CLASS_COUNT, "temperature": temperature, "dynamic_batch": dynamic_batch, "opset": opset}


def export_onnx(
    *,
    kind: ModelKind,
    checkpoint_path: Path,
    output_path: Path,
    device_name: str = "cpu",
    opset: int = 17,
    dynamic_batch: bool = True,
    image_size: int | None = None,
    simplify: bool = False,
) -> dict[str, Any]:
    if kind not in ("character", "skill", "yolo", "battle_cost"):
        raise ValueError(f"Unsupported model kind: {kind}")
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    if opset < 13:
        raise ValueError(f"ONNX opset must be at least 13, got {opset}")
    detected_kind = _detect_arcface_checkpoint_kind(checkpoint_path)
    if detected_kind is not None and detected_kind != kind:
        raise ValueError(
            f"Checkpoint {checkpoint_path} is a {detected_kind} ArcFace checkpoint, "
            f"but --kind is {kind!r}. Use --kind {detected_kind}."
        )
    if kind == "yolo":
        return export_yolo_onnx(
            checkpoint_path=checkpoint_path,
            output_path=output_path,
            device_name=device_name,
            opset=opset,
            dynamic_batch=dynamic_batch,
            image_size=image_size,
            simplify=simplify,
        )
    if kind == "battle_cost":
        return export_battle_cost_onnx(
            checkpoint_path=checkpoint_path,
            output_path=output_path,
            device_name=device_name,
            opset=opset,
            dynamic_batch=dynamic_batch,
        )
    return export_arcface_onnx(
        kind=kind,
        checkpoint_path=checkpoint_path,
        output_path=output_path,
        device_name=device_name,
        opset=opset,
        dynamic_batch=dynamic_batch,
    )


def print_export_summary(summary: dict[str, Any]) -> None:
    print(json.dumps(summary, indent=2))
