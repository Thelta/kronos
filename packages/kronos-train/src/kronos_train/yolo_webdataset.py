from __future__ import annotations

import io
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from kronos_shared.webdataset_io import (
    ComponentLocation,
    MappedShardStore,
    build_index,
    image_component,
    json_component,
)


@dataclass(frozen=True)
class YoloArchiveSample:
    key: str
    split: str
    image: ComponentLocation
    label: ComponentLocation


def load_yolo_archive_samples(patterns: list[str]) -> tuple[list[YoloArchiveSample], tuple[Path, ...]]:
    index = build_index(patterns)
    store = MappedShardStore()
    samples: list[YoloArchiveSample] = []
    try:
        for sample in index.samples:
            metadata = json_component(sample, store)
            label = sample.components.get(".txt")
            if label is None:
                raise ValueError(f"WebDataset YOLO sample {sample.key!r} has no .txt label component")
            split = str(metadata.get("split") or metadata.get("subset") or "").strip().lower()
            if split not in {"train", "val"}:
                raise ValueError(
                    f"WebDataset YOLO sample {sample.key!r} has unsupported split {split!r}; expected train or val"
                )
            samples.append(
                YoloArchiveSample(
                    key=sample.key,
                    split=split,
                    image=image_component(sample),
                    label=label,
                )
            )
    finally:
        store.close()
    return samples, index.shard_paths


def parse_yolo_label_bytes(payload: bytes, *, sample_key: str) -> tuple[np.ndarray, np.ndarray]:
    classes: list[list[float]] = []
    boxes: list[list[float]] = []
    for line_number, raw_line in enumerate(payload.decode("utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 5:
            raise ValueError(
                f"WebDataset YOLO label {sample_key!r} line {line_number} must have 5 values, got {len(parts)}"
            )
        try:
            class_id, x, y, width, height = (float(value) for value in parts)
        except ValueError as exc:
            raise ValueError(
                f"WebDataset YOLO label {sample_key!r} line {line_number} contains a non-numeric value"
            ) from exc
        if class_id < 0 or not class_id.is_integer():
            raise ValueError(
                f"WebDataset YOLO label {sample_key!r} line {line_number} has invalid class id {class_id}"
            )
        if not all(0.0 <= value <= 1.0 for value in (x, y, width, height)):
            raise ValueError(
                f"WebDataset YOLO label {sample_key!r} line {line_number} has coordinates outside [0, 1]"
            )
        classes.append([class_id])
        boxes.append([x, y, width, height])
    return (
        np.asarray(classes, dtype=np.float32).reshape(-1, 1),
        np.asarray(boxes, dtype=np.float32).reshape(-1, 4),
    )


def _sample_identifier(sample: YoloArchiveSample) -> str:
    suffix = Path(sample.image.member_name).suffix.lower()
    return str(Path("webdataset") / f"{sample.key}{suffix}")


def _build_dataset_class():
    import cv2
    from ultralytics.data.dataset import YOLODataset

    class _WebDatasetYOLODataset(YOLODataset):
        def __init__(self, *, shard_paths: list[str], split: str, **kwargs: Any) -> None:
            all_samples, resolved_shards = load_yolo_archive_samples(shard_paths)
            self.webdataset_shards = resolved_shards
            self.webdataset_split = split
            selected = [sample for sample in all_samples if sample.split == split]
            if not selected:
                raise ValueError(f"WebDataset shards contain no {split!r} YOLO samples")
            self._mapped_shards = MappedShardStore()
            self._sample_by_identifier = {_sample_identifier(sample): sample for sample in selected}
            self._ordered_identifiers = sorted(self._sample_by_identifier)
            kwargs["cache"] = False
            super().__init__(img_path=[str(path) for path in resolved_shards], **kwargs)

        def get_img_files(self, img_path: str | list[str]) -> list[str]:
            identifiers = self._ordered_identifiers
            if self.fraction < 1:
                identifiers = identifiers[: round(len(identifiers) * self.fraction)]
                self._sample_by_identifier = {
                    identifier: self._sample_by_identifier[identifier] for identifier in identifiers
                }
            return list(identifiers)

        def get_labels(self) -> list[dict[str, Any]]:
            labels: list[dict[str, Any]] = []
            for identifier in self.im_files:
                sample = self._sample_by_identifier[identifier]
                image_bytes = self._mapped_shards.read(sample.image)
                with Image.open(io.BytesIO(image_bytes)) as image:
                    width, height = image.size
                classes, boxes = parse_yolo_label_bytes(
                    self._mapped_shards.read(sample.label), sample_key=sample.key
                )
                labels.append(
                    {
                        "im_file": identifier,
                        "shape": (height, width),
                        "cls": classes,
                        "bboxes": boxes,
                        "segments": [],
                        "keypoints": None,
                        "normalized": True,
                        "bbox_format": "xywh",
                    }
                )
            return labels

        def load_image(
            self, i: int, rect_mode: bool = True, resize_short: bool = False
        ) -> tuple[np.ndarray, tuple[int, int], tuple[int, int]]:
            image = self.ims[i]
            if image is not None:
                return image, self.im_hw0[i], self.im_hw[i]

            identifier = self.im_files[i]
            sample = self._sample_by_identifier[identifier]
            encoded = np.frombuffer(self._mapped_shards.read(sample.image), dtype=np.uint8)
            image = cv2.imdecode(encoded, self.cv2_flag)
            if image is None:
                raise ValueError(f"Unable to decode WebDataset image {sample.key!r}")
            h0, w0 = image.shape[:2]
            if rect_mode:
                if resize_short:
                    ratio = self.imgsz / min(h0, w0)
                    if ratio != 1:
                        width, height = (
                            (math.ceil(w0 * ratio), self.imgsz)
                            if h0 < w0
                            else (self.imgsz, math.ceil(h0 * ratio))
                        )
                        image = cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)
                else:
                    ratio = self.imgsz / max(h0, w0)
                    if ratio != 1:
                        width = min(math.ceil(w0 * ratio), self.imgsz)
                        height = min(math.ceil(h0 * ratio), self.imgsz)
                        image = cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)
            elif not (h0 == w0 == self.imgsz):
                image = cv2.resize(image, (self.imgsz, self.imgsz), interpolation=cv2.INTER_LINEAR)
            if image.ndim == 2:
                image = image[..., None]

            if self.augment:
                self.ims[i], self.im_hw0[i], self.im_hw[i] = image, (h0, w0), image.shape[:2]
                self.buffer.append(i)
                if 1 < len(self.buffer) >= self.max_buffer_length:
                    old_index = self.buffer.pop(0)
                    self.ims[old_index], self.im_hw0[old_index], self.im_hw[old_index] = None, None, None
            return image, (h0, w0), image.shape[:2]

        def __del__(self) -> None:
            try:
                self.close()
            except Exception:
                pass

        def close(self) -> None:
            self._mapped_shards.close()

    return _WebDatasetYOLODataset


WebDatasetYOLODataset = _build_dataset_class()
WebDatasetYOLODataset.__name__ = "WebDatasetYOLODataset"
WebDatasetYOLODataset.__qualname__ = "WebDatasetYOLODataset"


def webdataset_detection_trainer_class():
    from ultralytics.models.yolo.detect import DetectionTrainer
    from ultralytics.utils import colorstr
    from ultralytics.utils.torch_utils import unwrap_model

    class WebDatasetDetectionTrainer(DetectionTrainer):
        def build_dataset(self, img_path: str | list[str], mode: str = "train", batch: int | None = None):
            stride = max(int(unwrap_model(self.model).stride.max()), 32)
            shard_paths = list(img_path) if isinstance(img_path, list) else [str(img_path)]
            return WebDatasetYOLODataset(
                shard_paths=shard_paths,
                split="train" if mode == "train" else "val",
                imgsz=self.args.imgsz,
                batch_size=batch or 1,
                augment=mode == "train",
                hyp=self.args,
                rect=self.args.rect or mode == "val",
                single_cls=self.args.single_cls or False,
                stride=stride,
                pad=0.0 if mode == "train" else 0.5,
                prefix=colorstr(f"{mode}: "),
                task=self.args.task,
                classes=self.args.classes,
                data=self.data,
                fraction=self.args.fraction if mode == "train" else 1.0,
            )

    return WebDatasetDetectionTrainer
