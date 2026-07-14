from __future__ import annotations

import io
import json
import os
import pickle
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "packages" / "kronos-train" / "src"))

from kronos_train.yolo_config import YoloMergedDatasetConfig, YoloTrainConfig  # noqa: E402
from kronos_train.yolo_pipeline import prepare_yolo_dataset, train_yolo_from_config  # noqa: E402


def add_member(archive: tarfile.TarFile, name: str, payload: bytes) -> None:
    info = tarfile.TarInfo(name)
    info.size = len(payload)
    archive.addfile(info, io.BytesIO(payload))


def jpeg_bytes(color: tuple[int, int, int]) -> bytes:
    with io.BytesIO() as buffer:
        Image.new("RGB", (80, 48), color).save(buffer, format="JPEG", quality=90)
        return buffer.getvalue()


def write_detection_shard(path: Path, samples: list[tuple[str, str]]) -> None:
    with tarfile.open(path, "w") as archive:
        for index, (key, split) in enumerate(samples):
            add_member(archive, f"{key}.jpg", jpeg_bytes((20 + index * 20, 50, 80)))
            add_member(archive, f"{key}.txt", b"0 0.5 0.5 0.25 0.25\n")
            add_member(
                archive,
                f"{key}.json",
                json.dumps({"sample_key": key, "split": split, "mode": "detection"}).encode(),
            )


class YoloWebDatasetTests(unittest.TestCase):
    def test_prepare_writes_only_metadata_layout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            shard = root / "detection.tar"
            write_detection_shard(
                shard,
                [("synthetic/train_0", "train"), ("synthetic/train_1", "train"), ("synthetic/val_0", "val")],
            )
            config = YoloTrainConfig(
                dataset=YoloMergedDatasetConfig(
                    output_dir=str(root / "out"),
                    source_type="webdataset",
                    webdataset_shards=[str(shard)],
                )
            )

            summary = prepare_yolo_dataset(config)

            output_dir = Path(summary["dataset_dir"])
            self.assertEqual(summary["train_count"], 2)
            self.assertEqual(summary["val_count"], 1)
            self.assertEqual(summary["source_type"], "webdataset")
            self.assertTrue((output_dir / "data.yaml").is_file())
            self.assertTrue((output_dir / "dataset_manifest.json").is_file())
            self.assertFalse((output_dir / "images").exists())
            self.assertFalse((output_dir / "labels").exists())

    def test_dataset_decodes_labels_images_and_ultralytics_batch(self) -> None:
        from ultralytics.cfg import get_cfg
        from torch.utils.data import DataLoader

        from kronos_train.yolo_webdataset import WebDatasetYOLODataset

        with tempfile.TemporaryDirectory() as tmp_dir:
            shard = Path(tmp_dir) / "detection.tar"
            write_detection_shard(
                shard,
                [
                    ("synthetic/train_0", "train"),
                    ("synthetic/train_1", "train"),
                    ("synthetic/train_2", "train"),
                    ("synthetic/train_3", "train"),
                    ("synthetic/val_0", "val"),
                ],
            )
            args = get_cfg()
            args.mosaic = 1.0
            args.mixup = 0.0
            args.cutmix = 0.0
            dataset = WebDatasetYOLODataset(
                shard_paths=[str(shard)],
                split="train",
                imgsz=64,
                batch_size=2,
                augment=True,
                hyp=args,
                rect=False,
                single_cls=False,
                stride=32,
                pad=0.0,
                prefix="train: ",
                task="detect",
                classes=None,
                data={"names": {0: "portrait"}, "nc": 1, "channels": 3},
                fraction=1.0,
            )
            try:
                self.assertEqual(len(dataset), 4)
                sample = dataset[0]
                self.assertEqual(tuple(sample["img"].shape), (3, 64, 64))
                self.assertEqual(sample["cls"].shape[1], 1)
                self.assertGreaterEqual(sample["cls"].shape[0], 1)
                restored = pickle.loads(pickle.dumps(dataset))
                try:
                    self.assertEqual(tuple(restored[0]["img"].shape), (3, 64, 64))
                finally:
                    restored._mapped_shards.close()
                loader = DataLoader(dataset, batch_size=2, num_workers=0, collate_fn=dataset.collate_fn)
                batch = next(iter(loader))
                self.assertEqual(tuple(batch["img"].shape), (2, 3, 64, 64))
                self.assertEqual(batch["bboxes"].shape[1], 4)
                self.assertGreaterEqual(batch["bboxes"].shape[0], 2)
            finally:
                dataset._mapped_shards.close()

    def test_webdataset_mode_rejects_missing_validation_split(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            shard = Path(tmp_dir) / "detection.tar"
            write_detection_shard(shard, [("synthetic/train_0", "train")])
            config = YoloTrainConfig(
                dataset=YoloMergedDatasetConfig(
                    output_dir=str(Path(tmp_dir) / "out"),
                    source_type="webdataset",
                    webdataset_shards=[str(shard)],
                )
            )
            with self.assertRaisesRegex(ValueError, "at least one train sample and one val sample"):
                prepare_yolo_dataset(config)

    @unittest.skipUnless(
        os.environ.get("KRONOS_YOLO_WEIGHTS"),
        "set KRONOS_YOLO_WEIGHTS to run the one-epoch Ultralytics integration test",
    )
    def test_one_epoch_cpu_training_and_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            shard = root / "detection.tar"
            write_detection_shard(
                shard,
                [
                    ("synthetic/train_0", "train"),
                    ("synthetic/train_1", "train"),
                    ("synthetic/train_2", "train"),
                    ("synthetic/train_3", "train"),
                    ("synthetic/val_0", "val"),
                    ("synthetic/val_1", "val"),
                ],
            )
            config = YoloTrainConfig(
                dataset=YoloMergedDatasetConfig(
                    output_dir=str(root / "prepared"),
                    source_type="webdataset",
                    webdataset_shards=[str(shard)],
                )
            )
            config.trainer.weights = os.environ["KRONOS_YOLO_WEIGHTS"]
            config.trainer.epochs = 1
            config.trainer.imgsz = 64
            config.trainer.batch = 2
            config.trainer.device = "cpu"
            config.trainer.project = str(root / "runs")
            config.trainer.name = "smoke"
            config.trainer.plots = False
            config.trainer.verbose = False
            config.trainer.workers = 0

            result = train_yolo_from_config(config)

            self.assertIsNotNone(result)


if __name__ == "__main__":
    unittest.main()
