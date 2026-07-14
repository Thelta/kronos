from __future__ import annotations

import io
import json
import pickle
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "packages" / "kronos-shared" / "src"))
sys.path.insert(0, str(ROOT / "packages" / "kronos-train" / "src"))

from kronos_train.data import load_webdataset_rows  # noqa: E402
from kronos_train.pipeline import load_canonical_webdataset_records  # noqa: E402
from kronos_train.skill_pipeline import load_canonical_webdataset_records as load_skill_canonical_webdataset_records  # noqa: E402
from kronos_shared.webdataset_io import (  # noqa: E402
    MappedShardStore,
    build_index,
    image_component,
    json_component,
    resolve_shards,
    shard_content_sha256,
)


def add_member(archive: tarfile.TarFile, name: str, payload: bytes) -> None:
    info = tarfile.TarInfo(name)
    info.size = len(payload)
    archive.addfile(info, io.BytesIO(payload))


def character_payload(identity: str, split: str, seed: int, *, empty: bool = False) -> dict:
    return {
        "image_path": "ignored.jpg",
        "split": split,
        "mode": "classification",
        "character_id": "empty" if empty else identity,
        "portrait_path": None,
        "attack_type": None,
        "role": None,
        "level": None,
        "star_value": None if empty else 3,
        "star_color": None if empty else "yellow",
        "assist": False,
        "seed": seed,
        "background_kind": "gradient",
        "card_box": [0, 0, 10, 10],
        "portrait_box": [0, 0, 8, 8],
        "empty": empty,
    }


class WebDatasetIOTests(unittest.TestCase):
    def test_ordered_shard_digest_depends_on_contents_and_order_not_directory(self) -> None:
        with tempfile.TemporaryDirectory() as first_dir, tempfile.TemporaryDirectory() as second_dir:
            first = Path(first_dir) / "a.tar"
            second = Path(second_dir) / "copy.tar"
            for path in (first, second):
                with tarfile.open(path, "w") as archive:
                    add_member(archive, "sample.json", b"{}")
            self.assertEqual(shard_content_sha256([first]), shard_content_sha256([second]))

    def test_index_reads_offsets_in_deterministic_shard_and_key_order(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            for shard_number, key in ((1, "nested/b"), (0, "nested/a")):
                with tarfile.open(root / f"cards-{shard_number:06d}.tar", "w") as archive:
                    add_member(archive, f"{key}.jpg", key.encode())
                    add_member(archive, f"{key}.json", json.dumps({"key": key}).encode())

            index = build_index([str(root / "cards-{000000..000001}.tar")])
            store = MappedShardStore()
            try:
                self.assertEqual([sample.key for sample in index.samples], ["nested/a", "nested/b"])
                self.assertEqual(store.read(image_component(index.samples[0])), b"nested/a")
                self.assertEqual(json_component(index.samples[1], store)["key"], "nested/b")
            finally:
                store.close()

    def test_mapped_store_reopens_after_pickle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            shard = Path(tmp_dir) / "sample.tar"
            with tarfile.open(shard, "w") as archive:
                add_member(archive, "sample.jpg", b"image-bytes")
                add_member(archive, "sample.json", b"{}")
            location = image_component(build_index([str(shard)]).samples[0])
            store = MappedShardStore()
            self.assertEqual(store.read(location), b"image-bytes")
            restored = pickle.loads(pickle.dumps(store))
            store.close()
            try:
                self.assertEqual(restored.read(location), b"image-bytes")
            finally:
                restored.close()

    def test_duplicate_keys_across_shards_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            paths = [Path(tmp_dir) / f"duplicate-{index}.tar" for index in range(2)]
            for path in paths:
                with tarfile.open(path, "w") as archive:
                    add_member(archive, "same.jpg", b"jpg")
                    add_member(archive, "same.json", b"{}")
            with self.assertRaisesRegex(ValueError, "Duplicate WebDataset sample key"):
                build_index([str(path) for path in paths])

    def test_compressed_tar_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            shard = Path(tmp_dir) / "sample.tar.gz"
            with tarfile.open(shard, "w:gz") as archive:
                add_member(archive, "sample.jpg", b"jpg")
            with self.assertRaisesRegex(ValueError, "uncompressed .tar"):
                resolve_shards([str(shard)])

    def test_classification_requires_json_and_exactly_one_image(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            shard = Path(tmp_dir) / "bad.tar"
            with tarfile.open(shard, "w") as archive:
                add_member(archive, "sample.jpg", b"jpg")
            with self.assertRaisesRegex(ValueError, "no .json metadata"):
                load_webdataset_rows([str(shard)])

    def test_classification_rows_use_archive_image_reference(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            shard = Path(tmp_dir) / "cards.tar"
            payload = character_payload("1001", "train", 1)
            with tarfile.open(shard, "w") as archive:
                add_member(archive, "nested/sample.jpg", b"jpg")
                add_member(archive, "nested/sample.json", json.dumps(payload).encode())

            rows, image_store, dataset_root = load_webdataset_rows([str(shard)])
            try:
                self.assertEqual(rows[0].character_id, "1001")
                self.assertEqual(rows[0].subset, "train")
                self.assertEqual(image_store.open(rows[0].image_path).read(), b"jpg")
                self.assertEqual(dataset_root, Path(tmp_dir))
            finally:
                image_store.close()

    def test_skill_canonical_records_load_from_sparse_archive_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            shard = Path(tmp_dir) / "canonical.tar"
            with tarfile.open(shard, "w") as archive:
                add_member(archive, "skill/sample.png", b"png")
                add_member(
                    archive,
                    "skill/sample.json",
                    json.dumps({"skill_card_id": "Skill_A", "character_id": "Character_A"}).encode(),
                )
            records = load_skill_canonical_webdataset_records([str(shard)])
            try:
                self.assertEqual(records[0].identity_key, "Skill_A")
                self.assertEqual(records[0].skill_card_id, "Skill_A")
                self.assertEqual(records[0].character_id, "Character_A")
                self.assertEqual(records[0].image_store.open(str(records[0].image_path)).read(), b"png")
            finally:
                records[0].image_store.close()

    def test_portrait_canonical_records_load_from_sparse_archive_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            shard = Path(tmp_dir) / "canonical.tar"
            with tarfile.open(shard, "w") as archive:
                add_member(archive, "portrait/sample.png", b"png")
                add_member(
                    archive,
                    "portrait/sample.json",
                    json.dumps({"character_id": "Airi"}).encode(),
                )
            records = load_canonical_webdataset_records([str(shard)])
            try:
                self.assertEqual(records[0].identity_key, "Airi")
                self.assertEqual(records[0].image_store.open(str(records[0].image_path)).read(), b"png")
            finally:
                records[0].image_store.close()


if __name__ == "__main__":
    unittest.main()
