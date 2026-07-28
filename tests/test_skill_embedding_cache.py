from __future__ import annotations

import io
import json
import os
from pathlib import Path
import tarfile
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from kronos_analyzer.canonical_embedding_cache import (
    CACHE_SCHEMA_VERSION,
    _ArcFaceModelInspection,
    _build_exact_profile,
    _resolve_cache_batch_size,
    _resolve_model_batch_size,
    build_canonical_embedding_cache,
    load_canonical_embedding_cache,
)
from kronos_analyzer.cli import build_parser


def add_member(archive: tarfile.TarFile, name: str, payload: bytes) -> None:
    info = tarfile.TarInfo(name)
    info.size = len(payload)
    archive.addfile(info, io.BytesIO(payload))


def png_bytes() -> bytes:
    import cv2

    ok, encoded = cv2.imencode(".png", np.zeros((2, 2, 3), dtype=np.uint8))
    if not ok:
        raise RuntimeError("Unable to encode test PNG")
    return encoded.tobytes()


def write_fixture(root: Path, kind: str, payloads: list[dict]) -> tuple[Path, Path]:
    model_path = root / f"{kind}.onnx"
    model_path.write_bytes(b"onnx")
    shard_path = root / f"{kind}-canonical.tar"
    with tarfile.open(shard_path, "w") as archive:
        for index, payload in enumerate(payloads):
            key = f"nested/sample-{index:03d}"
            add_member(archive, f"{key}.png", png_bytes())
            add_member(archive, f"{key}.json", json.dumps(payload).encode())
    return model_path, shard_path


def inspection(kind: str, *, batch_dimension: object = 2, batch_size: int | None = 2) -> _ArcFaceModelInspection:
    metadata = {
        "model_kind": kind,
        "image_size": "2",
        "input_layout": "NCHW",
        "input_color": "RGB",
        "input_mean": "[0.0,0.0,0.0]",
        "input_std": "[1.0,1.0,1.0]",
    }
    if batch_size is not None:
        metadata["batch_size"] = str(batch_size)
    return _ArcFaceModelInspection(
        input_name="images",
        input_shape=(batch_dimension, 3, 2, 2),
        metadata=metadata,
    )


class FakeLayer:
    def __init__(self, kind: str, embedding_dim: int = 3) -> None:
        self.MODEL_KIND = kind
        self.binding = SimpleNamespace(model_sha256=f"{kind}-model-hash")
        self.session = SimpleNamespace(get_inputs=lambda: [SimpleNamespace(shape=(2, 3, 2, 2))])
        self.image_size = 2
        self.metadata = {
            "model_kind": kind,
            "image_size": "2",
            "batch_size": "2",
            "input_layout": "NCHW",
            "input_color": "RGB",
            "input_mean": "[0.0,0.0,0.0]",
            "input_std": "[1.0,1.0,1.0]",
        }
        self.input_mean = (0.0, 0.0, 0.0)
        self.input_std = (1.0, 1.0, 1.0)
        self.active_providers = ("CPUExecutionProvider",)
        self.embedding_dim = embedding_dim
        self.offset = 0

    def embed_batch(self, images):
        rows = []
        for index in range(len(images)):
            row = np.zeros(self.embedding_dim, dtype=np.float32)
            row[(self.offset + index) % self.embedding_dim] = 1.0
            rows.append(row)
        self.offset += len(images)
        return np.stack(rows)


class CanonicalEmbeddingCacheTests(unittest.TestCase):
    def test_dynamic_batch_resolution_and_exact_profile(self) -> None:
        self.assertEqual(_resolve_model_batch_size(("batch", 3, 224, 224), {"batch_size": "128"}), 128)
        self.assertEqual(_resolve_model_batch_size((1, 3, 224, 224), {"batch_size": "128"}), 1)
        self.assertEqual(_resolve_cache_batch_size(("batch", 3, 224, 224), {"batch_size": "128"}, "tensorrt"), 512)
        self.assertEqual(_resolve_cache_batch_size(("batch", 3, 224, 224), {"batch_size": "128"}, "cuda"), 128)
        profile = _build_exact_profile("images", 512, 224)
        self.assertEqual(profile.min_shapes, {"images": (512, 3, 224, 224)})

    def test_skill_cache_requires_and_preserves_both_ids(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            model, shard = write_fixture(
                root,
                "skill",
                [
                    {"skill_card_id": "Skill_A", "character_id": "Character_A", "render_mode": "full", "variant_index": 0},
                    {"skill_card_id": "Skill_A", "character_id": "Character_A", "render_mode": "bw", "variant_index": 1},
                    {"skill_card_id": "Skill_B", "character_id": "Character_B"},
                ],
            )
            output = root / "cache.duckdb"
            layer = FakeLayer("skill")
            with (
                patch("kronos_analyzer.canonical_embedding_cache._inspect_arcface_model", return_value=inspection("skill")),
                patch("kronos_analyzer.canonical_embedding_cache._create_arcface_layer", return_value=layer),
            ):
                metadata = build_canonical_embedding_cache(model, [str(shard)], output, preferred_provider="cpu")

            self.assertEqual(metadata.schema_version, CACHE_SCHEMA_VERSION)
            self.assertEqual(metadata.model_kind, "skill")
            self.assertEqual(metadata.source_shards, (str(shard.resolve()),))
            shard.rename(root / "moved.tar")
            index = load_canonical_embedding_cache(
                output,
                expected_model_sha256="skill-model-hash",
                expected_model_kind="skill",
            )
            self.assertEqual([record.skill_card_id for record in index.records], ["Skill_A", "Skill_A", "Skill_B"])
            self.assertEqual([record.character_id for record in index.records], ["Character_A", "Character_A", "Character_B"])
            self.assertEqual(index.records[0].member_name, "nested/sample-000.png")
            self.assertEqual(index.embeddings.shape, (3, 3))
            self.assertFalse(index.embeddings.flags.writeable)
            self.assertEqual(layer.offset, 4, "final one-row batch is padded to the fixed batch size")

    def test_portrait_cache_has_character_id_and_no_skill_id(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            model, shard = write_fixture(root, "character", [{"character_id": "Airi"}])
            output = root / "portrait.duckdb"
            with (
                patch("kronos_analyzer.canonical_embedding_cache._inspect_arcface_model", return_value=inspection("character")),
                patch("kronos_analyzer.canonical_embedding_cache._create_arcface_layer", return_value=FakeLayer("character")),
            ):
                build_canonical_embedding_cache(model, [str(shard)], output, preferred_provider="cpu")
            index = load_canonical_embedding_cache(
                output,
                expected_model_sha256="character-model-hash",
                expected_model_kind="character",
            )
            self.assertEqual(index.records[0].character_id, "Airi")
            self.assertIsNone(index.records[0].skill_card_id)

    def test_skill_cache_rejects_each_missing_identifier(self) -> None:
        for missing, payload in (
            ("skill_card_id", {"character_id": "Character_A"}),
            ("character_id", {"skill_card_id": "Skill_A"}),
        ):
            with self.subTest(missing=missing), tempfile.TemporaryDirectory() as temp_dir:
                root = Path(temp_dir)
                model, shard = write_fixture(root, "skill", [payload])
                with patch(
                    "kronos_analyzer.canonical_embedding_cache._inspect_arcface_model",
                    return_value=inspection("skill"),
                ):
                    with self.assertRaisesRegex(ValueError, missing):
                        build_canonical_embedding_cache(model, [str(shard)], root / "cache.duckdb", preferred_provider="cpu")

    def test_loader_rejects_wrong_model_kind_or_hash(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            model, shard = write_fixture(root, "character", [{"character_id": "Airi"}])
            output = root / "portrait.duckdb"
            with (
                patch("kronos_analyzer.canonical_embedding_cache._inspect_arcface_model", return_value=inspection("character")),
                patch("kronos_analyzer.canonical_embedding_cache._create_arcface_layer", return_value=FakeLayer("character")),
            ):
                build_canonical_embedding_cache(model, [str(shard)], output, preferred_provider="cpu")
            with self.assertRaisesRegex(ValueError, "Expected a skill"):
                load_canonical_embedding_cache(output, expected_model_sha256="character-model-hash", expected_model_kind="skill")
            with self.assertRaisesRegex(ValueError, "model mismatch"):
                load_canonical_embedding_cache(output, expected_model_sha256="wrong", expected_model_kind="character")

    def test_builder_rejects_shard_mutation_during_inference(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            model, shard = write_fixture(root, "character", [{"character_id": "Airi"}])
            layer = FakeLayer("character")
            original_embed = layer.embed_batch

            def mutating_embed(images):
                result = original_embed(images)
                stat = shard.stat()
                os.utime(shard, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
                return result

            layer.embed_batch = mutating_embed
            with (
                patch("kronos_analyzer.canonical_embedding_cache._inspect_arcface_model", return_value=inspection("character")),
                patch("kronos_analyzer.canonical_embedding_cache._create_arcface_layer", return_value=layer),
            ):
                with self.assertRaisesRegex(RuntimeError, "changed while cache was built"):
                    build_canonical_embedding_cache(model, [str(shard)], root / "cache.duckdb", preferred_provider="cpu")

    def test_cli_accepts_repeatable_shard_patterns(self) -> None:
        args = build_parser().parse_args(
            ["build-canonical-cache", "--model", "model.onnx", "--shards", "a-*.tar", "--shards", "b.tar"]
        )
        self.assertEqual(args.shards, ["a-*.tar", "b.tar"])
        self.assertEqual(args.handler.__name__, "handle_build_canonical_cache")


if __name__ == "__main__":
    unittest.main()
