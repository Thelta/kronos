from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from kronos_analyzer.canonical_embedding_cache import (
    CanonicalEmbeddingCacheMetadata,
    CanonicalEmbeddingIndex,
    CanonicalEmbeddingRecord,
)
from kronos_analyzer.character_recognition import (
    CharacterRecognitionConfig,
    CharacterRecognizer,
)


class FakeCharacterLayer:
    MODEL_KIND = "character"

    def __init__(self, model_hash: str = "model-hash") -> None:
        self.binding = SimpleNamespace(model_sha256=model_hash)
        self.image_size = 2
        self.metadata = {"input_layout": "NCHW", "input_color": "RGB"}
        self.input_mean = (0.0, 0.0, 0.0)
        self.input_std = (1.0, 1.0, 1.0)


def make_index(model_hash: str = "model-hash") -> CanonicalEmbeddingIndex:
    records = (
        CanonicalEmbeddingRecord(0, "a0", "character", "Character_A", None, "canonical.tar", "a0.png", "full_color", 0),
        CanonicalEmbeddingRecord(1, "a1", "character", "Character_A", None, "canonical.tar", "a1.png", "bw", 1),
        CanonicalEmbeddingRecord(2, "b", "character", "Character_B", None, "canonical.tar", "b.png", "full_color", 0),
    )
    embeddings = np.asarray([[1.0, 0.0], [0.0, 1.0], [0.6, 0.8]], dtype=np.float32)
    embeddings.setflags(write=False)
    metadata = CanonicalEmbeddingCacheMetadata(
        schema_version=2,
        model_sha256=model_hash,
        canonical_source_sha256="source-hash",
        source_shards=("canonical.tar",),
        model_kind="character",
        image_size=2,
        input_layout="NCHW",
        input_color="RGB",
        input_mean=(0.0, 0.0, 0.0),
        input_std=(1.0, 1.0, 1.0),
        preprocessing_signature="signature",
        batch_size=2,
        active_providers=("CPUExecutionProvider",),
        embedding_dim=2,
        row_count=3,
        source_model_path="character.onnx",
        created_at="2026-06-21T00:00:00+00:00",
    )
    return CanonicalEmbeddingIndex(metadata=metadata, records=records, embeddings=embeddings)


class CharacterRecognitionTests(unittest.TestCase):
    def test_uses_best_canonical_variant_per_character(self) -> None:
        recognizer = CharacterRecognizer(FakeCharacterLayer(), make_index(), CharacterRecognitionConfig(top_k=2))

        result = recognizer.recognize_embedding([0.0, 1.0])

        self.assertEqual(result.character_id, "Character_A")
        self.assertAlmostEqual(result.similarity, 1.0)
        self.assertEqual([match.character_id for match in result.top_matches], ["Character_A", "Character_B"])
        self.assertEqual(result.top_matches[0].canonical_member_name, "a1.png")

    def test_rejects_model_mismatch(self) -> None:
        with self.assertRaisesRegex(ValueError, "model mismatch"):
            CharacterRecognizer(FakeCharacterLayer("other"), make_index())

    def test_from_cache_uses_character_kind_and_model_hash(self) -> None:
        layer = FakeCharacterLayer()
        with patch(
            "kronos_analyzer.character_recognition.load_canonical_embedding_cache",
            return_value=make_index(),
        ) as loader:
            recognizer = CharacterRecognizer.from_cache(layer, Path("cache.duckdb"))

        self.assertIsInstance(recognizer, CharacterRecognizer)
        loader.assert_called_once_with(
            Path("cache.duckdb"),
            expected_model_sha256="model-hash",
            expected_model_kind="character",
        )


if __name__ == "__main__":
    unittest.main()
