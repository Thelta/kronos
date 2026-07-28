from __future__ import annotations

from dataclasses import replace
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
from kronos_analyzer.skill_recognition import (
    SkillRecognitionConfig,
    SkillRecognizer,
)


class FakeSkillLayer:
    MODEL_KIND = "skill"

    def __init__(self, embeddings: np.ndarray | None = None, model_hash: str = "model-hash") -> None:
        self.binding = SimpleNamespace(model_sha256=model_hash)
        self.image_size = 2
        self.metadata = {"input_layout": "NCHW", "input_color": "RGB"}
        self.input_mean = (0.0, 0.0, 0.0)
        self.input_std = (1.0, 1.0, 1.0)
        self._embeddings = embeddings

    def embed(self, image):
        if self._embeddings is None:
            raise AssertionError("No fake embedding configured")
        return self._embeddings[0]

    def embed_batch(self, images):
        if self._embeddings is None:
            raise AssertionError("No fake embeddings configured")
        return self._embeddings[: len(images)]


def make_index(model_hash: str = "model-hash") -> CanonicalEmbeddingIndex:
    records = (
        CanonicalEmbeddingRecord(0, "a0", "skill", "Character_A", "Skill_A", "canonical.tar", "a0.png", "full_color", 0),
        CanonicalEmbeddingRecord(1, "a1", "skill", "Character_A", "Skill_A", "canonical.tar", "a1.png", "bw", 1),
        CanonicalEmbeddingRecord(2, "b", "skill", "Character_B", "Skill_B", "canonical.tar", "b.png", "full_color", 0),
        CanonicalEmbeddingRecord(3, "c", "skill", "Character_C", "Skill_C", "canonical.tar", "c.png", "full_color", 0),
    )
    embeddings = np.asarray(
        [
            [1.0, 0.0, 0.0],
            [0.8, 0.6, 0.0],
            [0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    embeddings.setflags(write=False)
    metadata = CanonicalEmbeddingCacheMetadata(
        schema_version=2,
        model_sha256=model_hash,
        canonical_source_sha256="source-hash",
        source_shards=("canonical.tar",),
        model_kind="skill",
        image_size=2,
        input_layout="NCHW",
        input_color="RGB",
        input_mean=(0.0, 0.0, 0.0),
        input_std=(1.0, 1.0, 1.0),
        preprocessing_signature="signature",
        batch_size=2,
        active_providers=("CPUExecutionProvider",),
        embedding_dim=3,
        row_count=4,
        source_model_path="skill.onnx",
        created_at="2026-06-21T00:00:00+00:00",
    )
    return CanonicalEmbeddingIndex(metadata=metadata, records=records, embeddings=embeddings)


class SkillRecognitionTests(unittest.TestCase):
    def test_recognizes_best_unique_identity_and_returns_canonical_match(self) -> None:
        recognizer = SkillRecognizer(
            FakeSkillLayer(),
            make_index(),
            SkillRecognitionConfig(top_k=3),
        )

        result = recognizer.recognize_embedding([0.8, 0.6, 0.0])

        self.assertTrue(result.matched)
        self.assertEqual(result.skill_card_id, "Skill_A")
        self.assertEqual(result.character_id, "Character_A")
        self.assertAlmostEqual(result.similarity, 1.0, places=6)
        self.assertEqual(result.top_matches[0].canonical_ordinal, 1)
        self.assertEqual(
            [match.skill_card_id for match in result.top_matches],
            ["Skill_A", "Skill_B", "Skill_C"],
        )
        self.assertEqual(len({match.skill_card_id for match in result.top_matches}), 3)

    def test_recognize_uses_layer_embedding_and_batch_path(self) -> None:
        queries = np.asarray([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
        recognizer = SkillRecognizer(
            FakeSkillLayer(queries),
            make_index(),
            SkillRecognitionConfig(top_k=2),
        )

        single = recognizer.recognize(np.zeros((2, 2, 3), dtype=np.uint8))
        batch = recognizer.recognize_batch(
            [
                np.zeros((2, 2, 3), dtype=np.uint8),
                np.zeros((2, 2, 3), dtype=np.uint8),
            ]
        )

        self.assertEqual(single.skill_card_id, "Skill_A")
        self.assertEqual([result.skill_card_id for result in batch], ["Skill_A", "Skill_B"])

    def test_minimum_similarity_abstains_but_keeps_diagnostics(self) -> None:
        recognizer = SkillRecognizer(
            FakeSkillLayer(),
            make_index(),
            SkillRecognitionConfig(top_k=2, minimum_similarity=0.9),
        )

        result = recognizer.recognize_embedding([0.0, 0.0, 1.0])

        self.assertFalse(result.matched)
        self.assertIsNone(result.skill_card_id)
        self.assertIsNone(result.character_id)
        self.assertEqual(result.similarity, 0.0)
        self.assertEqual(len(result.top_matches), 2)

    def test_external_embeddings_are_normalized_before_matching(self) -> None:
        recognizer = SkillRecognizer(FakeSkillLayer(), make_index())

        result = recognizer.recognize_embedding([10.0, 0.0, 0.0])

        self.assertEqual(result.skill_card_id, "Skill_A")
        self.assertAlmostEqual(result.similarity, 1.0)

    def test_rejects_embedding_dimension_mismatch(self) -> None:
        recognizer = SkillRecognizer(FakeSkillLayer(), make_index())

        with self.assertRaisesRegex(ValueError, "dimension mismatch"):
            recognizer.recognize_embedding([1.0, 0.0])

    def test_rejects_cache_from_different_model(self) -> None:
        with self.assertRaisesRegex(ValueError, "model mismatch"):
            SkillRecognizer(FakeSkillLayer(model_hash="other"), make_index())

    def test_accepts_float32_rounding_in_cached_preprocessing_metadata(self) -> None:
        layer = FakeSkillLayer()
        layer.input_mean = (0.485, 0.456, 0.406)
        layer.input_std = (0.229, 0.224, 0.225)
        index = make_index()
        index = replace(
            index,
            metadata=replace(
                index.metadata,
                input_mean=tuple(float(value) for value in np.asarray(layer.input_mean, dtype=np.float32)),
                input_std=tuple(float(value) for value in np.asarray(layer.input_std, dtype=np.float32)),
            ),
        )

        recognizer = SkillRecognizer(layer, index)

        self.assertIs(recognizer.index, index)

    def test_from_cache_validates_against_layer_hash(self) -> None:
        layer = FakeSkillLayer()
        index = make_index()

        with patch(
            "kronos_analyzer.skill_recognition.load_canonical_embedding_cache",
            return_value=index,
        ) as loader:
            recognizer = SkillRecognizer.from_cache(layer, Path("cache.duckdb"))

        self.assertIs(recognizer.index, index)
        loader.assert_called_once_with(
            Path("cache.duckdb"),
            expected_model_sha256="model-hash",
            expected_model_kind="skill",
        )


if __name__ == "__main__":
    unittest.main()
