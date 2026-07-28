"""Cache-backed character identity retrieval."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from .canonical_embedding_cache import (
    CanonicalEmbeddingIndex,
    CanonicalEmbeddingRecord,
    load_canonical_embedding_cache,
)
from .inference_layers import CharacterArcFaceLayer


@dataclass(frozen=True, slots=True)
class CharacterRecognitionConfig:
    top_k: int = 5

    def __post_init__(self) -> None:
        if self.top_k <= 0:
            raise ValueError("Character recognition top_k must be positive")


@dataclass(frozen=True, slots=True)
class CharacterRecognitionMatch:
    rank: int
    character_id: str
    similarity: float
    canonical_ordinal: int
    canonical_shard_path: str
    canonical_member_name: str
    render_mode: str | None
    variant_index: int | None


@dataclass(frozen=True, slots=True)
class CharacterRecognitionResult:
    character_id: str
    similarity: float
    similarity_margin: float | None
    top_matches: tuple[CharacterRecognitionMatch, ...]


class CharacterRecognizer:
    """Recognize portraits against immutable canonical character embeddings."""

    def __init__(
        self,
        layer: CharacterArcFaceLayer,
        index: CanonicalEmbeddingIndex,
        config: CharacterRecognitionConfig | None = None,
    ) -> None:
        self.layer = layer
        self.index = index
        self.config = config or CharacterRecognitionConfig()
        _validate_layer_index_compatibility(layer, index)
        (
            self._identity_keys,
            self._identity_record_indices,
            self._record_identity_indices,
        ) = _build_identity_groups(index.records)

    @classmethod
    def from_cache(
        cls,
        layer: CharacterArcFaceLayer,
        cache_path: str | Path,
        config: CharacterRecognitionConfig | None = None,
    ) -> "CharacterRecognizer":
        index = load_canonical_embedding_cache(
            cache_path,
            expected_model_sha256=layer.binding.model_sha256,
            expected_model_kind="character",
        )
        return cls(layer, index, config)

    def recognize(self, image: Any) -> CharacterRecognitionResult:
        return self.recognize_embedding(self.layer.embed(image))

    def recognize_batch(self, images: Sequence[Any]) -> tuple[CharacterRecognitionResult, ...]:
        return self.recognize_embeddings(self.layer.embed_batch(images))

    def recognize_embedding(self, embedding: Any) -> CharacterRecognitionResult:
        return self.recognize_embeddings(embedding)[0]

    def recognize_embeddings(self, embeddings: Any) -> tuple[CharacterRecognitionResult, ...]:
        import numpy as np

        queries = np.asarray(embeddings, dtype=np.float32)
        if queries.ndim == 1:
            queries = queries[None, :]
        if queries.ndim != 2:
            raise ValueError(
                "Character recognition embeddings must have shape (dimension,) or "
                f"(batch, dimension), got {queries.shape}"
            )
        if queries.shape[0] == 0:
            raise ValueError("Character recognition requires at least one embedding")
        if queries.shape[1] != self.index.metadata.embedding_dim:
            raise ValueError(
                "Character recognition embedding dimension mismatch: "
                f"query={queries.shape[1]}, cache={self.index.metadata.embedding_dim}"
            )
        if not np.isfinite(queries).all():
            raise ValueError("Character recognition embeddings contain non-finite values")
        norms = np.linalg.norm(queries, axis=1, keepdims=True)
        if np.any(norms <= 0.0):
            raise ValueError("Character recognition embeddings contain a zero-length vector")
        queries = np.ascontiguousarray(queries / norms, dtype=np.float32)
        similarities = queries @ self.index.embeddings.T
        return tuple(self._build_result(row) for row in similarities)

    def _build_result(self, similarities: Any) -> CharacterRecognitionResult:
        import numpy as np

        identity_scores = np.full(len(self._identity_keys), -np.inf, dtype=np.float32)
        np.maximum.at(identity_scores, self._record_identity_indices, similarities)
        limit = min(self.config.top_k, len(self._identity_keys))
        if limit == len(self._identity_keys):
            top_identity_indices = np.argsort(identity_scores)[::-1]
        else:
            candidates = np.argpartition(identity_scores, -limit)[-limit:]
            top_identity_indices = candidates[np.argsort(identity_scores[candidates])[::-1]]

        matches: list[CharacterRecognitionMatch] = []
        for rank, identity_index in enumerate(top_identity_indices, start=1):
            record_indices = self._identity_record_indices[int(identity_index)]
            local_best = int(np.argmax(similarities[record_indices]))
            record = self.index.records[int(record_indices[local_best])]
            matches.append(_match_from_record(rank, record, float(similarities[record.ordinal])))
        best = matches[0]
        margin = best.similarity - matches[1].similarity if len(matches) > 1 else None
        return CharacterRecognitionResult(
            character_id=best.character_id,
            similarity=best.similarity,
            similarity_margin=margin,
            top_matches=tuple(matches),
        )


def _validate_layer_index_compatibility(layer: CharacterArcFaceLayer, index: CanonicalEmbeddingIndex) -> None:
    import math

    metadata = index.metadata
    if layer.MODEL_KIND != "character" or metadata.model_kind != "character":
        raise ValueError("CharacterRecognizer requires a character ArcFace layer and cache")
    if metadata.model_sha256.lower() != layer.binding.model_sha256.lower():
        raise ValueError(
            "Character recognition model mismatch: "
            f"cache={metadata.model_sha256}, layer={layer.binding.model_sha256}"
        )
    if metadata.image_size != layer.image_size:
        raise ValueError(
            "Character recognition image-size mismatch: "
            f"cache={metadata.image_size}, layer={layer.image_size}"
        )
    if metadata.input_layout != layer.metadata.get("input_layout"):
        raise ValueError("Character recognition input-layout mismatch")
    if metadata.input_color != layer.metadata.get("input_color"):
        raise ValueError("Character recognition input-color mismatch")
    if not all(
        math.isclose(left, right, rel_tol=1e-6, abs_tol=1e-7)
        for left, right in zip(metadata.input_mean, layer.input_mean, strict=True)
    ):
        raise ValueError("Character recognition input-mean mismatch")
    if not all(
        math.isclose(left, right, rel_tol=1e-6, abs_tol=1e-7)
        for left, right in zip(metadata.input_std, layer.input_std, strict=True)
    ):
        raise ValueError("Character recognition input-std mismatch")
    if index.embeddings.ndim != 2 or index.embeddings.shape != (metadata.row_count, metadata.embedding_dim):
        raise ValueError("Character recognition cache embedding matrix shape mismatch")
    if len(index.records) != metadata.row_count:
        raise ValueError("Character recognition cache record count mismatch")


def _build_identity_groups(
    records: tuple[CanonicalEmbeddingRecord, ...],
) -> tuple[tuple[str, ...], tuple[Any, ...], Any]:
    import numpy as np

    if not records:
        raise ValueError("Character recognition cache contains no records")
    identity_to_index: dict[str, int] = {}
    grouped_indices: list[list[int]] = []
    record_identity_indices = np.empty(len(records), dtype=np.int32)
    for record_index, record in enumerate(records):
        if record.model_kind != "character":
            raise ValueError("Character recognition cache contains a non-character record")
        identity_index = identity_to_index.get(record.character_id)
        if identity_index is None:
            identity_index = len(identity_to_index)
            identity_to_index[record.character_id] = identity_index
            grouped_indices.append([])
        grouped_indices[identity_index].append(record_index)
        record_identity_indices[record_index] = identity_index
    return (
        tuple(identity_to_index),
        tuple(np.asarray(indices, dtype=np.int32) for indices in grouped_indices),
        record_identity_indices,
    )


def _match_from_record(rank: int, record: CanonicalEmbeddingRecord, similarity: float) -> CharacterRecognitionMatch:
    return CharacterRecognitionMatch(
        rank=rank,
        character_id=record.character_id,
        similarity=similarity,
        canonical_ordinal=record.ordinal,
        canonical_shard_path=record.shard_path,
        canonical_member_name=record.member_name,
        render_mode=record.render_mode,
        variant_index=record.variant_index,
    )


__all__ = [
    "CharacterRecognitionConfig",
    "CharacterRecognitionMatch",
    "CharacterRecognitionResult",
    "CharacterRecognizer",
]
