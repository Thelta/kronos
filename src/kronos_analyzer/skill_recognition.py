from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Sequence

from .inference_layers import SkillArcFaceLayer
from .canonical_embedding_cache import (
    CanonicalEmbeddingIndex,
    CanonicalEmbeddingRecord,
    load_canonical_embedding_cache,
)


@dataclass(frozen=True, slots=True)
class SkillRecognitionConfig:
    top_k: int = 5
    minimum_similarity: float | None = None

    def __post_init__(self) -> None:
        if self.top_k <= 0:
            raise ValueError("Skill recognition top_k must be positive")
        if self.minimum_similarity is not None and not -1.0 <= self.minimum_similarity <= 1.0:
            raise ValueError("Skill recognition minimum_similarity must be between -1 and 1")


@dataclass(frozen=True, slots=True)
class SkillRecognitionMatch:
    rank: int
    skill_card_id: str
    character_id: str | None
    similarity: float
    canonical_ordinal: int
    canonical_shard_path: str
    canonical_member_name: str
    render_mode: str | None
    variant_index: int | None


@dataclass(frozen=True, slots=True)
class SkillRecognitionResult:
    skill_card_id: str | None
    character_id: str | None
    similarity: float
    similarity_margin: float | None
    top_matches: tuple[SkillRecognitionMatch, ...]

    @property
    def matched(self) -> bool:
        return self.skill_card_id is not None


class SkillRecognizer:
    """Recognize skill-card embeddings against an immutable canonical index."""

    def __init__(
        self,
        layer: SkillArcFaceLayer,
        index: CanonicalEmbeddingIndex,
        config: SkillRecognitionConfig | None = None,
    ) -> None:
        self.layer = layer
        self.index = index
        self.config = config or SkillRecognitionConfig()
        _validate_layer_index_compatibility(layer, index)
        (
            self._identity_keys,
            self._identity_record_indices,
            self._record_identity_indices,
        ) = _build_identity_groups(index.records)

    @classmethod
    def from_cache(
        cls,
        layer: SkillArcFaceLayer,
        cache_path: str | Path,
        config: SkillRecognitionConfig | None = None,
    ) -> SkillRecognizer:
        index = load_canonical_embedding_cache(
            cache_path,
            expected_model_sha256=layer.binding.model_sha256,
            expected_model_kind="skill",
        )
        return cls(layer, index, config)

    def recognize(self, image: Any) -> SkillRecognitionResult:
        return self.recognize_embedding(self.layer.embed(image))

    def recognize_batch(self, images: Sequence[Any]) -> tuple[SkillRecognitionResult, ...]:
        return self.recognize_embeddings(self.layer.embed_batch(images))

    def recognize_embedding(self, embedding: Any) -> SkillRecognitionResult:
        return self.recognize_embeddings(embedding)[0]

    def recognize_embeddings(self, embeddings: Any) -> tuple[SkillRecognitionResult, ...]:
        import numpy as np

        queries = np.asarray(embeddings, dtype=np.float32)
        if queries.ndim == 1:
            queries = queries[None, :]
        if queries.ndim != 2:
            raise ValueError(
                "Skill recognition embeddings must have shape (dimension,) or "
                f"(batch, dimension), got {queries.shape}"
            )
        if queries.shape[0] == 0:
            raise ValueError("Skill recognition requires at least one embedding")
        if queries.shape[1] != self.index.metadata.embedding_dim:
            raise ValueError(
                "Skill recognition embedding dimension mismatch: "
                f"query={queries.shape[1]}, cache={self.index.metadata.embedding_dim}"
            )
        if not np.isfinite(queries).all():
            raise ValueError("Skill recognition embeddings contain non-finite values")
        norms = np.linalg.norm(queries, axis=1, keepdims=True)
        if np.any(norms <= 0.0):
            raise ValueError("Skill recognition embeddings contain a zero-length vector")
        queries = np.ascontiguousarray(queries / norms, dtype=np.float32)
        similarities = queries @ self.index.embeddings.T
        return tuple(self._build_result(row) for row in similarities)

    def _build_result(self, similarities: Any) -> SkillRecognitionResult:
        import numpy as np

        identity_scores = np.full(len(self._identity_keys), -np.inf, dtype=np.float32)
        np.maximum.at(
            identity_scores,
            self._record_identity_indices,
            similarities,
        )
        limit = min(self.config.top_k, len(self._identity_keys))
        if limit == len(self._identity_keys):
            top_identity_indices = np.argsort(identity_scores)[::-1]
        else:
            candidates = np.argpartition(identity_scores, -limit)[-limit:]
            top_identity_indices = candidates[np.argsort(identity_scores[candidates])[::-1]]

        matches: list[SkillRecognitionMatch] = []
        for rank, identity_index in enumerate(top_identity_indices, start=1):
            record_indices = self._identity_record_indices[int(identity_index)]
            local_best = int(np.argmax(similarities[record_indices]))
            record_index = int(record_indices[local_best])
            record = self.index.records[record_index]
            matches.append(
                _match_from_record(
                    rank=rank,
                    record=record,
                    similarity=float(similarities[record_index]),
                )
            )

        best = matches[0]
        accepted = (
            self.config.minimum_similarity is None
            or best.similarity >= self.config.minimum_similarity
        )
        margin = (
            best.similarity - matches[1].similarity
            if len(matches) > 1
            else None
        )
        return SkillRecognitionResult(
            skill_card_id=best.skill_card_id if accepted else None,
            character_id=best.character_id if accepted else None,
            similarity=best.similarity,
            similarity_margin=margin,
            top_matches=tuple(matches),
        )


def _validate_layer_index_compatibility(
    layer: SkillArcFaceLayer,
    index: CanonicalEmbeddingIndex,
) -> None:
    metadata = index.metadata
    if layer.MODEL_KIND != "skill" or metadata.model_kind != "skill":
        raise ValueError("SkillRecognizer requires a skill ArcFace layer and cache")
    if metadata.model_sha256.lower() != layer.binding.model_sha256.lower():
        raise ValueError(
            "Skill recognition model mismatch: "
            f"cache={metadata.model_sha256}, layer={layer.binding.model_sha256}"
        )
    if metadata.image_size != layer.image_size:
        raise ValueError(
            "Skill recognition image-size mismatch: "
            f"cache={metadata.image_size}, layer={layer.image_size}"
        )
    if metadata.input_layout != layer.metadata.get("input_layout"):
        raise ValueError("Skill recognition input-layout mismatch")
    if metadata.input_color != layer.metadata.get("input_color"):
        raise ValueError("Skill recognition input-color mismatch")
    if not _float_triplets_close(metadata.input_mean, layer.input_mean):
        raise ValueError("Skill recognition input-mean mismatch")
    if not _float_triplets_close(metadata.input_std, layer.input_std):
        raise ValueError("Skill recognition input-std mismatch")
    if index.embeddings.ndim != 2:
        raise ValueError("Skill recognition cache embeddings must have rank 2")
    if index.embeddings.shape != (metadata.row_count, metadata.embedding_dim):
        raise ValueError(
            "Skill recognition cache matrix shape mismatch: "
            f"matrix={index.embeddings.shape}, "
            f"metadata={(metadata.row_count, metadata.embedding_dim)}"
        )
    if len(index.records) != metadata.row_count:
        raise ValueError(
            "Skill recognition record count mismatch: "
            f"records={len(index.records)}, metadata={metadata.row_count}"
        )


def _build_identity_groups(
    records: tuple[CanonicalEmbeddingRecord, ...],
) -> tuple[tuple[str, ...], tuple[Any, ...], Any]:
    import numpy as np

    if not records:
        raise ValueError("Skill recognition cache contains no records")
    identity_to_index: dict[str, int] = {}
    grouped_indices: list[list[int]] = []
    record_identity_indices = np.empty(len(records), dtype=np.int32)
    for record_index, record in enumerate(records):
        if record.skill_card_id is None:
            raise ValueError("Skill recognition cache record is missing skill_card_id")
        identity_index = identity_to_index.get(record.skill_card_id)
        if identity_index is None:
            identity_index = len(identity_to_index)
            identity_to_index[record.skill_card_id] = identity_index
            grouped_indices.append([])
        grouped_indices[identity_index].append(record_index)
        record_identity_indices[record_index] = identity_index
    identity_keys = tuple(identity_to_index)
    identity_record_indices = tuple(
        np.asarray(indices, dtype=np.int32) for indices in grouped_indices
    )
    return identity_keys, identity_record_indices, record_identity_indices


def _float_triplets_close(
    left: tuple[float, float, float],
    right: tuple[float, float, float],
) -> bool:
    return all(
        math.isclose(left_value, right_value, rel_tol=1e-6, abs_tol=1e-7)
        for left_value, right_value in zip(left, right, strict=True)
    )


def _match_from_record(
    *,
    rank: int,
    record: CanonicalEmbeddingRecord,
    similarity: float,
) -> SkillRecognitionMatch:
    return SkillRecognitionMatch(
        rank=rank,
        skill_card_id=record.skill_card_id,
        character_id=record.character_id,
        similarity=similarity,
        canonical_ordinal=record.ordinal,
        canonical_shard_path=record.shard_path,
        canonical_member_name=record.member_name,
        render_mode=record.render_mode,
        variant_index=record.variant_index,
    )


__all__ = [
    "SkillRecognitionConfig",
    "SkillRecognitionMatch",
    "SkillRecognitionResult",
    "SkillRecognizer",
]
