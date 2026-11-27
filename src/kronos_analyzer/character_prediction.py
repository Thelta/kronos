"""Character-card auxiliary prediction built on an embedding-only ArcFace layer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from .inference_layers import CharacterArcFaceLayer


STAR_STATE_LABELS = (
    "yellow_1",
    "yellow_2",
    "yellow_3",
    "yellow_4",
    "yellow_5",
    "blue_1",
    "blue_2",
    "blue_3",
    "blue_4",
    "blue_5",
    # Star-switch crossfade: neither the yellow nor the blue star is readable.
    "unknown",
)
STAR_UNKNOWN_LABEL = "unknown"


@dataclass(frozen=True, slots=True)
class CharacterCardPrediction:
    embedding: Any
    empty_probability: float
    star_state_probabilities: Any
    assist_probability: float


@dataclass(frozen=True, slots=True)
class CharacterCardBatchPrediction:
    embeddings: Any
    empty_probabilities: Any
    star_state_probabilities: Any
    assist_probabilities: Any


class CharacterCardPredictor:
    """Decodes the character model's non-retrieval heads from one shared session."""

    def __init__(self, layer: CharacterArcFaceLayer) -> None:
        self.layer = layer

    def predict(self, image: Any) -> CharacterCardPrediction:
        batch = self.predict_batch([image])
        return CharacterCardPrediction(
            embedding=batch.embeddings[0],
            empty_probability=float(batch.empty_probabilities[0]),
            star_state_probabilities=batch.star_state_probabilities[0],
            assist_probability=float(batch.assist_probabilities[0]),
        )

    def predict_batch(self, images: Sequence[Any]) -> CharacterCardBatchPrediction:
        import numpy as np

        tensor = self.layer.preprocess(images)
        outputs = self.layer.run_input(
            tensor,
            ("embedding", "empty_logits", "star_state_logits", "assist_logits"),
        )
        batch_size = len(images)
        embeddings = self.layer._normalize_embedding_batch(outputs["embedding"], batch_size)
        empty_probabilities = _sigmoid_logits(outputs["empty_logits"], batch_size, "empty")
        assist_probabilities = _sigmoid_logits(outputs["assist_logits"], batch_size, "assist")
        star_logits = np.asarray(outputs["star_state_logits"], dtype=np.float32)
        # Models trained without the unknown state emit only the first ten.
        if star_logits.ndim != 2 or star_logits.shape[0] != batch_size or star_logits.shape[1] not in (
            len(STAR_STATE_LABELS) - 1,
            len(STAR_STATE_LABELS),
        ):
            raise ValueError(
                "Character ArcFace star-state logits must have shape "
                f"({batch_size}, {len(STAR_STATE_LABELS) - 1} or {len(STAR_STATE_LABELS)}), got {star_logits.shape}"
            )
        if not np.isfinite(star_logits).all():
            raise ValueError("Character ArcFace star-state logits contain non-finite values")
        star_state_probabilities = _softmax(star_logits)
        return CharacterCardBatchPrediction(
            embeddings=embeddings,
            empty_probabilities=empty_probabilities,
            star_state_probabilities=star_state_probabilities,
            assist_probabilities=assist_probabilities,
        )


def star_state_color_value(label: str) -> tuple[str | None, int | None]:
    """("blue", 3) for "blue_3"; (None, None) for the unknown state."""
    if label == STAR_UNKNOWN_LABEL:
        return None, None
    color, value = label.rsplit("_", 1)
    return color, int(value)


def star_state_label(state_index: int) -> str:
    try:
        return STAR_STATE_LABELS[int(state_index)]
    except (IndexError, ValueError) as exc:
        raise ValueError(f"Unsupported character star state: {state_index!r}") from exc


def _sigmoid_logits(values: Any, batch_size: int, name: str) -> Any:
    import numpy as np

    logits = np.asarray(values, dtype=np.float32).reshape(-1)
    if logits.shape != (batch_size,):
        raise ValueError(
            f"Character ArcFace {name} logits must contain one value per image, "
            f"got {logits.shape} for batch {batch_size}"
        )
    if not np.isfinite(logits).all():
        raise ValueError(f"Character ArcFace {name} logits contain non-finite values")
    return np.ascontiguousarray(1.0 / (1.0 + np.exp(-np.clip(logits, -80.0, 80.0))), dtype=np.float32)


def _softmax(logits: Any) -> Any:
    import numpy as np

    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return np.ascontiguousarray(exp / np.sum(exp, axis=1, keepdims=True), dtype=np.float32)


__all__ = [
    "CharacterCardBatchPrediction",
    "CharacterCardPrediction",
    "CharacterCardPredictor",
    "STAR_STATE_LABELS",
    "STAR_UNKNOWN_LABEL",
    "star_state_color_value",
    "star_state_label",
]
