from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import logging
import numbers
import os
from pathlib import Path
from typing import Any, Iterable, Mapping
from uuid import uuid4

from kronos_shared.webdataset_io import (
    ComponentLocation,
    MappedShardStore,
    build_index,
    image_component,
    json_component,
    shard_content_sha256,
)

from .inference_layers import ArcFaceModelConfig, CharacterArcFaceLayer, SkillArcFaceLayer
from .ort_runtime import OrtRuntimeConfig, PreferredProvider, TensorRTShapeProfile


CACHE_SCHEMA_VERSION = 2
DEFAULT_CACHE_FILENAMES = {
    "character": "portrait_embeddings.duckdb",
    "skill": "skill_embeddings.duckdb",
}
MAX_DECODE_WORKERS = 16
TENSORRT_CACHE_BATCH_SIZE = 512
ARROW_DB_WRITE_BATCH_SIZE = 4096
logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class CanonicalEmbeddingRecord:
    ordinal: int
    sample_key: str
    model_kind: str
    character_id: str
    skill_card_id: str | None
    shard_path: str
    member_name: str
    render_mode: str | None
    variant_index: int | None


@dataclass(frozen=True, slots=True)
class CanonicalEmbeddingCacheMetadata:
    schema_version: int
    model_sha256: str
    canonical_source_sha256: str
    source_shards: tuple[str, ...]
    model_kind: str
    image_size: int
    input_layout: str
    input_color: str
    input_mean: tuple[float, float, float]
    input_std: tuple[float, float, float]
    preprocessing_signature: str
    batch_size: int
    active_providers: tuple[str, ...]
    embedding_dim: int
    row_count: int
    source_model_path: str
    created_at: str


@dataclass(frozen=True, slots=True)
class CanonicalEmbeddingIndex:
    metadata: CanonicalEmbeddingCacheMetadata
    records: tuple[CanonicalEmbeddingRecord, ...]
    embeddings: Any


@dataclass(frozen=True, slots=True)
class _CanonicalSourceRecord:
    public: CanonicalEmbeddingRecord
    image_location: ComponentLocation


@dataclass(frozen=True, slots=True)
class _ArcFaceModelInspection:
    input_name: str
    input_shape: tuple[object, ...]
    metadata: Mapping[str, str]


def default_canonical_embedding_cache_path(shard_patterns: list[str], model_kind: str) -> Path:
    index = build_index(shard_patterns)
    try:
        filename = DEFAULT_CACHE_FILENAMES[model_kind]
    except KeyError as exc:
        raise ValueError(f"Unsupported canonical model kind: {model_kind!r}") from exc
    return index.shard_paths[0].parent / filename


def build_canonical_embedding_cache(
    model_path: str | Path,
    shard_patterns: list[str],
    output_path: str | Path | None = None,
    *,
    preferred_provider: PreferredProvider = "tensorrt",
    cuda_device_id: int = 0,
    rebuild: bool = False,
) -> CanonicalEmbeddingCacheMetadata:
    model_path = _require_file(model_path, "ArcFace ONNX model")
    inspection = _inspect_arcface_model(model_path)
    index = build_index(shard_patterns)
    output_path = (
        Path(output_path)
        if output_path is not None
        else index.shard_paths[0].parent / DEFAULT_CACHE_FILENAMES[inspection.metadata["model_kind"]]
    )
    output_path = output_path.expanduser().resolve()
    if output_path == model_path or output_path in index.shard_paths:
        raise ValueError("Canonical embedding cache output must differ from the model and shard paths")
    if output_path.exists() and not rebuild:
        raise FileExistsError(
            f"Canonical embedding cache already exists: {output_path}. Pass --rebuild to replace it."
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)

    source_stats = {path: (path.stat().st_size, path.stat().st_mtime_ns) for path in index.shard_paths}
    canonical_source_sha256 = shard_content_sha256(list(index.shard_paths))
    records = _load_webdataset_records(index, inspection.metadata["model_kind"])
    image_size = _required_positive_metadata_int(inspection.metadata, "image_size")
    batch_size = _resolve_cache_batch_size(
        inspection.input_shape,
        inspection.metadata,
        preferred_provider,
    )
    profile = _build_exact_profile(inspection.input_name, batch_size, image_size)
    layer = _create_arcface_layer(
        model_path,
        model_kind=inspection.metadata["model_kind"],
        preferred_provider=preferred_provider,
        cuda_device_id=cuda_device_id,
        profile=profile if preferred_provider == "tensorrt" else None,
    )
    _validate_inspection_matches_layer(inspection, layer)

    preprocessing_signature = _preprocessing_signature(layer)
    decode_workers = _default_decode_workers()
    total_records = len(records)
    logger.info(
        "canonical-cache start kind=%s total=%d batch_size=%d decode_workers=%d "
        "requested_provider=%s active_providers=%s",
        layer.MODEL_KIND,
        total_records,
        batch_size,
        decode_workers,
        preferred_provider,
        ",".join(layer.active_providers),
    )
    temp_path = output_path.parent / f".{output_path.name}.{uuid4().hex}.tmp"
    connection = None
    try:
        import duckdb

        connection = duckdb.connect(str(temp_path))
        connection.execute("BEGIN TRANSACTION")
        embedding_dim: int | None = None
        embedded_batches: list[tuple[list[_CanonicalSourceRecord], Any]] = []
        record_batches = iter(_batched(records, batch_size))
        current_records = next(record_batches)
        image_store = MappedShardStore()
        with ThreadPoolExecutor(max_workers=decode_workers, thread_name_prefix="canonical-cache-decode") as executor:
            current_futures = _submit_decode_batch(executor, current_records, image_store)
            files_read = 0
            inference_done = 0
            while True:
                images = [future.result() for future in current_futures]
                files_read += len(images)
                logger.info("canonical-cache progress files_read=%d/%d", files_read, total_records)
                try:
                    next_records = next(record_batches)
                    next_futures = _submit_decode_batch(executor, next_records, image_store)
                except StopIteration:
                    next_records = None
                    next_futures = None

                actual_count = len(images)
                if actual_count < batch_size:
                    images.extend([images[-1]] * (batch_size - actual_count))
                embeddings = layer.embed_batch(images)[:actual_count]
                embedding_dim = _validate_embedding_batch(embeddings, actual_count, embedding_dim)
                embedded_batches.append((current_records, embeddings))
                inference_done += actual_count
                logger.info(
                    "canonical-cache progress inference_done=%d/%d",
                    inference_done,
                    total_records,
                )
                if next_records is None or next_futures is None:
                    break
                current_records = next_records
                current_futures = next_futures
        image_store.close()

        if embedding_dim is None:
            raise ValueError("Canonical WebDataset shards have no usable rows")
        _create_cache_schema(connection, embedding_dim)
        embedding_matrix = _combine_embedding_batches(embedded_batches, embedding_dim)
        inserted = _write_arrow_embedding_batches(
            connection,
            records,
            embedding_matrix,
            embedding_dim,
        )
        for path, expected in source_stats.items():
            try:
                current_stat = path.stat()
            except FileNotFoundError as exc:
                raise RuntimeError(f"Canonical WebDataset shard disappeared while cache was built: {path}") from exc
            actual = (current_stat.st_size, current_stat.st_mtime_ns)
            if actual != expected:
                raise RuntimeError(f"Canonical WebDataset shard changed while cache was built: {path}")
        metadata = CanonicalEmbeddingCacheMetadata(
            schema_version=CACHE_SCHEMA_VERSION,
            model_sha256=layer.binding.model_sha256,
            canonical_source_sha256=canonical_source_sha256,
            source_shards=tuple(str(path) for path in index.shard_paths),
            model_kind=layer.MODEL_KIND,
            image_size=layer.image_size,
            input_layout=layer.metadata["input_layout"],
            input_color=layer.metadata["input_color"],
            input_mean=tuple(layer.input_mean),
            input_std=tuple(layer.input_std),
            preprocessing_signature=preprocessing_signature,
            batch_size=batch_size,
            active_providers=tuple(layer.active_providers),
            embedding_dim=embedding_dim,
            row_count=inserted,
            source_model_path=str(model_path),
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        _insert_cache_metadata(connection, metadata)
        _validate_written_cache(connection, metadata)
        connection.execute("COMMIT")
        connection.close()
        connection = None
        os.replace(temp_path, output_path)
        logger.info(
            "canonical-cache complete output=%s files_read=%d inference_done=%d db_written=%d",
            output_path,
            total_records,
            total_records,
            inserted,
        )
        return metadata
    except BaseException:
        if connection is not None:
            try:
                connection.execute("ROLLBACK")
            except Exception:
                pass
            connection.close()
        raise
    finally:
        if temp_path.exists():
            temp_path.unlink()


def load_canonical_embedding_cache(
    cache_path: str | Path,
    *,
    expected_model_sha256: str,
    expected_model_kind: str,
) -> CanonicalEmbeddingIndex:
    import duckdb
    import numpy as np

    cache_path = _require_file(cache_path, "Canonical embedding cache")
    connection = duckdb.connect(str(cache_path), read_only=True)
    try:
        try:
            metadata_rows = connection.execute(
                """
                SELECT schema_version, model_sha256, canonical_source_sha256, source_shards, model_kind,
                       image_size, input_layout, input_color, input_mean, input_std,
                       preprocessing_signature, batch_size, active_providers,
                       embedding_dim, row_count, source_model_path, created_at
                FROM cache_metadata
                """
            ).fetchall()
        except duckdb.Error as exc:
            raise ValueError(f"Invalid canonical embedding cache schema: {cache_path}") from exc
        if len(metadata_rows) != 1:
            raise ValueError(f"Canonical embedding cache must contain exactly one metadata row: {cache_path}")
        metadata = _metadata_from_row(metadata_rows[0])
        if metadata.schema_version != CACHE_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported canonical embedding cache schema {metadata.schema_version}; "
                f"expected {CACHE_SCHEMA_VERSION}"
            )
        if metadata.model_kind != expected_model_kind:
            raise ValueError(
                f"Expected a {expected_model_kind} embedding cache, found model_kind={metadata.model_kind!r}"
            )
        if metadata.model_sha256.lower() != expected_model_sha256.lower():
            raise ValueError(
                "Canonical embedding cache model mismatch: "
                f"cache={metadata.model_sha256}, expected={expected_model_sha256}"
            )
        try:
            rows = connection.execute(
                """
                SELECT ordinal, sample_key, model_kind, character_id, skill_card_id,
                       shard_path, member_name, render_mode, variant_index, embedding
                FROM canonical_embeddings
                ORDER BY ordinal
                """
            ).fetchall()
        except duckdb.Error as exc:
            raise ValueError(f"Invalid canonical embedding cache schema: {cache_path}") from exc
    finally:
        connection.close()

    if len(rows) != metadata.row_count:
        raise ValueError(
            f"Canonical embedding cache row count mismatch: metadata={metadata.row_count}, actual={len(rows)}"
        )
    if not rows:
        raise ValueError("Canonical embedding cache contains no embeddings")
    ordinals = [int(row[0]) for row in rows]
    if ordinals != list(range(len(rows))):
        raise ValueError("Canonical embedding cache ordinals must be contiguous and start at zero")
    embeddings = np.asarray([row[9] for row in rows], dtype=np.float32)
    _validate_embedding_matrix(embeddings, metadata.embedding_dim, metadata.row_count)
    embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)
    embeddings.setflags(write=False)
    records = tuple(
        CanonicalEmbeddingRecord(
            ordinal=int(row[0]),
            sample_key=str(row[1]),
            model_kind=str(row[2]),
            character_id=str(row[3]),
            skill_card_id=str(row[4]) if row[4] is not None else None,
            shard_path=str(row[5]),
            member_name=str(row[6]),
            render_mode=str(row[7]) if row[7] is not None else None,
            variant_index=int(row[8]) if row[8] is not None else None,
        )
        for row in rows
    )
    return CanonicalEmbeddingIndex(metadata=metadata, records=records, embeddings=embeddings)


def _require_file(path: str | Path, label: str) -> Path:
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"{label} not found: {resolved}")
    return resolved


def _load_webdataset_records(index: Any, model_kind: str) -> list[_CanonicalSourceRecord]:
    records: list[_CanonicalSourceRecord] = []
    store = MappedShardStore()
    try:
        for sample in index.samples:
            payload = json_component(sample, store)
            character_id = payload.get("character_id")
            if not character_id:
                raise ValueError(f"Canonical WebDataset sample {sample.key!r} is missing character_id")
            skill_card_id = payload.get("skill_card_id")
            if model_kind == "skill" and not skill_card_id:
                raise ValueError(f"Canonical WebDataset sample {sample.key!r} is missing skill_card_id")
            variant_index = payload.get("variant_index")
            try:
                variant_index = int(variant_index) if variant_index is not None else None
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Canonical WebDataset sample {sample.key!r} has invalid variant_index"
                ) from exc
            location = image_component(sample)
            records.append(
                _CanonicalSourceRecord(
                    public=CanonicalEmbeddingRecord(
                        ordinal=len(records),
                        sample_key=sample.key,
                        model_kind=model_kind,
                        character_id=str(character_id),
                        skill_card_id=str(skill_card_id) if skill_card_id is not None else None,
                        shard_path=str(location.shard_path),
                        member_name=location.member_name,
                        render_mode=str(payload["render_mode"]) if payload.get("render_mode") is not None else None,
                        variant_index=variant_index,
                    ),
                    image_location=location,
                )
            )
    finally:
        store.close()
    if not records:
        raise ValueError("Canonical WebDataset shards have no rows")
    return records


def _inspect_arcface_model(model_path: Path) -> _ArcFaceModelInspection:
    import onnxruntime as ort

    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    inputs = session.get_inputs()
    if len(inputs) != 1:
        raise ValueError(f"ArcFace model must expose one input, found {len(inputs)}")
    metadata = dict(session.get_modelmeta().custom_metadata_map or {})
    if metadata.get("model_kind") not in DEFAULT_CACHE_FILENAMES:
        raise ValueError(f"Expected model_kind=character or skill, found {metadata.get('model_kind')!r}")
    return _ArcFaceModelInspection(
        input_name=inputs[0].name,
        input_shape=tuple(inputs[0].shape),
        metadata=metadata,
    )


def _resolve_model_batch_size(input_shape: tuple[object, ...], metadata: Mapping[str, str]) -> int:
    if len(input_shape) != 4:
        raise ValueError(f"Skill ArcFace input must have rank 4, got {input_shape}")
    batch_dimension = input_shape[0]
    if isinstance(batch_dimension, numbers.Integral) and not isinstance(batch_dimension, bool):
        batch_size = int(batch_dimension)
        if batch_size <= 0:
            raise ValueError(f"Skill ArcFace fixed batch size must be positive, got {batch_size}")
        return batch_size
    return _required_positive_metadata_int(metadata, "batch_size")


def _resolve_cache_batch_size(
    input_shape: tuple[object, ...],
    metadata: Mapping[str, str],
    preferred_provider: PreferredProvider,
) -> int:
    if len(input_shape) != 4:
        raise ValueError(f"Skill ArcFace input must have rank 4, got {input_shape}")
    batch_dimension = input_shape[0]
    is_fixed = isinstance(batch_dimension, numbers.Integral) and not isinstance(
        batch_dimension, bool
    )
    if not is_fixed and preferred_provider == "tensorrt":
        return TENSORRT_CACHE_BATCH_SIZE
    return _resolve_model_batch_size(input_shape, metadata)


def _required_positive_metadata_int(metadata: Mapping[str, str], key: str) -> int:
    raw_value = metadata.get(key)
    try:
        value = int(raw_value) if raw_value is not None else 0
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Skill ArcFace ONNX metadata {key!r} must be a positive integer") from exc
    if value <= 0:
        raise ValueError(
            f"Skill ArcFace ONNX metadata {key!r} must be a positive integer; re-export the model"
        )
    return value


def _build_exact_profile(input_name: str, batch_size: int, image_size: int) -> TensorRTShapeProfile:
    shape = [batch_size, 3, image_size, image_size]
    return TensorRTShapeProfile(
        min_shapes={input_name: shape},
        opt_shapes={input_name: shape},
        max_shapes={input_name: shape},
    )


def _create_arcface_layer(
    model_path: Path,
    *,
    model_kind: str,
    preferred_provider: PreferredProvider,
    cuda_device_id: int,
    profile: TensorRTShapeProfile | None,
) -> CharacterArcFaceLayer | SkillArcFaceLayer:
    layer_type = CharacterArcFaceLayer if model_kind == "character" else SkillArcFaceLayer
    return layer_type(
        ArcFaceModelConfig(
            model_path=model_path,
            runtime=OrtRuntimeConfig(
                preferred_provider=preferred_provider,
                cuda_device_id=cuda_device_id,
            ),
            profile=profile,
        )
    )


def _validate_inspection_matches_layer(inspection: _ArcFaceModelInspection, layer: Any) -> None:
    if layer.image_size != _required_positive_metadata_int(inspection.metadata, "image_size"):
        raise ValueError("Skill ArcFace model metadata changed between inspection and runtime initialization")
    runtime_shape = tuple(layer.session.get_inputs()[0].shape)
    if _resolve_model_batch_size(runtime_shape, layer.metadata) != _resolve_model_batch_size(
        inspection.input_shape, inspection.metadata
    ):
        raise ValueError("Skill ArcFace model batch size changed between inspection and runtime initialization")


def _decode_bgr_image(payload: bytes, source: str) -> Any:
    import cv2
    import numpy as np

    image = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Unable to decode canonical image: {source}")
    return image


def _default_decode_workers() -> int:
    return min(MAX_DECODE_WORKERS, max(1, os.cpu_count() or 1))


def _submit_decode_batch(
    executor: ThreadPoolExecutor,
    records: list[_CanonicalSourceRecord],
    store: MappedShardStore,
) -> list[Future[Any]]:
    return [executor.submit(_read_source_record_image, record, store) for record in records]


def _read_source_record_image(record: _CanonicalSourceRecord, store: MappedShardStore) -> Any:
    try:
        return _decode_bgr_image(
            store.read(record.image_location),
            f"{record.public.shard_path}:{record.public.member_name}",
        )
    except (FileNotFoundError, ValueError) as exc:
        raise FileNotFoundError(
            f"Unable to read canonical image from WebDataset sample {record.public.sample_key!r}"
        ) from exc


def _batched(records: list[_CanonicalSourceRecord], batch_size: int) -> Iterable[list[_CanonicalSourceRecord]]:
    for start in range(0, len(records), batch_size):
        yield records[start : start + batch_size]


def _validate_embedding_batch(embeddings: Any, row_count: int, expected_dim: int | None) -> int:
    import numpy as np

    values = np.asarray(embeddings, dtype=np.float32)
    if values.ndim != 2 or values.shape[0] != row_count or values.shape[1] <= 0:
        raise ValueError(
            f"Skill ArcFace embedding batch must have shape ({row_count}, dimension), got {values.shape}"
        )
    embedding_dim = int(values.shape[1])
    if expected_dim is not None and embedding_dim != expected_dim:
        raise ValueError(
            f"Skill ArcFace embedding dimension changed from {expected_dim} to {embedding_dim}"
        )
    _validate_embedding_matrix(values, embedding_dim, row_count)
    return embedding_dim


def _validate_embedding_matrix(embeddings: Any, embedding_dim: int, row_count: int) -> None:
    import numpy as np

    if embeddings.shape != (row_count, embedding_dim):
        raise ValueError(
            f"Skill embedding matrix must have shape ({row_count}, {embedding_dim}), got {embeddings.shape}"
        )
    if not np.isfinite(embeddings).all():
        raise ValueError("Skill embeddings contain non-finite values")
    norms = np.linalg.norm(embeddings, axis=1)
    if not np.allclose(norms, 1.0, rtol=1e-4, atol=1e-4):
        raise ValueError("Skill embeddings must be L2-normalized")


def _combine_embedding_batches(
    embedded_batches: list[tuple[list[_CanonicalSourceRecord], Any]],
    embedding_dim: int,
) -> Any:
    import numpy as np

    matrix = np.concatenate(
        [np.asarray(embeddings, dtype=np.float32) for _, embeddings in embedded_batches],
        axis=0,
    )
    return np.ascontiguousarray(matrix.reshape(-1, embedding_dim), dtype=np.float32)


def _write_arrow_embedding_batches(
    connection: Any,
    records: list[_CanonicalSourceRecord],
    embedding_matrix: Any,
    embedding_dim: int,
) -> int:
    import pyarrow as pa

    total_records = len(records)
    logger.info("canonical-cache db_write_started rows=%d", total_records)
    inserted = 0
    for start in range(0, total_records, ARROW_DB_WRITE_BATCH_SIZE):
        stop = min(start + ARROW_DB_WRITE_BATCH_SIZE, total_records)
        record_batch = records[start:stop]
        matrix_batch = embedding_matrix[start:stop]
        flat_values = pa.array(matrix_batch.reshape(-1), type=pa.float32())
        embedding_values = pa.FixedSizeListArray.from_arrays(flat_values, embedding_dim)
        arrow_table = pa.table(
            {
                "ordinal": pa.array(
                    [record.public.ordinal for record in record_batch],
                    type=pa.int32(),
                ),
                "sample_key": pa.array(
                    [record.public.sample_key for record in record_batch],
                    type=pa.string(),
                ),
                "model_kind": pa.array([record.public.model_kind for record in record_batch], type=pa.string()),
                "character_id": pa.array(
                    [record.public.character_id for record in record_batch],
                    type=pa.string(),
                ),
                "skill_card_id": pa.array(
                    [record.public.skill_card_id for record in record_batch],
                    type=pa.string(),
                ),
                "shard_path": pa.array(
                    [record.public.shard_path for record in record_batch],
                    type=pa.string(),
                ),
                "member_name": pa.array(
                    [record.public.member_name for record in record_batch],
                    type=pa.string(),
                ),
                "render_mode": pa.array(
                    [record.public.render_mode for record in record_batch],
                    type=pa.string(),
                ),
                "variant_index": pa.array(
                    [record.public.variant_index for record in record_batch],
                    type=pa.int32(),
                ),
                "embedding": embedding_values,
            }
        )
        connection.register("canonical_embedding_arrow_batch", arrow_table)
        try:
            connection.execute(
                """
                INSERT INTO canonical_embeddings
                SELECT ordinal, sample_key, model_kind, character_id, skill_card_id,
                       shard_path, member_name, render_mode, variant_index, embedding
                FROM canonical_embedding_arrow_batch
                ORDER BY ordinal
                """
            )
        finally:
            connection.unregister("canonical_embedding_arrow_batch")
        inserted = stop
        logger.info("canonical-cache progress db_written=%d/%d", inserted, total_records)
    return inserted


def _create_cache_schema(connection: Any, embedding_dim: int) -> None:
    connection.execute(
        """
        CREATE TABLE cache_metadata (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            schema_version INTEGER NOT NULL,
            model_sha256 VARCHAR NOT NULL,
            canonical_source_sha256 VARCHAR NOT NULL,
            source_shards VARCHAR[] NOT NULL,
            model_kind VARCHAR NOT NULL,
            image_size INTEGER NOT NULL,
            input_layout VARCHAR NOT NULL,
            input_color VARCHAR NOT NULL,
            input_mean FLOAT[3] NOT NULL,
            input_std FLOAT[3] NOT NULL,
            preprocessing_signature VARCHAR NOT NULL,
            batch_size INTEGER NOT NULL,
            active_providers VARCHAR[] NOT NULL,
            embedding_dim INTEGER NOT NULL,
            row_count INTEGER NOT NULL,
            source_model_path VARCHAR NOT NULL,
            created_at VARCHAR NOT NULL
        )
        """
    )
    connection.execute(
        f"""
        CREATE TABLE canonical_embeddings (
            ordinal INTEGER PRIMARY KEY,
            sample_key VARCHAR NOT NULL,
            model_kind VARCHAR NOT NULL,
            character_id VARCHAR NOT NULL,
            skill_card_id VARCHAR,
            shard_path VARCHAR NOT NULL,
            member_name VARCHAR NOT NULL,
            render_mode VARCHAR,
            variant_index INTEGER,
            embedding FLOAT[{embedding_dim}] NOT NULL
        )
        """
    )


def _insert_cache_metadata(connection: Any, metadata: CanonicalEmbeddingCacheMetadata) -> None:
    connection.execute(
        """
        INSERT INTO cache_metadata VALUES (
            1, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
        )
        """,
        [
            metadata.schema_version,
            metadata.model_sha256,
            metadata.canonical_source_sha256,
            list(metadata.source_shards),
            metadata.model_kind,
            metadata.image_size,
            metadata.input_layout,
            metadata.input_color,
            list(metadata.input_mean),
            list(metadata.input_std),
            metadata.preprocessing_signature,
            metadata.batch_size,
            list(metadata.active_providers),
            metadata.embedding_dim,
            metadata.row_count,
            metadata.source_model_path,
            metadata.created_at,
        ],
    )


def _validate_written_cache(connection: Any, metadata: CanonicalEmbeddingCacheMetadata) -> None:
    count, minimum, maximum = connection.execute(
        "SELECT count(*), min(ordinal), max(ordinal) FROM canonical_embeddings"
    ).fetchone()
    if count != metadata.row_count or minimum != 0 or maximum != metadata.row_count - 1:
        raise RuntimeError(
            "Written canonical embedding cache failed row validation: "
            f"count={count}, min={minimum}, max={maximum}"
        )


def _metadata_from_row(row: tuple[Any, ...]) -> CanonicalEmbeddingCacheMetadata:
    return CanonicalEmbeddingCacheMetadata(
        schema_version=int(row[0]),
        model_sha256=str(row[1]),
        canonical_source_sha256=str(row[2]),
        source_shards=tuple(str(value) for value in row[3]),
        model_kind=str(row[4]),
        image_size=int(row[5]),
        input_layout=str(row[6]),
        input_color=str(row[7]),
        input_mean=tuple(float(value) for value in row[8]),
        input_std=tuple(float(value) for value in row[9]),
        preprocessing_signature=str(row[10]),
        batch_size=int(row[11]),
        active_providers=tuple(str(value) for value in row[12]),
        embedding_dim=int(row[13]),
        row_count=int(row[14]),
        source_model_path=str(row[15]),
        created_at=str(row[16]),
    )


def _preprocessing_signature(layer: Any) -> str:
    payload = {
        "image_size": layer.image_size,
        "input_layout": layer.metadata["input_layout"],
        "input_color": layer.metadata["input_color"],
        "input_mean": list(layer.input_mean),
        "input_std": list(layer.input_std),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


__all__ = [
    "CACHE_SCHEMA_VERSION",
    "CanonicalEmbeddingRecord",
    "CanonicalEmbeddingCacheMetadata",
    "CanonicalEmbeddingIndex",
    "build_canonical_embedding_cache",
    "default_canonical_embedding_cache_path",
    "load_canonical_embedding_cache",
]
