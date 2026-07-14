from __future__ import annotations

import glob
import hashlib
import io
import json
import mmap
import re
import tarfile
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO, Callable, TypeVar


IMAGE_EXTENSIONS = frozenset({".bmp", ".jpeg", ".jpg", ".png", ".webp"})
_BRACE_PATTERN = re.compile(r"\{([^{}]+)\}")
RowT = TypeVar("RowT")


def _expand_braces(pattern: str) -> list[str]:
    match = _BRACE_PATTERN.search(pattern)
    if match is None:
        return [pattern]
    body = match.group(1)
    numeric = re.fullmatch(r"(-?\d+)\.\.(-?\d+)(?:\.\.(-?\d+))?", body)
    if numeric:
        start, stop = int(numeric.group(1)), int(numeric.group(2))
        step = int(numeric.group(3) or (1 if stop >= start else -1))
        if step == 0 or (stop - start) * step < 0:
            raise ValueError(f"Invalid WebDataset brace range: {match.group(0)}")
        width = max(len(numeric.group(1).lstrip("-")), len(numeric.group(2).lstrip("-")))
        values = []
        for value in range(start, stop + (1 if step > 0 else -1), step):
            sign = "-" if value < 0 else ""
            values.append(f"{sign}{abs(value):0{width}d}")
    else:
        values = body.split(",")
    expanded: list[str] = []
    for value in values:
        replaced = pattern[: match.start()] + value + pattern[match.end() :]
        expanded.extend(_expand_braces(replaced))
    return expanded


def resolve_shards(patterns: list[str]) -> list[Path]:
    if isinstance(patterns, str):
        raise TypeError("WebDataset shard patterns must be configured as a list of strings")
    if not patterns:
        raise ValueError("At least one WebDataset shard pattern is required")
    resolved: list[Path] = []
    seen: set[Path] = set()
    for configured in patterns:
        if "://" in configured:
            raise ValueError(f"Remote WebDataset shards are not supported: {configured}")
        for expanded in _expand_braces(configured):
            matches = sorted(glob.glob(expanded)) if glob.has_magic(expanded) else [expanded]
            for match in matches:
                path = Path(match).expanduser().resolve()
                if path in seen:
                    continue
                if not path.is_file():
                    raise FileNotFoundError(f"WebDataset shard does not exist: {path}")
                if path.suffix.lower() != ".tar":
                    raise ValueError(f"WebDataset shards must be uncompressed .tar files: {path}")
                resolved.append(path)
                seen.add(path)
    if not resolved:
        raise FileNotFoundError(f"No WebDataset shards matched: {patterns!r}")
    return resolved


def shard_content_sha256(shard_paths: list[Path]) -> str:
    """Hash ordered shard contents without making the digest location-dependent."""
    digest = hashlib.sha256()
    for path in shard_paths:
        file_digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                file_digest.update(chunk)
        digest.update(bytes.fromhex(file_digest.hexdigest()))
        digest.update(b"\0")
    return digest.hexdigest()


@dataclass(frozen=True)
class ComponentLocation:
    shard_path: Path
    member_name: str
    offset: int
    size: int


@dataclass(frozen=True)
class IndexedSample:
    key: str
    components: dict[str, ComponentLocation]


@dataclass(frozen=True)
class WebDatasetIndex:
    shard_paths: tuple[Path, ...]
    samples: tuple[IndexedSample, ...]


def build_index(patterns: list[str]) -> WebDatasetIndex:
    shard_paths = resolve_shards(patterns)
    samples: list[IndexedSample] = []
    seen_keys: set[str] = set()
    for shard_path in shard_paths:
        grouped: dict[str, dict[str, ComponentLocation]] = {}
        try:
            with tarfile.open(shard_path, mode="r:") as archive:
                for member in archive.getmembers():
                    if not member.isfile():
                        continue
                    suffix = Path(member.name).suffix.lower()
                    if not suffix:
                        continue
                    key = member.name[: -len(suffix)]
                    components = grouped.setdefault(key, {})
                    if suffix in components:
                        raise ValueError(
                            f"WebDataset sample {key!r} in {shard_path} has duplicate {suffix} components"
                        )
                    components[suffix] = ComponentLocation(
                        shard_path=shard_path,
                        member_name=member.name,
                        offset=int(member.offset_data),
                        size=int(member.size),
                    )
        except tarfile.ReadError as exc:
            raise ValueError(f"WebDataset shard must be an uncompressed readable tar: {shard_path}") from exc
        for key, components in sorted(grouped.items()):
            if key in seen_keys:
                raise ValueError(f"Duplicate WebDataset sample key across shards: {key!r}")
            seen_keys.add(key)
            samples.append(IndexedSample(key=key, components=components))
    if not samples:
        raise ValueError("WebDataset shards contain no file samples")
    return WebDatasetIndex(shard_paths=tuple(shard_paths), samples=tuple(samples))


@dataclass
class MappedShardStore:
    _resources: dict[Path, tuple[BinaryIO, mmap.mmap]] = field(default_factory=dict, init=False, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    def __getstate__(self) -> dict[str, Any]:
        return {}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self._resources = {}
        self._lock = threading.Lock()

    def _mapping(self, path: Path) -> mmap.mmap:
        with self._lock:
            resource = self._resources.get(path)
            if resource is None:
                handle = path.open("rb")
                try:
                    mapping = mmap.mmap(handle.fileno(), length=0, access=mmap.ACCESS_READ)
                except BaseException:
                    handle.close()
                    raise
                resource = (handle, mapping)
                self._resources[path] = resource
        return resource[1]

    def read(self, location: ComponentLocation) -> bytes:
        mapping = self._mapping(location.shard_path)
        end = location.offset + location.size
        if location.offset < 0 or end > len(mapping):
            raise ValueError(f"Invalid member bounds for {location.member_name!r} in {location.shard_path}")
        return mapping[location.offset:end]

    def open(self, location: ComponentLocation) -> io.BytesIO:
        return io.BytesIO(self.read(location))

    def close(self) -> None:
        for handle, mapping in getattr(self, "_resources", {}).values():
            mapping.close()
            handle.close()
        if hasattr(self, "_resources"):
            self._resources.clear()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


@dataclass
class WebDatasetImageStore:
    locations: dict[str, ComponentLocation]
    mapped_shards: MappedShardStore = field(default_factory=MappedShardStore)

    def open(self, image_path: str) -> io.BytesIO:
        try:
            location = self.locations[image_path]
        except KeyError as exc:
            raise FileNotFoundError(f"Unknown WebDataset image reference: {image_path}") from exc
        return self.mapped_shards.open(location)

    def close(self) -> None:
        self.mapped_shards.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def image_component(sample: IndexedSample) -> ComponentLocation:
    images = [location for suffix, location in sample.components.items() if suffix in IMAGE_EXTENSIONS]
    if not images:
        raise ValueError(f"WebDataset sample {sample.key!r} has no supported image component")
    if len(images) != 1:
        raise ValueError(f"WebDataset sample {sample.key!r} has multiple image components")
    return images[0]


def json_component(sample: IndexedSample, store: MappedShardStore) -> dict[str, Any]:
    location = sample.components.get(".json")
    if location is None:
        raise ValueError(f"WebDataset sample {sample.key!r} has no .json metadata component")
    payload = json.loads(store.read(location).decode("utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"WebDataset sample {sample.key!r} metadata must be a JSON object")
    return payload


def load_classification_shards(
    patterns: list[str],
    *,
    row_factory: Callable[[dict[str, Any]], RowT],
) -> tuple[list[RowT], WebDatasetImageStore, Path]:
    index = build_index(patterns)
    mapped_shards = MappedShardStore()
    rows: list[RowT] = []
    locations: dict[str, ComponentLocation] = {}
    try:
        for sample in index.samples:
            payload = json_component(sample, mapped_shards)
            reference = f"__webdataset__/{sample.key}"
            payload["image_path"] = reference
            rows.append(row_factory(payload))
            locations[reference] = image_component(sample)
    except BaseException:
        mapped_shards.close()
        raise
    if not rows:
        mapped_shards.close()
        raise ValueError("WebDataset shards contain no classification samples")
    return (
        rows,
        WebDatasetImageStore(locations=locations, mapped_shards=mapped_shards),
        index.shard_paths[0].parent,
    )


__all__ = [
    "ComponentLocation",
    "IMAGE_EXTENSIONS",
    "IndexedSample",
    "MappedShardStore",
    "WebDatasetImageStore",
    "WebDatasetIndex",
    "build_index",
    "image_component",
    "json_component",
    "load_classification_shards",
    "resolve_shards",
    "shard_content_sha256",
]
