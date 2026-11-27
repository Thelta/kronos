from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import lru_cache
import gc
import logging
import math
from pathlib import Path
import threading
import time
from typing import Any, Callable, Literal, Protocol, Sequence

import numpy as np

from .ort_runtime import (
    OrtRuntimeConfig,
    OrtSessionBinding,
    TensorRTShapeProfile,
    bind_ort_session,
    get_available_providers,
    preload_onnxruntime_gpu_dlls,
)
from .pipeline_profiler import PipelineProfiler, profile_span
from .schemas import OCRDump, OCRLine
from .timer_ctc import TimerCTCCandidate, decode_timer_ctc_candidates

RecognitionProfile = Literal["default", "digits"]
OCRModelPreset = Literal["mobile"]
OCRRecognitionPreprocess = Literal["opencv", "torch_two_stage", "torch_fused"]
logger = logging.getLogger(__name__)
_RAPIDOCR_DET_TENSORRT_HEIGHT = 1088
_RAPIDOCR_DET_TENSORRT_WIDTH = 1920
_RAPIDOCR_REC_TENSORRT_MAX_WIDTH = 1664


@lru_cache(maxsize=1)
def _lazy_torch_runtime() -> tuple[Any, Any]:
    """Import Torch once when an OCR tensor path is first exercised."""

    import torch
    import torch.nn.functional as functional

    return torch, functional


@lru_cache(maxsize=1)
def _lazy_cv2() -> Any:
    """Import OpenCV once when an OCR image path is first exercised."""

    import cv2

    return cv2


@dataclass(frozen=True)
class OCRBackendConfig:
    backend: Literal["rapidocr"] = "rapidocr"
    log_level: str = "INFO"
    use_gpu: bool = True
    cuda_device_id: int = 0
    use_tensorrt: bool = True
    tensorrt_cache_dir: Path = Path(".cache/kronos/ort-tensorrt")
    tensorrt_engine_cache_enable: bool = True
    tensorrt_timing_cache_enable: bool = True
    tensorrt_fp16_enable: bool = False
    det_lang: str = "ch"
    cls_lang: str = "ch"
    rec_lang: str = "ch"
    det_ocr_version: str = "ppocrv5"
    cls_ocr_version: str = "ppocrv5"
    rec_ocr_version: str = "ppocrv5"
    det_model_type: str = "mobile"
    cls_model_type: str = "mobile"
    rec_model_type: str = "mobile"
    det_batch_num: int = 8
    cls_batch_num: int = 64
    rec_batch_num: int = 16
    rec_preprocess: OCRRecognitionPreprocess = "torch_fused"
    # RapidOCR's "classifier" is a binary 0/180 upside-down-text detector, not a
    # script or language classifier. Kronos only ever sees upright text in a fixed
    # game UI, so every crop costs a classifier inference to be told "0".
    use_cls: bool = False
    det_postprocess: Literal["rapidocr", "torch_ccl"] = "rapidocr"

    def __post_init__(self) -> None:
        model_types = {
            "det": self.det_model_type,
            "cls": self.cls_model_type,
            "rec": self.rec_model_type,
        }
        removed = [name for name, value in model_types.items() if value != "mobile"]
        if removed:
            raise ValueError(
                "The server OCR model type has been removed; "
                f"use mobile OCR for {', '.join(removed)}"
            )
        if not 1 <= self.det_batch_num <= 8:
            raise ValueError("OCR detection batch size must be between 1 and 8")
        if self.cls_batch_num <= 0:
            raise ValueError("OCR classification batch size must be positive")
        if self.rec_batch_num <= 0:
            raise ValueError("OCR recognition batch size must be positive")
        if self.det_postprocess not in ("rapidocr", "torch_ccl"):
            raise ValueError(f"Unsupported OCR detection postprocessing: {self.det_postprocess}")
        if self.rec_preprocess not in ("opencv", "torch_two_stage", "torch_fused"):
            raise ValueError(f"Unsupported OCR recognition preprocessing: {self.rec_preprocess}")

    def with_model_types(
        self,
        *,
        det_model_type: str | None = None,
        cls_model_type: str | None = None,
        rec_model_type: str | None = None,
    ) -> OCRBackendConfig:
        resolved_rec_model_type = (
            self.rec_model_type if rec_model_type is None else rec_model_type
        )
        return replace(
            self,
            det_model_type=self.det_model_type if det_model_type is None else det_model_type,
            cls_model_type=self.cls_model_type if cls_model_type is None else cls_model_type,
            rec_model_type=resolved_rec_model_type,
            rec_batch_num=self.rec_batch_num,
        )


@dataclass
class OCRRun:
    dump: OCRDump
    _write_visualization: Callable[[Path], None] = field(repr=False)

    def write_visualization(self, output_path: Path) -> None:
        self._write_visualization(output_path)


@dataclass(slots=True)
class OCRPreparedTensorGroup:
    """One stable equal-shape tensor ready for a detector session call."""

    frame_indices: tuple[int, ...]
    tensor: Any


@dataclass(frozen=True, slots=True)
class OCRFrameTensor:
    """An HWC uint8 frame tensor plus its explicit channel interpretation."""

    tensor: Any
    channel_order: Literal["rgb", "bgr"] = "bgr"


@dataclass(slots=True)
class OCRPreparedBatch:
    """CPU-prepared full frames awaiting one detector owner."""

    image_names: tuple[str, ...]
    frames: list[dict[str, Any]]
    tensor_groups: tuple[OCRPreparedTensorGroup, ...] = ()


@dataclass(slots=True)
class OCRDetectedBatch:
    """Detector outputs still awaiting per-frame box postprocessing."""

    prepared: OCRPreparedBatch
    det_seconds: float


@dataclass(frozen=True, slots=True)
class OCRCompactDetectionResult:
    """RapidOCR-compatible boxes produced from CUDA masks and host probability maps."""

    boxes: np.ndarray
    scores: tuple[float, ...]
    mask_shape: tuple[int, int]


@dataclass(slots=True)
class OCRCropBatch:
    """Stable frame/crop envelope produced from one detector batch."""

    detected: OCRDetectedBatch
    crop_counts: tuple[int, ...]
    crops: list[Any]


@dataclass(slots=True)
class OCRClassifiedBatch:
    """Classified/rotated crops awaiting recognition."""

    crop_batch: OCRCropBatch
    classified_crops: list[Any]
    cls_result: Any
    cls_seconds: float


@dataclass(slots=True)
class OCRRecognizedBatch:
    """Recognized crops ready to be regrouped into frame OCR runs."""

    classified: OCRClassifiedBatch
    rec_result: Any
    rec_seconds: float


@dataclass(frozen=True, slots=True)
class OCRRecognitionCrop:
    """One text crop that can be scheduled independently across frame batches."""

    crop: Any
    source: OCRFrameTensor | None
    box: Any
    width: int
    aspect_ratio: float
    source_width: int | None = None
    pixel_width: int | None = None


@dataclass(frozen=True, slots=True)
class OCRRecognitionResult:
    """One decoded recognition result in the scheduler's stable crop order."""

    text: str
    score: float
    word_result: Any


@dataclass(frozen=True, slots=True)
class OCRCompactRecognition:
    """CPU-owned CTC token ids and winning scores after GPU compaction."""

    token_indices: np.ndarray
    token_scores: np.ndarray
    timer_token_indices: np.ndarray | None = None
    timer_token_scores: np.ndarray | None = None


@dataclass(frozen=True, slots=True)
class OCRRecognitionInference:
    """Recognizer output awaiting CPU-only CTC decoding."""

    predictions: Any
    aspect_ratios: tuple[float, ...]
    max_wh_ratio: float


class _CudaOutputAdaptationUnsupported(RuntimeError):
    pass


def _adapt_ort_cuda_tensor(outputs: Sequence[Any], device_id: int) -> Any:
    """Validate and alias one ORT CUDA output for lease-scoped processing."""

    if len(outputs) != 1:
        raise _CudaOutputAdaptationUnsupported("model must expose exactly one output")
    value = outputs[0]
    if not callable(getattr(value, "__dlpack__", None)):
        raise _CudaOutputAdaptationUnsupported("ORT output does not expose DLPack")
    torch, _functional = _lazy_torch_runtime()
    try:
        tensor = torch.utils.dlpack.from_dlpack(value)
    except (TypeError, RuntimeError) as exc:
        raise _CudaOutputAdaptationUnsupported(
            "ORT output cannot be adapted through DLPack"
        ) from exc
    if not bool(getattr(tensor, "is_cuda", False)):
        raise _CudaOutputAdaptationUnsupported("adapted ORT output is not CUDA-resident")
    tensor_device = getattr(getattr(tensor, "device", None), "index", None)
    if tensor_device not in (None, device_id):
        raise _CudaOutputAdaptationUnsupported(
            "adapted ORT output uses the wrong CUDA device"
        )
    return tensor


def _detector_masks_to_cpu(probabilities: Any, threshold: float) -> np.ndarray:
    """Apply RapidOCR's strict threshold and transfer only uint8 masks."""

    thresholded = probabilities > threshold
    if isinstance(thresholded, np.ndarray):
        return thresholded.astype(np.uint8)
    torch, _functional = _lazy_torch_runtime()
    return thresholded.to(dtype=torch.uint8).cpu().numpy()


def _detector_probability_roi(
    probability_map: np.ndarray,
    xmin: int,
    xmax: int,
    ymin: int,
    ymax: int,
) -> np.ndarray:
    """Slice one inclusive scoring bound from a host probability map."""

    return np.ascontiguousarray(probability_map[ymin : ymax + 1, xmin : xmax + 1])


def _rapidocr_compact_box_score(
    postprocess: Any,
    probability_map: np.ndarray,
    contour: np.ndarray,
    points: np.ndarray,
) -> float:
    """Run RapidOCR's exact CPU polygon mean on only the required map bounds."""

    h, w = (int(probability_map.shape[0]), int(probability_map.shape[1]))
    polygon = points.reshape(-1, 2).copy() if postprocess.score_mode == "fast" else (
        contour.reshape(-1, 2).copy()
    )
    xmin = int(np.clip(np.floor(polygon[:, 0].min()), 0, w - 1))
    xmax = int(np.clip(np.ceil(polygon[:, 0].max()), 0, w - 1))
    ymin = int(np.clip(np.floor(polygon[:, 1].min()), 0, h - 1))
    ymax = int(np.clip(np.ceil(polygon[:, 1].max()), 0, h - 1))
    roi = _detector_probability_roi(probability_map, xmin, xmax, ymin, ymax)
    polygon[:, 0] -= xmin
    polygon[:, 1] -= ymin
    if postprocess.score_mode == "fast":
        return float(postprocess.box_score_fast(roi, polygon))
    return float(postprocess.box_score_slow(roi, polygon.reshape(-1, 1, 2)))


def _rapidocr_boxes_from_compact_bitmap(
    postprocess: Any,
    probability_map: np.ndarray,
    bitmap: np.ndarray,
    dest_width: int,
    dest_height: int,
) -> tuple[np.ndarray, list[float]]:
    """Mirror DBPostProcess.boxes_from_bitmap with bounded score ROI slices.

    The OpenCV, shapely and pyclipper calls are RapidOCR's, made in the same
    order on the same values; only the per-box numpy scalar work around them is
    done in plain Python, which keeps the results bit for bit identical.
    """

    import pyclipper
    import shapely

    cv2 = _lazy_cv2()
    height, width = bitmap.shape
    # findContours treats every non-zero pixel as 1, so a 0/1 mask needs no * 255.
    outs = cv2.findContours(
        bitmap if bitmap.dtype == np.uint8 else bitmap.astype(np.uint8),
        cv2.RETR_LIST,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    contours = outs[1] if len(outs) == 3 else outs[0]
    fast = postprocess.score_mode == "fast"
    candidates: list[np.ndarray] = []
    candidate_scores: list[float] = []
    for contour in contours[: postprocess.max_candidates]:
        rect = cv2.minAreaRect(contour)
        if min(rect[1]) < postprocess.min_size:
            continue
        points = _rapidocr_mini_box_points(cv2, rect)
        score = (
            _rapidocr_fast_box_score(cv2, probability_map, points)
            if fast
            else _rapidocr_compact_box_score(postprocess, probability_map, contour, points)
        )
        if postprocess.box_thresh > score:
            continue
        candidates.append(points)
        candidate_scores.append(score)
    if not candidates:
        return np.array([], dtype=np.int32), []
    # DBPostProcess.unclip computes Polygon(box).area * ratio / .length per box.
    polygons = shapely.polygons(np.stack(candidates))
    distances = (
        shapely.area(polygons) * postprocess.unclip_ratio / shapely.length(polygons)
    ).tolist()
    boxes: list[np.ndarray] = []
    scores: list[float] = []
    for points, distance, score in zip(candidates, distances, candidate_scores):
        offset = pyclipper.PyclipperOffset()
        offset.AddPath(points, pyclipper.JT_ROUND, pyclipper.ET_CLOSEDPOLYGON)
        expanded = np.array(offset.Execute(distance)).reshape((-1, 1, 2))
        rect = cv2.minAreaRect(expanded)
        if min(rect[1]) < postprocess.min_size + 2:
            continue
        boxes.append(_rapidocr_mini_box_points(cv2, rect))
        scores.append(score)
    if not boxes:
        return np.array([], dtype=np.int32), []
    box_array = np.stack(boxes)
    box_array[:, :, 0] = np.clip(
        np.round(box_array[:, :, 0] / width * dest_width), 0, dest_width
    )
    box_array[:, :, 1] = np.clip(
        np.round(box_array[:, :, 1] / height * dest_height), 0, dest_height
    )
    return box_array.astype(np.int32), scores


def _rapidocr_mini_box_points(cv2: Any, rect: Any) -> np.ndarray:
    """DBPostProcess.get_mini_boxes corner order for one ``minAreaRect``."""

    points = cv2.boxPoints(rect)
    xs = points[:, 0].tolist()
    ys = points[:, 1].tolist()
    # RapidOCR's sorted(..., key=x) is stable; so is sorting the indices.
    first, second, third, fourth = sorted(range(4), key=xs.__getitem__)
    if ys[second] > ys[first]:
        top_left, bottom_left = first, second
    else:
        top_left, bottom_left = second, first
    if ys[fourth] > ys[third]:
        top_right, bottom_right = third, fourth
    else:
        top_right, bottom_right = fourth, third
    return points[[top_left, top_right, bottom_right, bottom_left]]


def _rapidocr_fast_box_score(
    cv2: Any,
    probability_map: np.ndarray,
    points: np.ndarray,
) -> float:
    """``_rapidocr_compact_box_score`` + ``box_score_fast`` on the same values."""

    def bounds(polygon: np.ndarray, height: int, width: int) -> tuple[int, int, int, int]:
        xs = polygon[:, 0].tolist()
        ys = polygon[:, 1].tolist()
        return (
            min(max(math.floor(min(xs)), 0), width - 1),
            min(max(math.ceil(max(xs)), 0), width - 1),
            min(max(math.floor(min(ys)), 0), height - 1),
            min(max(math.ceil(max(ys)), 0), height - 1),
        )

    xmin, xmax, ymin, ymax = bounds(points, *probability_map.shape)
    roi = _detector_probability_roi(probability_map, xmin, xmax, ymin, ymax)
    polygon = points.copy()
    polygon[:, 0] -= xmin
    polygon[:, 1] -= ymin
    xmin, xmax, ymin, ymax = bounds(polygon, *roi.shape)
    mask = np.zeros((ymax - ymin + 1, xmax - xmin + 1), dtype=np.uint8)
    # box_score_fast subtracts np.int32 bounds: a float64 difference stored as float32.
    if xmin:
        polygon[:, 0] = polygon[:, 0] - np.int32(xmin)
    if ymin:
        polygon[:, 1] = polygon[:, 1] - np.int32(ymin)
    cv2.fillPoly(mask, polygon.reshape(1, -1, 2).astype(np.int32), 1)
    return cv2.mean(roi[ymin : ymax + 1, xmin : xmax + 1], mask)[0]


class _PinnedHostBufferPool:
    """Reusable page-locked byte buffers for lease-time detector map copies.

    A buffer belongs to exactly one detector batch from ``acquire`` until
    ``release``, so concurrent detector threads never share storage and a later
    batch can never overwrite maps that an earlier CPU phase is still reading.
    """

    def __init__(self, max_idle: int = 3) -> None:
        self._lock = threading.Lock()
        self._idle: list[Any] = []
        self._max_idle = max_idle

    def acquire(self, nbytes: int) -> Any:
        with self._lock:
            best: int | None = None
            for index, buffer in enumerate(self._idle):
                if buffer.numel() >= nbytes and (
                    best is None or buffer.numel() < self._idle[best].numel()
                ):
                    best = index
            if best is not None:
                return self._idle.pop(best)
        torch, _functional = _lazy_torch_runtime()
        return torch.empty(nbytes, dtype=torch.uint8, pin_memory=True)

    def release(self, buffer: Any) -> None:
        with self._lock:
            self._idle.append(buffer)
            while len(self._idle) > self._max_idle:
                smallest = min(
                    range(len(self._idle)), key=lambda i: self._idle[i].numel()
                )
                self._idle.pop(smallest)


_DETECTOR_HOST_BUFFERS = _PinnedHostBufferPool()


class _DetectorHostMaps:
    """Host copies of one detector batch taken while the CUDA lease was held.

    ``probabilities`` and ``masks`` alias a pooled pinned buffer. Consumers must
    finish reading them (and copy anything they return) before ``release``.
    """

    __slots__ = ("probabilities", "masks", "_buffer", "_pool")

    def __init__(
        self,
        probabilities: np.ndarray,
        masks: np.ndarray,
        buffer: Any = None,
        pool: _PinnedHostBufferPool | None = None,
    ) -> None:
        self.probabilities = probabilities
        self.masks = masks
        self._buffer = buffer
        self._pool = pool

    def release(self) -> None:
        buffer, self._buffer = self._buffer, None
        if buffer is not None and self._pool is not None:
            self._pool.release(buffer)


def _compact_ort_detector_to_host(
    outputs: Sequence[Any],
    device_id: int,
    detector: Any,
    batch_size: int,
    pool: _PinnedHostBufferPool | None = None,
) -> _DetectorHostMaps:
    """Threshold on CUDA and copy masks plus probabilities to host in one sync.

    This is the only work done while the detector's output lease is held; the
    CPU contour/score phase runs on the returned arrays after the lease is gone.
    """

    probabilities = _adapt_ort_cuda_tensor(outputs, device_id)
    if probabilities.ndim != 4 or int(probabilities.shape[1]) != 1:
        raise _CudaOutputAdaptationUnsupported(
            "detector output must have shape [batch, 1, height, width]"
        )
    if int(probabilities.shape[0]) != batch_size:
        raise ValueError("OCR detector returned a different batch size")
    torch, _functional = _lazy_torch_runtime()
    maps = probabilities[:, 0, :, :]
    masks = (maps > detector.postprocess_op.thresh).to(dtype=torch.uint8)
    pool = _DETECTOR_HOST_BUFFERS if pool is None else pool
    map_bytes = maps.numel() * maps.element_size()
    buffer = pool.acquire(map_bytes + masks.numel())
    try:
        host_probabilities = buffer[:map_bytes].view(maps.dtype).view(maps.shape)
        host_masks = buffer[map_bytes : map_bytes + masks.numel()].view(masks.shape)
        host_probabilities.copy_(maps, non_blocking=True)
        host_masks.copy_(masks, non_blocking=True)
        torch.cuda.current_stream(maps.device).synchronize()
    except BaseException:
        pool.release(buffer)
        raise
    return _DetectorHostMaps(
        host_probabilities.numpy(), host_masks.numpy(), buffer, pool
    )


def _detector_results_from_host_maps(
    host_maps: _DetectorHostMaps,
    detector: Any,
    original_shapes: Sequence[tuple[int, int]],
) -> tuple[OCRCompactDetectionResult, ...]:
    """Run exact RapidOCR geometry/score processing on host-resident maps."""

    postprocess = detector.postprocess_op
    results: list[OCRCompactDetectionResult] = []
    for batch_index, (src_h, src_w) in enumerate(original_shapes):
        mask = host_maps.masks[batch_index]
        if postprocess.dilation_kernel is not None:
            mask = _lazy_cv2().dilate(mask, postprocess.dilation_kernel)
        boxes, scores = _rapidocr_boxes_from_compact_bitmap(
            postprocess,
            host_maps.probabilities[batch_index],
            mask,
            src_w,
            src_h,
        )
        boxes, scores = postprocess.filter_det_res(boxes, scores, src_h, src_w)
        results.append(
            OCRCompactDetectionResult(
                boxes=boxes,
                scores=tuple(float(score) for score in scores),
                mask_shape=(int(mask.shape[0]), int(mask.shape[1])),
            )
        )
    return tuple(results)


def _compact_ort_detector_ccl(
    outputs: Sequence[Any], device_id: int, detector: Any,
    original_shapes: Sequence[tuple[int, int]],
) -> tuple[OCRCompactDetectionResult, ...]:
    """Experimental staged CUDA path: transfer only component records."""
    from .ocr_torch_ccl import component_records

    probabilities = _adapt_ort_cuda_tensor(outputs, device_id)
    if probabilities.ndim != 4 or int(probabilities.shape[1]) != 1:
        raise _CudaOutputAdaptationUnsupported("detector output must have shape [batch, 1, height, width]")
    if int(probabilities.shape[0]) != len(original_shapes):
        raise ValueError("OCR detector returned a different batch size")
    postprocess = detector.postprocess_op
    height, width = map(int, probabilities.shape[-2:])
    results = []
    for probability, (src_h, src_w) in zip(probabilities[:, 0], original_shapes):
        records = component_records(
            probability, postprocess.thresh, postprocess.box_thresh,
            postprocess.min_size, postprocess.max_candidates,
            postprocess.dilation_kernel,
        ).cpu().numpy()
        boxes, scores = [], []
        for record in records:
            points = record[:8].reshape(4, 2)
            box, short_side = postprocess.get_mini_boxes(postprocess.unclip(points))
            if short_side < postprocess.min_size + 2:
                continue
            box[:, 0] = np.clip(np.round(box[:, 0] / width * src_w), 0, src_w)
            box[:, 1] = np.clip(np.round(box[:, 1] / height * src_h), 0, src_h)
            boxes.append(box.astype(np.int32))
            scores.append(float(record[8]))
        boxes, scores = postprocess.filter_det_res(
            np.asarray(boxes, dtype=np.int32), scores, src_h, src_w,
        )
        results.append(OCRCompactDetectionResult(
            boxes=boxes, scores=tuple(scores), mask_shape=(height, width),
        ))
    return tuple(results)


def _compact_ort_recognizer_logits(
    outputs: Sequence[Any],
    device_id: int,
    timer_alphabet_indices: Sequence[int] = (),
    timer_top_k: int = 3,
) -> OCRCompactRecognition:
    """Alias one real ORT CUDA output through DLPack and copy only maxima."""

    logits = _adapt_ort_cuda_tensor(outputs, device_id)
    scores, indices = logits.max(dim=2)
    # These blocking host transfers complete before the lease releases the
    # logits storage. Only [batch, time] compact arrays cross the PCIe boundary.
    timer_indices = timer_scores = None
    if timer_alphabet_indices:
        torch, _functional = _lazy_torch_runtime()
        alphabet = torch.as_tensor(
            timer_alphabet_indices, dtype=torch.int64, device=logits.device
        )
        restricted = logits.index_select(2, alphabet)
        local_scores, local_indices = restricted.topk(
            min(timer_top_k, len(timer_alphabet_indices)), dim=2
        )
        timer_indices = alphabet[local_indices].cpu().numpy()
        timer_scores = local_scores.cpu().numpy()
    return OCRCompactRecognition(
        token_indices=indices.cpu().numpy(),
        token_scores=scores.cpu().numpy(),
        timer_token_indices=timer_indices,
        timer_token_scores=timer_scores,
    )


def _compact_numpy_recognizer_logits(
    predictions: Any,
    timer_alphabet_indices: Sequence[int],
    *,
    timer_top_k: int = 3,
) -> OCRCompactRecognition:
    logits = np.asarray(predictions)
    token_indices = logits.argmax(axis=2)
    token_scores = logits.max(axis=2)
    timer_indices = timer_scores = None
    if timer_alphabet_indices:
        alphabet = np.asarray(timer_alphabet_indices, dtype=np.int64)
        restricted = logits[:, :, alphabet]
        count = min(timer_top_k, len(timer_alphabet_indices))
        local = np.argsort(restricted, axis=2)[:, :, -count:][:, :, ::-1]
        timer_indices = alphabet[local]
        timer_scores = np.take_along_axis(restricted, local, axis=2)
    return OCRCompactRecognition(
        token_indices=token_indices,
        token_scores=token_scores,
        timer_token_indices=timer_indices,
        timer_token_scores=timer_scores,
    )


def _timer_alphabet_indices(decoder: Any) -> tuple[int, ...]:
    return tuple(
        index
        for index, character in enumerate(decoder.character)
        if index == 0 or str(character) in "0123456789:."
    )


@dataclass(frozen=True, slots=True)
class OCRDeferredCrop:
    """Geometry-only crop whose pixels will be sampled from a retained tensor."""

    height: int
    width: int

    @property
    def shape(self) -> tuple[int, int, int]:
        return (self.height, self.width, 3)


def _torch_detector_tensor(
    images: Sequence[Any],
    mean: Sequence[float],
    std: Sequence[float],
) -> Any:
    """Create one BGR NCHW float32 detector tensor using torch operations.

    CPU inputs return a NumPy view over the torch-owned contiguous storage so
    the existing CPU ORT feed remains unchanged. CUDA inputs remain tensors.
    """

    if not images:
        raise ValueError("OCR detector tensor group cannot be empty")

    torch, _ = _lazy_torch_runtime()

    unwrapped = [
        image.tensor if isinstance(image, OCRFrameTensor) else image
        for image in images
    ]
    first_shape = tuple(unwrapped[0].shape)
    if any(tuple(image.shape) != first_shape for image in unwrapped):
        raise ValueError("OCR detector tensor group images must have equal shapes")

    mean_array = np.asarray(mean, dtype=np.float32)
    std_array = np.asarray(std, dtype=np.float32)
    if mean_array.shape != (3,) or std_array.shape != (3,):
        raise ValueError("OCR detector normalization requires three BGR channels")
    if np.any(std_array == 0):
        raise ValueError("OCR detector normalization standard deviation cannot be zero")

    tensors = []
    for source, value in zip(images, unwrapped, strict=True):
        tensor = (
            value
            if isinstance(value, torch.Tensor)
            else torch.from_numpy(np.asarray(value))
        )
        if isinstance(source, OCRFrameTensor) and source.channel_order == "rgb":
            tensor = tensor.flip(-1)
        tensors.append(tensor)
    device = tensors[0].device
    if any(tensor.device != device for tensor in tensors):
        raise ValueError("OCR detector tensor group images must share one device")
    batch = torch.stack(tensors).to(dtype=torch.float32)
    batch.mul_(1.0 / 255.0)
    mean_tensor = torch.as_tensor(mean_array, device=device).view(1, 1, 1, 3)
    std_tensor = torch.as_tensor(std_array, device=device).view(1, 1, 1, 3)
    batch.sub_(mean_tensor).div_(std_tensor)
    batch = batch.permute(0, 3, 1, 2).contiguous()
    return batch if batch.is_cuda else batch.numpy()


def _resize_hwc_uint8_tensor(image: Any, size: tuple[int, int]) -> Any:
    """Resize HWC uint8 with torch, retaining the source device."""
    torch, functional = _lazy_torch_runtime()

    height, width = size
    if tuple(image.shape[:2]) == (height, width):
        return image
    nchw = image.permute(2, 0, 1).unsqueeze(0).to(dtype=torch.float32)
    resized = functional.interpolate(
        nchw,
        size=(height, width),
        mode="bilinear",
        align_corners=False,
    )
    return resized.round_().clamp_(0, 255).to(dtype=torch.uint8)[0].permute(1, 2, 0)


def _prepare_scheduled_recognition_tensor(
    crops: Sequence[OCRRecognitionCrop],
    bucket_width: int,
    *,
    mode: OCRRecognitionPreprocess,
) -> Any:
    """Build one BGR NCHW float32 recognizer input on the source device."""

    if mode == "opencv":
        cv2 = _lazy_cv2()

        batch = np.zeros((len(crops), 3, 48, bucket_width), dtype=np.float32)
        for index, item in enumerate(crops):
            resized = cv2.resize(item.crop, (item.width, 48)).astype(np.float32)
            normalized = resized.transpose((2, 0, 1)) / 255.0
            normalized -= 0.5
            normalized /= 0.5
            batch[index, :, :, : item.width] = normalized
        return batch

    torch, functional = _lazy_torch_runtime()

    target_device = torch.device("cpu")
    for item in crops:
        source_tensor = getattr(item.source, "tensor", None)
        if isinstance(source_tensor, torch.Tensor) and source_tensor.is_cuda:
            target_device = source_tensor.device
            break

    prepared: list[Any | None] = [None] * len(crops)
    if mode == "torch_fused":
        fused_indices = [
            index
            for index, item in enumerate(crops)
            if isinstance(getattr(item.source, "tensor", None), torch.Tensor)
            and item.box is not None
            and item.source.tensor.device == target_device
        ]
        if fused_indices:
            fused = _torch_fused_recognition_batch(
                [crops[index] for index in fused_indices],
                output_height=48,
                output_width=bucket_width,
                device=target_device,
            )
            if len(fused_indices) == len(crops):
                return fused if fused.is_cuda else fused.numpy()
            for row, crop_index in enumerate(fused_indices):
                prepared[crop_index] = fused[row]

    for index, item in enumerate(crops):
        if prepared[index] is not None:
            continue
        source_tensor = getattr(item.source, "tensor", None)
        can_warp_source = (
            isinstance(source_tensor, torch.Tensor)
            and item.box is not None
            and source_tensor.device == target_device
        )
        if can_warp_source:
            native_h, native_w, rotated_points = _recognition_crop_geometry(item.box)
            if mode == "torch_fused":
                image = _torch_perspective_sample(
                    item.source,
                    rotated_points,
                    output_height=48,
                    output_width=item.width,
                )
            else:
                image = _torch_perspective_sample(
                    item.source,
                    rotated_points,
                    output_height=native_h,
                    output_width=native_w,
                )
                image = functional.interpolate(
                    image.unsqueeze(0),
                    size=(48, item.width),
                    mode="bilinear",
                    align_corners=False,
                    antialias=False,
                )[0]
        else:
            image = torch.as_tensor(item.crop, device=target_device)
            if image.ndim != 3 or image.shape[-1] != 3:
                raise ValueError("OCR recognition crop must be HWC with three channels")
            image = image.permute(2, 0, 1).to(dtype=torch.float32)
            image = functional.interpolate(
                image.unsqueeze(0),
                size=(48, item.width),
                mode="bilinear",
                align_corners=False,
                antialias=False,
            )[0]

        # OpenCV's uint8 perspective result saturates cubic overshoot before
        # the subsequent normalization. Match that observable boundary.
        image = image.clamp(0, 255)
        normalized = image.mul(1.0 / 255.0).sub(0.5).div(0.5)
        padded = torch.zeros(
            (3, 48, bucket_width),
            dtype=torch.float32,
            device=target_device,
        )
        padded[:, :, : item.width] = normalized
        prepared[index] = padded
    batch = torch.stack([item for item in prepared if item is not None]).contiguous()
    return batch if batch.is_cuda else batch.numpy()


def _recognition_crop_geometry(box: Any) -> tuple[int, int, np.ndarray]:
    """Return RapidOCR-compatible crop dimensions and oriented source points."""

    points = np.asarray(box, dtype=np.float32).reshape(4, 2)
    width = max(
        int(np.linalg.norm(points[0] - points[1])),
        int(np.linalg.norm(points[2] - points[3])),
        1,
    )
    height = max(
        int(np.linalg.norm(points[0] - points[3])),
        int(np.linalg.norm(points[1] - points[2])),
        1,
    )
    if height / float(width) >= 1.5:
        # Equivalent to RapidOCR's np.rot90 after the perspective warp.
        return width, height, points[[1, 2, 3, 0]]
    return height, width, points


def _torch_perspective_sample(
    source: OCRFrameTensor,
    points: np.ndarray,
    *,
    output_height: int,
    output_width: int,
) -> Any:
    """Sample one quadrilateral into CHW float32 without leaving Torch."""

    cv2 = _lazy_cv2()
    torch, functional = _lazy_torch_runtime()

    image = source.tensor
    if not isinstance(image, torch.Tensor):
        image = torch.as_tensor(image)
    if image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError("OCR recognition source must be HWC with three channels")
    destination = np.asarray(
        [
            [0.0, 0.0],
            [float(output_width), 0.0],
            [float(output_width), float(output_height)],
            [0.0, float(output_height)],
        ],
        dtype=np.float32,
    )
    # grid_sample requires destination -> source coordinates.
    transform = cv2.getPerspectiveTransform(destination, points.astype(np.float32))
    transform_tensor = torch.as_tensor(
        transform,
        dtype=torch.float32,
        device=image.device,
    )
    ys, xs = torch.meshgrid(
        torch.arange(output_height, dtype=torch.float32, device=image.device),
        torch.arange(output_width, dtype=torch.float32, device=image.device),
        indexing="ij",
    )
    homogeneous = torch.stack((xs, ys, torch.ones_like(xs)), dim=-1)
    mapped = homogeneous @ transform_tensor.T
    denominator = mapped[..., 2].clamp_min(1e-8)
    source_x = mapped[..., 0] / denominator
    source_y = mapped[..., 1] / denominator
    height, width = int(image.shape[0]), int(image.shape[1])
    normalized_x = source_x.mul(2.0 / max(width - 1, 1)).sub(1.0)
    normalized_y = source_y.mul(2.0 / max(height - 1, 1)).sub(1.0)
    grid = torch.stack((normalized_x, normalized_y), dim=-1).unsqueeze(0)
    nchw = image.permute(2, 0, 1).unsqueeze(0).to(dtype=torch.float32)
    sampled = functional.grid_sample(
        nchw,
        grid,
        mode="bicubic",
        padding_mode="border",
        align_corners=True,
    )[0]
    if source.channel_order == "rgb":
        sampled = sampled.flip(0)
    return sampled


_RECOGNITION_HOMOGENEOUS_GRIDS: dict[tuple[str, int, int], Any] = {}


def _recognition_homogeneous_grid(device: Any, height: int, width: int) -> Any:
    """Return the cached read-only (x, y, 1) destination grid for one bucket."""

    key = (str(device), height, width)
    grid = _RECOGNITION_HOMOGENEOUS_GRIDS.get(key)
    if grid is None:
        torch, _ = _lazy_torch_runtime()
        ys, xs = torch.meshgrid(
            torch.arange(height, dtype=torch.float32, device=device),
            torch.arange(width, dtype=torch.float32, device=device),
            indexing="ij",
        )
        grid = torch.stack((xs, ys, torch.ones_like(xs)), dim=-1)
        _RECOGNITION_HOMOGENEOUS_GRIDS[key] = grid
    return grid


def _torch_fused_recognition_batch(
    crops: Sequence[OCRRecognitionCrop],
    *,
    output_height: int,
    output_width: int,
    device: Any,
) -> Any:
    """Sample, normalize and pad source-backed crops with batch-wide operations.

    All per-crop metadata travels in one pinned, non-blocking upload so no
    pageable copy synchronizes the shared stream. Only the full-frame float
    conversion and ``grid_sample`` remain per source frame. Every arithmetic
    operation matches per-crop sampling element for element.
    """

    cv2 = _lazy_cv2()
    torch, functional = _lazy_torch_runtime()

    # Sources sharing a frame shape are adjacent so grid normalization can run
    # once per shape; crops are grouped by source for one grid_sample each.
    shape_groups: dict[tuple[int, int], dict[int, list[int]]] = {}
    sources: dict[int, OCRFrameTensor] = {}
    for index, item in enumerate(crops):
        image = item.source.tensor
        if image.ndim != 3 or image.shape[-1] != 3:
            raise ValueError("OCR recognition source must be HWC with three channels")
        shape = (int(image.shape[0]), int(image.shape[1]))
        shape_groups.setdefault(shape, {}).setdefault(id(image), []).append(index)
        sources[id(image)] = item.source

    count = len(crops)
    order: list[int] = []
    source_slices: list[tuple[OCRFrameTensor, int, int]] = []
    shape_slices: list[tuple[tuple[int, int], int, int]] = []
    for shape, groups in shape_groups.items():
        shape_start = len(order)
        for source_id, indices in groups.items():
            source_slices.append((sources[source_id], len(order), len(order) + len(indices)))
            order.extend(indices)
        shape_slices.append((shape, shape_start, len(order)))

    transforms = np.empty((count, 3, 3), dtype=np.float32)
    for row, index in enumerate(order):
        item = crops[index]
        _, _, points = _recognition_crop_geometry(item.box)
        destination = np.asarray(
            [
                [0.0, 0.0],
                [float(item.width), 0.0],
                [float(item.width), float(output_height)],
                [0.0, float(output_height)],
            ],
            dtype=np.float32,
        )
        # grid_sample requires destination -> source coordinates.
        transforms[row] = cv2.getPerspectiveTransform(destination, points.astype(np.float32))
    # One index_select restores caller order and converts RGB rows to BGR.
    gather = np.empty((count, 3), dtype=np.int64)
    channels = np.arange(3, dtype=np.int64)
    for row, index in enumerate(order):
        rgb = crops[index].source.channel_order == "rgb"
        gather[index] = row * 3 + (channels[::-1] if rgb else channels)
    widths = np.asarray([item.width for item in crops], dtype=np.int64)
    padding = np.arange(output_width, dtype=np.int64)[None, :] >= widths[:, None]

    gather_offset = -(-transforms.nbytes // 8) * 8
    padding_offset = gather_offset + gather.nbytes
    packed_host = np.zeros(padding_offset + padding.nbytes, dtype=np.uint8)
    packed_host[: transforms.nbytes] = transforms.reshape(-1).view(np.uint8)
    packed_host[gather_offset:padding_offset] = gather.reshape(-1).view(np.uint8)
    packed_host[padding_offset:] = padding.reshape(-1).view(np.uint8)
    packed = torch.from_numpy(packed_host)
    if torch.device(device).type == "cuda":
        packed = packed.pin_memory().to(device, non_blocking=True)
    transform_tensor = packed[: transforms.nbytes].view(torch.float32).view(count, 3, 3)
    gather_tensor = packed[gather_offset:padding_offset].view(torch.int64)
    padding_mask = packed[padding_offset:].view(torch.bool).view(count, 1, 1, output_width)

    homogeneous = _recognition_homogeneous_grid(device, output_height, output_width)
    if transform_tensor.is_cuda:
        mapped = torch.einsum("hwc,nkc->nhwk", homogeneous, transform_tensor)
    else:
        # CPU BLAS rounding varies with batch size; keep per-source shapes.
        mapped = torch.cat(
            [
                torch.einsum("hwc,nkc->nhwk", homogeneous, transform_tensor[start:stop])
                for _, start, stop in source_slices
            ]
        )
    grids = []
    for (height, width), start, stop in shape_slices:
        shape_mapped = mapped[start:stop]
        denominator = shape_mapped[..., 2].clamp_min(1e-8)
        source_x = shape_mapped[..., 0] / denominator
        source_y = shape_mapped[..., 1] / denominator
        normalized_x = source_x.mul(2.0 / max(width - 1, 1)).sub(1.0)
        normalized_y = source_y.mul(2.0 / max(height - 1, 1)).sub(1.0)
        grids.append(torch.stack((normalized_x, normalized_y), dim=-1))
    grid = grids[0] if len(grids) == 1 else torch.cat(grids)

    samples = []
    for source, start, stop in source_slices:
        nchw = source.tensor.permute(2, 0, 1).unsqueeze(0).to(dtype=torch.float32)
        samples.append(
            functional.grid_sample(
                nchw.expand(stop - start, -1, -1, -1),
                grid[start:stop],
                mode="bicubic",
                padding_mode="border",
                align_corners=True,
            )
        )
    sampled = samples[0] if len(samples) == 1 else torch.cat(samples)
    batch = sampled.reshape(count * 3, output_height, output_width).index_select(
        0, gather_tensor
    ).view(count, 3, output_height, output_width)
    # OpenCV's uint8 perspective result saturates cubic overshoot before
    # the subsequent normalization. Match that observable boundary.
    batch.clamp_(0, 255).mul_(1.0 / 255.0).sub_(0.5).div_(0.5)
    batch.masked_fill_(padding_mask, 0.0)
    return batch


def _rounded_resize_shape(height: int, width: int, ratio: float) -> tuple[int, int]:
    resized_height = int(round(int(height * ratio) / 32) * 32)
    resized_width = int(round(int(width * ratio) / 32) * 32)
    if resized_height <= 0 or resized_width <= 0:
        raise ValueError("OCR tensor resize produced a non-positive dimension")
    return resized_height, resized_width


def _prepare_tensor_detection_frame(
    image_input: OCRFrameTensor,
    backend: Any,
) -> tuple[dict[str, Any], Any, Any]:
    """Mirror RapidOCR's full-frame geometry without leaving torch/device."""
    torch, functional = _lazy_torch_runtime()
    from rapidocr.ch_ppocr_det import TextDetOutput

    image = image_input.tensor
    if not isinstance(image, torch.Tensor):
        image = torch.as_tensor(image)
    if image.ndim != 3 or image.shape[-1] != 3 or image.dtype is not torch.uint8:
        raise ValueError("OCRFrameTensor must be an HWC uint8 three-channel tensor")
    height, width = (int(image.shape[0]), int(image.shape[1]))

    ratio_h = ratio_w = 1.0
    resized = image
    maximum = max(height, width)
    if maximum > backend.max_side_len:
        ratio = float(backend.max_side_len) / maximum
        resize_shape = _rounded_resize_shape(height, width, ratio)
        resized = _resize_hwc_uint8_tensor(resized, resize_shape)
        ratio_h, ratio_w = height / resize_shape[0], width / resize_shape[1]
    current_h, current_w = int(resized.shape[0]), int(resized.shape[1])
    minimum = min(current_h, current_w)
    if minimum < backend.min_side_len:
        ratio = float(backend.min_side_len) / minimum
        resize_shape = _rounded_resize_shape(current_h, current_w, ratio)
        resized = _resize_hwc_uint8_tensor(resized, resize_shape)
        # Match RapidOCR: the second resize overwrites, rather than composes,
        # the recorded ratios.
        ratio_h, ratio_w = current_h / resize_shape[0], current_w / resize_shape[1]

    op_record: dict[str, Any] = {
        "preprocess": {"ratio_h": ratio_h, "ratio_w": ratio_w}
    }
    current_h, current_w = int(resized.shape[0]), int(resized.shape[1])
    use_limit_ratio = (
        backend.width_height_ratio != -1
        and current_w / current_h > backend.width_height_ratio
    )
    if current_h <= backend.min_height or use_limit_ratio:
        new_h = max(
            int(current_w / backend.width_height_ratio),
            backend.min_height,
        ) * 2
        padding_h = int(abs(new_h - current_h) / 2)
        nchw = resized.permute(2, 0, 1).unsqueeze(0)
        resized = functional.pad(
            nchw,
            (0, 0, padding_h, padding_h),
            value=0,
        )[0].permute(1, 2, 0)
    else:
        padding_h = 0
    op_record["padding_1"] = {"top": padding_h, "left": 0}

    detector = backend.text_det
    preprocess = detector.get_preprocess(max(int(resized.shape[0]), int(resized.shape[1])))
    det_h, det_w = int(resized.shape[0]), int(resized.shape[1])
    if preprocess.limit_type == "max":
        ratio = (
            float(preprocess.limit_side_len) / max(det_h, det_w)
            if max(det_h, det_w) > preprocess.limit_side_len
            else 1.0
        )
    else:
        ratio = (
            float(preprocess.limit_side_len) / min(det_h, det_w)
            if min(det_h, det_w) < preprocess.limit_side_len
            else 1.0
        )
    detector_shape = _rounded_resize_shape(det_h, det_w, ratio)
    detector_image = _resize_hwc_uint8_tensor(resized, detector_shape)
    if image_input.channel_order == "rgb":
        detector_image = detector_image.flip(-1)

    frame = {
        "original": None,
        "image": None,
        # Detector boxes are expressed in this pre-detector image geometry.
        # Retaining the tensor lets recognition extract those boxes without a
        # CUDA -> CPU -> CUDA round trip.
        "crop_source": OCRFrameTensor(resized, channel_order=image_input.channel_order),
        "expected_image_shape": tuple(resized.shape),
        "op_record": op_record,
        "prediction": None,
        "det": TextDetOutput(),
        "crops": [],
    }
    return frame, OCRFrameTensor(detector_image, channel_order="bgr"), preprocess


def _build_detector_tensor_groups(
    indexed_images: Sequence[tuple[int, Any, Any]],
) -> tuple[OCRPreparedTensorGroup, ...]:
    """Batch resized images by exact geometry and normalization in stable order."""

    groups: dict[
        tuple[tuple[int, ...], tuple[float, ...], tuple[float, ...]],
        list[tuple[int, Any]],
    ] = {}
    parameters: dict[
        tuple[tuple[int, ...], tuple[float, ...], tuple[float, ...]],
        tuple[Sequence[float], Sequence[float]],
    ] = {}
    for frame_index, image, preprocess in indexed_images:
        image_value = image.tensor if isinstance(image, OCRFrameTensor) else image
        device_key = str(getattr(image_value, "device", "cpu"))
        channel_order = (
            image.channel_order if isinstance(image, OCRFrameTensor) else "bgr"
        )
        key = (
            tuple(image_value.shape),
            device_key,
            channel_order,
            tuple(float(value) for value in preprocess.mean),
            tuple(float(value) for value in preprocess.std),
        )
        groups.setdefault(key, []).append((frame_index, image))
        parameters.setdefault(key, (preprocess.mean, preprocess.std))

    return tuple(
        OCRPreparedTensorGroup(
            frame_indices=tuple(frame_index for frame_index, _image in group),
            tensor=_torch_detector_tensor(
                [image for _frame_index, image in group],
                parameters[key][0],
                parameters[key][1],
            ),
        )
        for key, group in groups.items()
    )


@dataclass(slots=True)
class OCRCropClassification:
    """Classifier output reusable by full-frame and auxiliary crop requests."""

    images: list[Any]
    cls_result: Any
    cls_seconds: float


class OCREngine(Protocol):
    def run(
        self,
        image_array: Any,
        image_name: str,
        *,
        model_preset: OCRModelPreset | None = None,
    ) -> OCRRun:
        ...

    def run_batch(
        self,
        image_arrays: Sequence[Any],
        image_names: Sequence[str],
        *,
        model_preset: OCRModelPreset | None = None,
    ) -> tuple[OCRRun, ...]:
        ...

    def prepare_detection_batch(
        self,
        image_arrays: Sequence[Any],
        image_names: Sequence[str],
        *,
        model_preset: OCRModelPreset | None = None,
    ) -> OCRPreparedBatch:
        ...

    def infer_detection_batch(
        self,
        prepared: OCRPreparedBatch,
        *,
        model_preset: OCRModelPreset | None = None,
    ) -> OCRDetectedBatch:
        ...

    def materialize_detection_batch(
        self,
        prepared: OCRPreparedBatch,
        image_arrays: Sequence[Any],
        *,
        model_preset: OCRModelPreset | None = None,
    ) -> None:
        ...

    def postprocess_detection_batch(
        self,
        detected: OCRDetectedBatch,
        *,
        model_preset: OCRModelPreset | None = None,
    ) -> OCRCropBatch:
        ...

    def classify_crop_batch(
        self,
        crops: OCRCropBatch,
        *,
        model_preset: OCRModelPreset | None = None,
    ) -> OCRClassifiedBatch:
        ...

    def recognize_crop_batch(
        self,
        classified: OCRClassifiedBatch,
        *,
        model_preset: OCRModelPreset | None = None,
    ) -> OCRRecognizedBatch:
        ...

    def split_recognition_batch(
        self,
        classified: OCRClassifiedBatch,
        *,
        model_preset: OCRModelPreset | None = None,
    ) -> tuple[OCRRecognitionCrop, ...]:
        ...

    def recognize_scheduled_crops(
        self,
        crops: Sequence[OCRRecognitionCrop],
        *,
        bucket_width: int,
        model_preset: OCRModelPreset | None = None,
    ) -> tuple[OCRRecognitionResult, ...]:
        ...

    def infer_scheduled_crops(
        self,
        crops: Sequence[OCRRecognitionCrop],
        *,
        bucket_width: int,
        model_preset: OCRModelPreset | None = None,
    ) -> OCRRecognitionInference:
        ...

    def decode_scheduled_recognition(
        self,
        inference: OCRRecognitionInference,
        *,
        model_preset: OCRModelPreset | None = None,
    ) -> tuple[OCRRecognitionResult, ...]:
        ...

    def merge_recognition_batch(
        self,
        classified: OCRClassifiedBatch,
        results: Sequence[OCRRecognitionResult],
        *,
        rec_seconds: float,
        model_preset: OCRModelPreset | None = None,
    ) -> OCRRecognizedBatch:
        ...

    def assemble_ocr_batch(
        self,
        recognized: OCRRecognizedBatch,
        *,
        model_preset: OCRModelPreset | None = None,
    ) -> tuple[OCRRun, ...]:
        ...

    @property
    def classification_enabled(self) -> bool:
        ...

    @property
    def recognition_batch_size(self) -> int:
        ...

    def classify_crops(
        self,
        crops: Sequence[Any],
        *,
        model_preset: OCRModelPreset | None = None,
    ) -> OCRCropClassification:
        ...

    def recognize_classified_crops(
        self,
        classified: OCRCropClassification,
        *,
        model_preset: OCRModelPreset | None = None,
    ) -> list[OCRLine]:
        ...

    def detect_text(
        self,
        image_array: Any,
        *,
        model_preset: OCRModelPreset | None = None,
    ) -> list[list[list[float]]]:
        ...

    def recognize_crops(
        self,
        crops: list[Any],
        profile: RecognitionProfile = "default",
        *,
        model_preset: OCRModelPreset | None = None,
    ) -> list[OCRLine]:
        ...

    def recognize_timer_crops(
        self,
        crops: Sequence[Any],
        *,
        timer_max_ms: int,
        model_preset: OCRModelPreset | None = None,
    ) -> tuple[tuple[TimerCTCCandidate, ...], ...]:
        ...


def resolve_ocr_backend_config(
    config: OCRBackendConfig | None = None,
    *,
    model_preset: OCRModelPreset | None = None,
) -> OCRBackendConfig:
    resolved = config or OCRBackendConfig()
    if model_preset not in (None, "mobile"):
        raise ValueError("The server OCR preset has been removed; use mobile OCR")
    return resolved


def _resolve_rapidocr_model_path(
    config: OCRBackendConfig,
    preset: OCRModelPreset,
    component: Literal["det", "cls", "rec"],
) -> Path:
    """Resolve and validate one default RapidOCR ONNX model without loading it."""
    import rapidocr
    from rapidocr.inference_engine.base import FileInfo, InferSession
    from rapidocr.utils.download_file import DownloadFile, DownloadFileInput
    from rapidocr.utils.log import logger as rapidocr_logger
    from rapidocr.utils.typings import (
        EngineType,
        LangCls,
        LangDet,
        LangRec,
        ModelType,
        OCRVersion,
        TaskType,
    )

    component_settings: dict[str, tuple[str, str, Any, Any]] = {
        "det": (config.det_ocr_version, config.det_lang, TaskType.DET, LangDet),
        "cls": (config.cls_ocr_version, config.cls_lang, TaskType.CLS, LangCls),
        "rec": (config.rec_ocr_version, config.rec_lang, TaskType.REC, LangRec),
    }
    ocr_version, lang, task_type, lang_type = component_settings[component]
    file_info = FileInfo(
        engine_type=EngineType.ONNXRUNTIME,
        ocr_version=_map_enum(ocr_version, OCRVersion, "ocr_version"),
        task_type=task_type,
        lang_type=_map_enum(lang, lang_type, "lang_type"),
        model_type=_map_enum(preset, ModelType, "model_type"),
    )
    model_info = InferSession.get_model_url(file_info)
    package_file = getattr(rapidocr, "__file__", None)
    if package_file is None:
        raise RuntimeError("Unable to resolve the RapidOCR package directory")
    model_root = Path(package_file).resolve().parent / "models"
    model_root.mkdir(parents=True, exist_ok=True)
    model_path = model_root / Path(model_info["model_dir"]).name
    DownloadFile.run(
        DownloadFileInput(
            file_url=model_info["model_dir"],
            sha256=model_info.get("SHA256"),
            save_path=model_path,
            logger=rapidocr_logger,
        )
    )
    return model_path.resolve()


def create_ocr_engine(
    config: OCRBackendConfig | None = None,
    *,
    model_preset: OCRModelPreset | None = None,
) -> OCREngine:
    return OnDemandOCREngine(base_config=config, default_model_preset=model_preset)


def _build_fixed_ocr_engine(config: OCRBackendConfig) -> OCREngine:
    if config.backend != "rapidocr":
        raise ValueError(f"Unsupported OCR backend: {config.backend}")
    return RapidOCREngine(config)


class OnDemandOCREngine:
    def __init__(
        self,
        *,
        base_config: OCRBackendConfig | None = None,
        default_model_preset: OCRModelPreset | None = None,
        engine_builder: Callable[[OCRBackendConfig], OCREngine] | None = None,
    ):
        self._base_config = base_config or OCRBackendConfig()
        self._default_model_preset = default_model_preset
        self._engine_builder = engine_builder or _build_fixed_ocr_engine
        self._active_config: OCRBackendConfig | None = None
        self._active_engine: OCREngine | None = None
        self._profiler: PipelineProfiler | None = None

    def configure_profiler(self, profiler: PipelineProfiler | None) -> None:
        """Forward tracing to the lazily created fixed-preset engine."""

        self._profiler = profiler
        active = self._active_engine
        configure = getattr(active, "configure_profiler", None)
        if callable(configure):
            configure(profiler)

    def run(
        self,
        image_array: Any,
        image_name: str,
        *,
        model_preset: OCRModelPreset | None = None,
    ) -> OCRRun:
        return self._get_engine(model_preset=model_preset).run(image_array, image_name)

    def run_batch(
        self,
        image_arrays: Sequence[Any],
        image_names: Sequence[str],
        *,
        model_preset: OCRModelPreset | None = None,
    ) -> tuple[OCRRun, ...]:
        return self._get_engine(model_preset=model_preset).run_batch(
            image_arrays,
            image_names,
        )

    def prepare_detection_batch(
        self,
        image_arrays: Sequence[Any],
        image_names: Sequence[str],
        *,
        model_preset: OCRModelPreset | None = None,
    ) -> OCRPreparedBatch:
        return self._get_engine(
            model_preset=model_preset
        ).prepare_detection_batch(image_arrays, image_names)

    def infer_detection_batch(
        self,
        prepared: OCRPreparedBatch,
        *,
        model_preset: OCRModelPreset | None = None,
    ) -> OCRDetectedBatch:
        return self._get_engine(
            model_preset=model_preset
        ).infer_detection_batch(prepared)

    def materialize_detection_batch(
        self,
        prepared: OCRPreparedBatch,
        image_arrays: Sequence[Any],
        *,
        model_preset: OCRModelPreset | None = None,
    ) -> None:
        self._get_engine(
            model_preset=model_preset
        ).materialize_detection_batch(prepared, image_arrays)

    def postprocess_detection_batch(
        self,
        detected: OCRDetectedBatch,
        *,
        model_preset: OCRModelPreset | None = None,
    ) -> OCRCropBatch:
        return self._get_engine(
            model_preset=model_preset
        ).postprocess_detection_batch(detected)

    def classify_crop_batch(
        self,
        crops: OCRCropBatch,
        *,
        model_preset: OCRModelPreset | None = None,
    ) -> OCRClassifiedBatch:
        return self._get_engine(
            model_preset=model_preset
        ).classify_crop_batch(crops)

    def recognize_crop_batch(
        self,
        classified: OCRClassifiedBatch,
        *,
        model_preset: OCRModelPreset | None = None,
    ) -> OCRRecognizedBatch:
        return self._get_engine(
            model_preset=model_preset
        ).recognize_crop_batch(classified)

    def split_recognition_batch(
        self,
        classified: OCRClassifiedBatch,
        *,
        model_preset: OCRModelPreset | None = None,
    ) -> tuple[OCRRecognitionCrop, ...]:
        return self._get_engine(
            model_preset=model_preset
        ).split_recognition_batch(classified)

    def recognize_scheduled_crops(
        self,
        crops: Sequence[OCRRecognitionCrop],
        *,
        bucket_width: int,
        model_preset: OCRModelPreset | None = None,
    ) -> tuple[OCRRecognitionResult, ...]:
        return self._get_engine(
            model_preset=model_preset
        ).recognize_scheduled_crops(crops, bucket_width=bucket_width)

    def infer_scheduled_crops(
        self,
        crops: Sequence[OCRRecognitionCrop],
        *,
        bucket_width: int,
        model_preset: OCRModelPreset | None = None,
    ) -> OCRRecognitionInference:
        return self._get_engine(
            model_preset=model_preset
        ).infer_scheduled_crops(crops, bucket_width=bucket_width)

    def decode_scheduled_recognition(
        self,
        inference: OCRRecognitionInference,
        *,
        model_preset: OCRModelPreset | None = None,
    ) -> tuple[OCRRecognitionResult, ...]:
        return self._get_engine(
            model_preset=model_preset
        ).decode_scheduled_recognition(inference)

    def merge_recognition_batch(
        self,
        classified: OCRClassifiedBatch,
        results: Sequence[OCRRecognitionResult],
        *,
        rec_seconds: float,
        model_preset: OCRModelPreset | None = None,
    ) -> OCRRecognizedBatch:
        return self._get_engine(
            model_preset=model_preset
        ).merge_recognition_batch(classified, results, rec_seconds=rec_seconds)

    def assemble_ocr_batch(
        self,
        recognized: OCRRecognizedBatch,
        *,
        model_preset: OCRModelPreset | None = None,
    ) -> tuple[OCRRun, ...]:
        return self._get_engine(
            model_preset=model_preset
        ).assemble_ocr_batch(recognized)

    @property
    def config(self) -> OCRBackendConfig:
        """Expose the selected backend policy without constructing sessions."""
        return self._base_config

    @property
    def classification_enabled(self) -> bool:
        """Report whether ``classify_crops`` would do any work.

        Answered without forcing an engine build: the resolved per-preset config
        only ever overrides model types, so ``use_cls`` is preset-invariant. When
        an engine is already live its own live flag wins.
        """

        active = self._active_engine
        if active is not None:
            return bool(getattr(active, "classification_enabled", True))
        return bool(self._base_config.use_cls)

    @property
    def recognition_batch_size(self) -> int:
        active = self._active_engine
        if active is not None:
            return int(getattr(active, "recognition_batch_size", self._base_config.rec_batch_num))
        return self._base_config.rec_batch_num

    def classify_crops(
        self,
        crops: Sequence[Any],
        *,
        model_preset: OCRModelPreset | None = None,
    ) -> OCRCropClassification:
        return self._get_engine(model_preset=model_preset).classify_crops(crops)

    def recognize_classified_crops(
        self,
        classified: OCRCropClassification,
        *,
        model_preset: OCRModelPreset | None = None,
    ) -> list[OCRLine]:
        return self._get_engine(
            model_preset=model_preset
        ).recognize_classified_crops(classified)

    def detect_text(
        self,
        image_array: Any,
        *,
        model_preset: OCRModelPreset | None = None,
    ) -> list[list[list[float]]]:
        return self._get_engine(model_preset=model_preset).detect_text(image_array)

    def recognize_crops(
        self,
        crops: list[Any],
        profile: RecognitionProfile = "default",
        *,
        model_preset: OCRModelPreset | None = None,
    ) -> list[OCRLine]:
        return self._get_engine(model_preset=model_preset).recognize_crops(crops, profile=profile)

    def recognize_timer_crops(
        self,
        crops: Sequence[Any],
        *,
        timer_max_ms: int,
        model_preset: OCRModelPreset | None = None,
    ) -> tuple[tuple[TimerCTCCandidate, ...], ...]:
        return self._get_engine(model_preset=model_preset).recognize_timer_crops(
            crops,
            timer_max_ms=timer_max_ms,
        )

    def unload(self) -> None:
        active_engine = self._active_engine
        self._active_config = None
        self._active_engine = None
        close = getattr(active_engine, "close", None)
        if callable(close):
            close()
        del active_engine
        gc.collect()

    def _get_engine(self, *, model_preset: OCRModelPreset | None) -> OCREngine:
        resolved = resolve_ocr_backend_config(
            self._base_config,
            model_preset=self._default_model_preset if model_preset is None else model_preset,
        )
        if self._active_engine is None or self._active_config != resolved:
            self.unload()
            self._active_engine = self._engine_builder(resolved)
            configure = getattr(self._active_engine, "configure_profiler", None)
            if callable(configure):
                configure(self._profiler)
            self._active_config = resolved
        return self._active_engine


def build_rapidocr_params(config: OCRBackendConfig) -> dict[str, object]:
    from rapidocr import LangCls, LangDet, LangRec, ModelType, OCRVersion

    use_cuda = _resolve_cuda_enabled(config)
    return {
        "Global.log_level": config.log_level,
        "Global.use_cls": config.use_cls,
        "EngineConfig.onnxruntime.use_cuda": use_cuda,
        "EngineConfig.onnxruntime.cuda_ep_cfg.device_id": config.cuda_device_id,
        "Det.lang_type": _map_enum(config.det_lang, LangDet, "det_lang"),
        "Det.ocr_version": _map_enum(config.det_ocr_version, OCRVersion, "det_ocr_version"),
        "Det.model_type": _map_enum(config.det_model_type, ModelType, "det_model_type"),
        "Cls.lang_type": _map_enum(config.cls_lang, LangCls, "cls_lang"),
        "Cls.ocr_version": _map_enum(config.cls_ocr_version, OCRVersion, "cls_ocr_version"),
        "Cls.model_type": _map_enum(config.cls_model_type, ModelType, "cls_model_type"),
        "Cls.cls_batch_num": config.cls_batch_num,
        "Rec.lang_type": _map_enum(config.rec_lang, LangRec, "rec_lang"),
        "Rec.ocr_version": _map_enum(config.rec_ocr_version, OCRVersion, "rec_ocr_version"),
        "Rec.model_type": _map_enum(config.rec_model_type, ModelType, "rec_model_type"),
        "Rec.rec_batch_num": config.rec_batch_num,
    }


class RapidOCREngine:
    def __init__(
        self,
        config: OCRBackendConfig,
        *,
        profiler: PipelineProfiler | None = None,
    ):
        from rapidocr import RapidOCR

        self.config = config
        self._profiler = profiler
        self._shape_log_context = threading.local()
        self._engine = RapidOCR(params=build_rapidocr_params(config))
        self._ort_bindings = _bind_rapidocr_ort_sessions(self._engine, config)
        rec_binding = self._ort_bindings.get("rec")
        rec_max_input_width = (
            _RAPIDOCR_REC_TENSORRT_MAX_WIDTH
            if rec_binding is not None
            and rec_binding.active_providers
            and rec_binding.active_providers[0] == "TensorrtExecutionProvider"
            else None
        )
        _install_ocr_shape_logging(
            self._engine,
            context_provider=self._current_shape_log_context,
            profiler_provider=lambda: self._profiler,
            rec_max_input_width=rec_max_input_width,
        )
        self._log_execution_providers()

    def configure_profiler(self, profiler: PipelineProfiler | None) -> None:
        """Enable optional bounded tracing for existing OCR session wrappers."""

        self._profiler = profiler

    def run(
        self,
        image_array: Any,
        image_name: str,
        *,
        model_preset: OCRModelPreset | None = None,
    ) -> OCRRun:
        _validate_fixed_engine_model_preset(self.config, model_preset)
        started = time.perf_counter()
        previous_context = self._push_shape_log_context(image_name)
        try:
            result = self._engine(image_array)
        finally:
            self._pop_shape_log_context(previous_context)
        wall_ms = (time.perf_counter() - started) * 1000.0
        component_times = list(getattr(result, "elapse_list", []) or [])
        component_times.extend([None] * (3 - len(component_times)))
        det_ms, cls_ms, rec_ms = [
            float(value) * 1000.0 if value is not None else 0.0
            for value in component_times[:3]
        ]
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "OCR frame timing image=%s lines=%d det_ms=%.3f cls_ms=%.3f "
                "rec_ms=%.3f backend_total_ms=%.3f wall_ms=%.3f",
                image_name,
                len(_coerce_sequence(getattr(result, "txts", None))),
                det_ms,
                cls_ms,
                rec_ms,
                det_ms + cls_ms + rec_ms,
                wall_ms,
            )
        dump = _build_dump(image_name, result)
        return OCRRun(
            dump=dump,
            _write_visualization=lambda output_path: result.vis(str(output_path)),
        )

    def close(self) -> None:
        """Break RapidOCR wrapper cycles before releasing native ORT sessions."""

        engine = self._engine
        bindings = self._ort_bindings
        self._engine = None
        self._ort_bindings = {}
        sessions: list[Any] = []
        for component in (
            getattr(engine, "text_rec", None),
            getattr(engine, "text_cls", None),
            getattr(engine, "text_det", None),
        ):
            wrapper = getattr(component, "session", None)
            session = getattr(wrapper, "session", None)
            if isinstance(session, _ShapeLoggingOrtSession):
                session._context_provider = lambda: None
                native_session = session._session
                session._session = None
                wrapper.session = None
                sessions.append(native_session)
            elif session is not None:
                wrapper.session = None
                sessions.append(session)
        bindings.clear()
        del bindings, engine
        while sessions:
            sessions.pop()
        gc.collect()

    def run_batch(
        self,
        image_arrays: Sequence[Any],
        image_names: Sequence[str],
        *,
        model_preset: OCRModelPreset | None = None,
    ) -> tuple[OCRRun, ...]:
        """Synchronously compose the staged OCR API for compatibility callers."""

        started = time.perf_counter()
        prepared = self.prepare_detection_batch(
            image_arrays,
            image_names,
            model_preset=model_preset,
        )
        detected = self.infer_detection_batch(
            prepared,
            model_preset=model_preset,
        )
        crops = self.postprocess_detection_batch(
            detected,
            model_preset=model_preset,
        )
        classified = self.classify_crop_batch(
            crops,
            model_preset=model_preset,
        )
        recognized = self.recognize_crop_batch(
            classified,
            model_preset=model_preset,
        )
        results = self.assemble_ocr_batch(
            recognized,
            model_preset=model_preset,
        )
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "OCR batch timing frames=%d lines=%d det_ms=%.3f cls_ms=%.3f "
                "rec_ms=%.3f wall_ms=%.3f",
                len(results),
                sum(run.dump.line_count for run in results),
                detected.det_seconds * 1000.0,
                classified.cls_seconds * 1000.0,
                recognized.rec_seconds * 1000.0,
                (time.perf_counter() - started) * 1000.0,
            )
        return results

    def prepare_detection_batch(
        self,
        image_arrays: Sequence[Any],
        image_names: Sequence[str],
        *,
        model_preset: OCRModelPreset | None = None,
    ) -> OCRPreparedBatch:
        """Prepare full frames without invoking a model.

        Tensor-backed frames stay on their source device through detector
        preprocessing. CPU scene/crop images are hydrated after inference.
        """

        _validate_fixed_engine_model_preset(self.config, model_preset)
        if len(image_arrays) != len(image_names):
            raise ValueError("OCR batch images and names must have equal lengths")
        if len(image_arrays) > self.config.det_batch_num:
            raise ValueError(
                "OCR batch exceeds configured detection batch size "
                f"{self.config.det_batch_num}: {len(image_arrays)}"
            )

        from rapidocr.ch_ppocr_det import TextDetOutput
        from rapidocr.utils.process_img import apply_vertical_padding

        frames: list[dict[str, Any]] = []
        resized_images: list[tuple[int, Any, Any]] = []
        for frame_index, image_array in enumerate(image_arrays):
            if isinstance(image_array, OCRFrameTensor):
                frame, resized, preprocess = _prepare_tensor_detection_frame(
                    image_array,
                    self._engine,
                )
                frames.append(frame)
                resized_images.append((frame_index, resized, preprocess))
                continue
            original = self._engine.load_img(image_array)
            image, op_record = self._engine.preprocess_img(original)
            image, op_record = apply_vertical_padding(
                image,
                op_record,
                self._engine.width_height_ratio,
                self._engine.min_height,
            )
            detector = self._engine.text_det
            preprocess = detector.get_preprocess(
                max(image.shape[0], image.shape[1])
            )
            resized = preprocess.resize(image)
            frames.append(
                {
                    "original": original,
                    "image": image,
                    "op_record": op_record,
                    "prediction": None,
                    "det": TextDetOutput(),
                    "crops": [],
                }
            )
            if resized is not None:
                resized_images.append((frame_index, resized, preprocess))
        return OCRPreparedBatch(
            tuple(str(name) for name in image_names),
            frames,
            _build_detector_tensor_groups(resized_images),
        )

    def materialize_detection_batch(
        self,
        prepared: OCRPreparedBatch,
        image_arrays: Sequence[Any],
        *,
        model_preset: OCRModelPreset | None = None,
    ) -> None:
        """Hydrate CPU BGR images after tensor-resident detector inference."""
        _validate_fixed_engine_model_preset(self.config, model_preset)
        if len(image_arrays) != len(prepared.frames):
            raise ValueError("OCR materialization image count differs from prepared frames")

        from rapidocr.utils.process_img import apply_vertical_padding

        for item, image_array in zip(prepared.frames, image_arrays, strict=True):
            if item["image"] is not None:
                continue
            original = self._engine.load_img(image_array)
            image, op_record = self._engine.preprocess_img(original)
            image, op_record = apply_vertical_padding(
                image,
                op_record,
                self._engine.width_height_ratio,
                self._engine.min_height,
            )
            expected_shape = tuple(item.pop("expected_image_shape"))
            if tuple(image.shape) != expected_shape:
                raise ValueError(
                    "GPU and CPU OCR frame preparation geometry differed: "
                    f"gpu={expected_shape}, cpu={tuple(image.shape)}"
                )
            item["original"] = original
            item["image"] = image
            item["op_record"] = op_record

    def infer_detection_batch(
        self,
        prepared: OCRPreparedBatch,
        *,
        model_preset: OCRModelPreset | None = None,
    ) -> OCRDetectedBatch:
        """Invoke only the detector session for one prepared frame envelope."""

        _validate_fixed_engine_model_preset(self.config, model_preset)
        import numpy as np

        started = time.perf_counter()
        detector = self._engine.text_det
        previous_context = self._push_shape_log_context(
            _ocr_batch_context(prepared.image_names, "det")
        )
        try:
            for group in prepared.tensor_groups:
                tensor = group.tensor
                if bool(getattr(tensor, "is_cuda", False)):
                    det_binding = getattr(self, "_ort_bindings", {}).get("det")
                    if det_binding is None:
                        raise RuntimeError(
                            "CUDA OCR detector tensor requires a bound ORT detector session"
                        )
                    original_shapes = tuple(
                        (
                            tuple(prepared.frames[frame_index]["image"].shape[:2])
                            if prepared.frames[frame_index]["image"] is not None
                            else tuple(
                                prepared.frames[frame_index]["expected_image_shape"][:2]
                            )
                        )
                        for frame_index in group.frame_indices
                    )
                    try:
                        # The offline detector intentionally submits two ordered
                        # calls. Wait for the preceding batch's bounded lease
                        # instead of failing or retaining a second full map.
                        with self._profile_bound_ort_run("detector", tensor):
                            lease = det_binding.run_torch_input_cuda_outputs(
                                tensor,
                                wait_for_output_lease=True,
                            )
                        if self.config.det_postprocess == "torch_ccl":
                            with profile_span(
                                getattr(self, "_profiler", None), "model",
                                "model.ocr.detector.output_compact",
                                {"batch_size": len(group.frame_indices),
                                 "postprocess": "torch_ccl"},
                            ):
                                predictions = lease.compact(
                                    lambda outputs, device_id: _compact_ort_detector_ccl(
                                        outputs, device_id, detector, original_shapes,
                                    )
                                )
                        else:
                            with profile_span(
                                getattr(self, "_profiler", None),
                                "model",
                                "model.ocr.detector.output_compact",
                                {"batch_size": len(group.frame_indices)},
                            ):
                                # Only thresholding and one host transfer run under
                                # the lease; contours and scoring follow its release.
                                host_maps = lease.compact(
                                    lambda outputs, device_id: _compact_ort_detector_to_host(
                                        outputs,
                                        device_id,
                                        detector,
                                        len(original_shapes),
                                    )
                                )
                            try:
                                with profile_span(
                                    getattr(self, "_profiler", None),
                                    "model",
                                    "model.ocr.detector.boxes_cpu",
                                    {"batch_size": len(group.frame_indices)},
                                ):
                                    predictions = _detector_results_from_host_maps(
                                        host_maps,
                                        detector,
                                        original_shapes,
                                    )
                            finally:
                                host_maps.release()
                    except _CudaOutputAdaptationUnsupported:
                        # Unsupported ORT/DLPack adapters rerun through the
                        # established full-map CPU output path. The failed lease
                        # has already released its exclusive device buffers.
                        with self._profile_bound_ort_run(
                            "detector_fallback", tensor
                        ):
                            outputs = det_binding.run_torch_input(tensor)
                        if not outputs:
                            raise RuntimeError(
                                "OCR detector ORT session returned no outputs"
                            )
                        predictions = np.asarray(outputs[0])
                    if logger.isEnabledFor(logging.DEBUG):
                        logger.debug(
                            "OCR detector used CUDA pointer binding shape=%s device=%s",
                            tuple(tensor.shape),
                            tensor.device,
                        )
                else:
                    predictions = np.asarray(detector.session(tensor))
                if len(predictions) != len(group.frame_indices):
                    raise ValueError(
                        "OCR detector returned a different batch size: "
                        f"expected {len(group.frame_indices)}, got "
                        f"{getattr(predictions, 'shape', len(predictions))}"
                    )
                for batch_index, frame_index in enumerate(group.frame_indices):
                    prepared.frames[frame_index]["prediction"] = (
                        predictions[batch_index]
                        if isinstance(predictions, tuple)
                        else predictions[batch_index : batch_index + 1]
                    )
        finally:
            self._pop_shape_log_context(previous_context)
        return OCRDetectedBatch(prepared, time.perf_counter() - started)

    def postprocess_detection_batch(
        self,
        detected: OCRDetectedBatch,
        *,
        model_preset: OCRModelPreset | None = None,
    ) -> OCRCropBatch:
        """Postprocess detector maps and copy crops in stable frame/box order."""

        _validate_fixed_engine_model_preset(self.config, model_preset)
        from rapidocr.ch_ppocr_det import TextDetOutput

        detector = self._engine.text_det
        for item in detected.prepared.frames:
            prediction = item["prediction"]
            if prediction is None:
                continue
            image = item["image"]
            if isinstance(prediction, OCRCompactDetectionResult):
                boxes, scores = prediction.boxes, list(prediction.scores)
            else:
                boxes, scores = detector.postprocess_op(
                    prediction,
                    image.shape[:2],
                )
            if len(boxes) < 1:
                continue
            boxes = detector.sorted_boxes(boxes)
            item["det"] = TextDetOutput(
                img=image,
                boxes=boxes,
                scores=scores,
            )
            defer_tensor_crops = (
                self.config.rec_preprocess != "opencv"
                and item.get("crop_source") is not None
                and not self.classification_enabled
                and not self._engine.return_word_box
            )
            if defer_tensor_crops:
                item["crops"] = [
                    OCRDeferredCrop(height=height, width=width)
                    for box in boxes
                    for height, width, _points in [_recognition_crop_geometry(box)]
                ]
            else:
                item["crops"] = self._engine.crop_text_regions(image, boxes)

        crop_counts = tuple(
            len(item["crops"]) for item in detected.prepared.frames
        )
        return OCRCropBatch(
            detected,
            crop_counts,
            [
                crop
                for item in detected.prepared.frames
                for crop in item["crops"]
            ],
        )

    def classify_crop_batch(
        self,
        crops: OCRCropBatch,
        *,
        model_preset: OCRModelPreset | None = None,
    ) -> OCRClassifiedBatch:
        """Invoke only the text classifier for one finite crop envelope."""

        previous_context = self._push_shape_log_context(
            _ocr_batch_context(
                crops.detected.prepared.image_names,
                "cls",
            )
        )
        try:
            output = self.classify_crops(
                crops.crops,
                model_preset=model_preset,
            )
        finally:
            self._pop_shape_log_context(previous_context)
        return OCRClassifiedBatch(
            crops,
            output.images,
            output.cls_result,
            output.cls_seconds,
        )

    def recognize_crop_batch(
        self,
        classified: OCRClassifiedBatch,
        *,
        model_preset: OCRModelPreset | None = None,
    ) -> OCRRecognizedBatch:
        """Invoke only the text recognizer for one finite crop envelope."""

        _validate_fixed_engine_model_preset(self.config, model_preset)
        rec_result: Any = None
        started = time.perf_counter()
        previous_context = self._push_shape_log_context(
            _ocr_batch_context(
                classified.crop_batch.detected.prepared.image_names,
                "rec",
            )
        )
        try:
            if classified.classified_crops and self._engine.use_rec:
                rec_result = self._engine.recognize_txt(
                    classified.classified_crops
                )
        finally:
            self._pop_shape_log_context(previous_context)
        return OCRRecognizedBatch(
            classified,
            rec_result,
            time.perf_counter() - started,
        )

    def split_recognition_batch(
        self,
        classified: OCRClassifiedBatch,
        *,
        model_preset: OCRModelPreset | None = None,
    ) -> tuple[OCRRecognitionCrop, ...]:
        """Expose stable crop work without tying recognition to a detector envelope."""

        _validate_fixed_engine_model_preset(self.config, model_preset)
        crop_batch = classified.crop_batch
        frames = crop_batch.detected.prepared.frames
        items: list[OCRRecognitionCrop] = []
        crop_offset = 0
        for frame, crop_count in zip(frames, crop_batch.crop_counts, strict=True):
            boxes = _coerce_sequence(getattr(frame.get("det"), "boxes", None))
            source = frame.get("crop_source") if not self.classification_enabled else None
            for local_index in range(crop_count):
                crop = classified.classified_crops[crop_offset + local_index]
                height, width = (int(crop.shape[0]), int(crop.shape[1]))
                ratio = width / float(max(height, 1))
                content_width = min(
                    _RAPIDOCR_REC_TENSORRT_MAX_WIDTH,
                    max(1, int(math.ceil(48 * ratio))),
                )
                items.append(
                    OCRRecognitionCrop(
                        crop=crop,
                        source=source,
                        box=(boxes[local_index] if local_index < len(boxes) else None),
                        width=content_width,
                        aspect_ratio=ratio,
                        source_width=(
                            int(source.tensor.shape[1])
                            if source is not None
                            else None
                        ),
                        pixel_width=width,
                    )
                )
            crop_offset += crop_count
        if crop_offset != len(classified.classified_crops):
            raise ValueError("OCR crop counts differ from classified crop count")
        return tuple(items)

    def recognize_scheduled_crops(
        self,
        crops: Sequence[OCRRecognitionCrop],
        *,
        bucket_width: int,
        model_preset: OCRModelPreset | None = None,
    ) -> tuple[OCRRecognitionResult, ...]:
        """Synchronously compose inference/compaction and CPU CTC decoding."""

        inference = self.infer_scheduled_crops(
            crops,
            bucket_width=bucket_width,
            model_preset=model_preset,
        )
        return self.decode_scheduled_recognition(
            inference,
            model_preset=model_preset,
        )

    def infer_scheduled_crops(
        self,
        crops: Sequence[OCRRecognitionCrop],
        *,
        bucket_width: int,
        model_preset: OCRModelPreset | None = None,
    ) -> OCRRecognitionInference:
        """Run recognition and return CPU-owned data suitable for later decoding."""

        _validate_fixed_engine_model_preset(self.config, model_preset)
        if not crops:
            return OCRRecognitionInference(None, (), bucket_width / 48.0)
        if bucket_width < max(crop.width for crop in crops):
            raise ValueError("OCR recognition bucket is narrower than one of its crops")
        tensor = _prepare_scheduled_recognition_tensor(
            crops,
            bucket_width,
            mode=self.config.rec_preprocess,
        )
        text_rec = self._engine.text_rec
        if bool(getattr(tensor, "is_cuda", False)):
            binding = getattr(self, "_ort_bindings", {}).get("rec")
            if binding is None:
                raise RuntimeError("CUDA OCR recognition tensor requires a bound ORT session")
            try:
                with self._profile_bound_ort_run("recognizer", tensor):
                    lease = binding.run_torch_input_cuda_outputs(tensor)
                with profile_span(
                    getattr(self, "_profiler", None),
                    "model",
                    "model.ocr.recognizer.output_compact",
                    {"batch_size": len(crops), "width_bucket": bucket_width},
                ):
                    predictions = lease.compact(_compact_ort_recognizer_logits)
            except _CudaOutputAdaptationUnsupported:
                # Pinned/older ORT builds without a verified DLPack bridge retain
                # the established synchronous CPU-output inference path.
                with self._profile_bound_ort_run("recognizer_fallback", tensor):
                    outputs = binding.run_torch_input(tensor)
                if not outputs:
                    raise RuntimeError("OCR recognizer ORT session returned no outputs")
                predictions = np.asarray(outputs[0])
        else:
            predictions = np.asarray(text_rec.session(np.asarray(tensor)))
        return OCRRecognitionInference(
            predictions=predictions,
            aspect_ratios=tuple(crop.aspect_ratio for crop in crops),
            max_wh_ratio=bucket_width / 48.0,
        )

    def _profile_bound_ort_run(self, component: str, tensor: Any) -> Any:
        """Trace CUDA I/O-binding runs that bypass RapidOCR's session wrapper."""

        shape = tuple(getattr(tensor, "shape", ()))
        binding = getattr(self, "_ort_bindings", {}).get(
            "det" if component.startswith("detector") else "rec"
        )
        providers = getattr(binding, "active_providers", ())
        return profile_span(
            getattr(self, "_profiler", None),
            "model",
            f"model.ocr.{component}.session_run",
            {
                "batch_size": int(shape[0]) if shape else 0,
                "input_shape": [int(value) for value in shape[:4]],
                "provider": str(providers[0]) if providers else "unknown",
            },
        )

    def decode_scheduled_recognition(
        self,
        inference: OCRRecognitionInference,
        *,
        model_preset: OCRModelPreset | None = None,
    ) -> tuple[OCRRecognitionResult, ...]:
        """Perform CPU-only CTC decoding of a completed inference."""

        _validate_fixed_engine_model_preset(self.config, model_preset)
        if not inference.aspect_ratios:
            return ()
        text_rec = self._engine.text_rec
        if isinstance(inference.predictions, OCRCompactRecognition):
            line_results, word_results = text_rec.postprocess_op.decode(
                inference.predictions.token_indices,
                inference.predictions.token_scores,
                self._engine.return_word_box,
                inference.aspect_ratios,
                inference.max_wh_ratio,
                remove_duplicate=True,
            )
        else:
            line_results, word_results = text_rec.postprocess_op(
                inference.predictions,
                self._engine.return_word_box,
                wh_ratio_list=inference.aspect_ratios,
                max_wh_ratio=inference.max_wh_ratio,
            )
        crop_count = len(inference.aspect_ratios)
        if len(line_results) != crop_count:
            raise ValueError("OCR recognizer returned a different crop count")
        return tuple(
            OCRRecognitionResult(
                text=str(line[0]),
                score=float(line[1]),
                word_result=(word_results[index] if index < len(word_results) else None),
            )
            for index, line in enumerate(line_results)
        )

    def merge_recognition_batch(
        self,
        classified: OCRClassifiedBatch,
        results: Sequence[OCRRecognitionResult],
        *,
        rec_seconds: float,
        model_preset: OCRModelPreset | None = None,
    ) -> OCRRecognizedBatch:
        """Recreate RapidOCR's recognition envelope after scheduler scatter."""

        _validate_fixed_engine_model_preset(self.config, model_preset)
        if len(results) != len(classified.classified_crops):
            raise ValueError("OCR scheduled result count differs from crop count")
        if not results:
            return OCRRecognizedBatch(classified, None, rec_seconds)
        from rapidocr.ch_ppocr_rec import TextRecOutput

        rec_result = TextRecOutput(
            imgs=list(classified.classified_crops),
            txts=tuple(result.text for result in results),
            scores=[result.score for result in results],
            word_results=tuple(result.word_result for result in results),
            elapse=rec_seconds,
        )
        return OCRRecognizedBatch(classified, rec_result, rec_seconds)

    @property
    def classification_enabled(self) -> bool:
        """Expose the live RapidOCR flag that gates every classifier stage.

        This is the same attribute ``classify_crops`` and
        ``_recognize_default_crops`` branch on, so callers that read it get the
        engine's real state rather than a copy that could drift from it.
        """

        return bool(self._engine.use_cls)

    @property
    def recognition_batch_size(self) -> int:
        return self.config.rec_batch_num

    def classify_crops(
        self,
        crops: Sequence[Any],
        *,
        model_preset: OCRModelPreset | None = None,
    ) -> OCRCropClassification:
        """Classify and rotate a finite crop list on the classifier owner."""

        _validate_fixed_engine_model_preset(self.config, model_preset)
        images = list(crops)
        cls_result: Any = None
        started = time.perf_counter()
        if images and self._engine.use_cls:
            images, cls_result = self._engine.cls_and_rotate(images)
        return OCRCropClassification(
            images,
            cls_result,
            time.perf_counter() - started,
        )

    def recognize_classified_crops(
        self,
        classified: OCRCropClassification,
        *,
        model_preset: OCRModelPreset | None = None,
    ) -> list[OCRLine]:
        """Recognize already-classified crops on the recognizer owner."""

        _validate_fixed_engine_model_preset(self.config, model_preset)
        if not classified.images:
            return []
        rec_res = self._engine.recognize_txt(classified.images)
        txts = _coerce_sequence(getattr(rec_res, "txts", None))
        scores = _coerce_sequence(getattr(rec_res, "scores", None))
        return [
            OCRLine(
                text=str(text),
                score=(
                    float(scores[index])
                    if index < len(scores) and scores[index] is not None
                    else None
                ),
                box=[],
            )
            for index, text in enumerate(txts)
        ]

    def assemble_ocr_batch(
        self,
        recognized: OCRRecognizedBatch,
        *,
        model_preset: OCRModelPreset | None = None,
    ) -> tuple[OCRRun, ...]:
        """Regroup crop evidence and build one result per original frame."""

        _validate_fixed_engine_model_preset(self.config, model_preset)
        from rapidocr.ch_ppocr_cls import TextClsOutput
        from rapidocr.ch_ppocr_rec import TextRecOutput

        classified = recognized.classified
        crops = classified.crop_batch
        detected = crops.detected
        cls_result = classified.cls_result
        rec_result = recognized.rec_result
        results: list[OCRRun] = []
        crop_offset = 0
        for name, item, crop_count in zip(
            detected.prepared.image_names,
            detected.prepared.frames,
            crops.crop_counts,
            strict=True,
        ):
            stop = crop_offset + crop_count
            frame_crops = classified.classified_crops[crop_offset:stop]
            if frame_crops and all(
                isinstance(crop, OCRDeferredCrop) for crop in frame_crops
            ):
                if rec_result is None:
                    raise RuntimeError("Deferred OCR crops require recognition results")
                dump = _build_deferred_frame_dump(
                    str(name),
                    item,
                    tuple(rec_result.txts[crop_offset:stop]),
                    tuple(rec_result.scores[crop_offset:stop]),
                    text_score=float(self._engine.text_score),
                )
                results.append(
                    OCRRun(
                        dump=dump,
                        _write_visualization=lambda _output_path: None,
                    )
                )
                crop_offset = stop
                continue
            if cls_result is None:
                frame_cls = TextClsOutput()
            else:
                frame_cls = TextClsOutput(
                    img_list=list(frame_crops),
                    cls_res=list(cls_result.cls_res[crop_offset:stop]),
                    elapse=classified.cls_seconds,
                )
            if rec_result is None:
                frame_rec = TextRecOutput()
            else:
                frame_rec = TextRecOutput(
                    imgs=list(rec_result.imgs[crop_offset:stop]),
                    txts=tuple(rec_result.txts[crop_offset:stop]),
                    scores=list(rec_result.scores[crop_offset:stop]),
                    word_results=tuple(
                        rec_result.word_results[crop_offset:stop]
                    ),
                    elapse=recognized.rec_seconds,
                    viser=rec_result.viser,
                )
            frame_det = item["det"]
            if frame_det.boxes is not None:
                frame_det.elapse = detected.det_seconds
            result = self._engine.build_final_output(
                item["original"],
                frame_det,
                frame_cls,
                frame_rec,
                item["crops"],
                item["op_record"],
            )
            dump = _build_dump(name, result)
            results.append(
                OCRRun(
                    dump=dump,
                    _write_visualization=(
                        lambda output_path, result=result: result.vis(
                            str(output_path)
                        )
                    ),
                )
            )
            crop_offset = stop
        return tuple(results)

    def detect_text(
        self,
        image_array: Any,
        *,
        model_preset: OCRModelPreset | None = None,
    ) -> list[list[list[float]]]:
        _validate_fixed_engine_model_preset(self.config, model_preset)
        previous_use_cls = self._engine.use_cls
        previous_use_rec = self._engine.use_rec
        try:
            result = self._engine(image_array, use_cls=False, use_rec=False)
        finally:
            # RapidOCR persists non-None call options on the shared engine.
            # Detection-only overrides must not disable classification or
            # recognition for subsequent full-frame OCR calls.
            self._engine.use_cls = previous_use_cls
            self._engine.use_rec = previous_use_rec
        boxes = _coerce_sequence(getattr(result, "boxes", None))
        return [_normalize_box(box) for box in boxes]

    def recognize_crops(
        self,
        crops: list[Any],
        profile: RecognitionProfile = "default",
        *,
        model_preset: OCRModelPreset | None = None,
    ) -> list[OCRLine]:
        _validate_fixed_engine_model_preset(self.config, model_preset)
        if not crops:
            return []
        started = time.perf_counter()
        previous_context = self._push_shape_log_context(f"crop:{profile}")
        try:
            if profile == "default":
                lines = self._recognize_default_crops(crops)
            elif profile == "digits":
                lines = [self._recognize_digits_crop(crop) for crop in crops]
            else:
                raise ValueError(f"Unsupported recognition profile: {profile}")
        finally:
            self._pop_shape_log_context(previous_context)
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "OCR crop timing profile=%s crops=%d total_ms=%.3f",
                profile,
                len(crops),
                (time.perf_counter() - started) * 1000.0,
            )
        return lines

    def recognize_timer_crops(
        self,
        crops: Sequence[Any],
        *,
        timer_max_ms: int,
        model_preset: OCRModelPreset | None = None,
    ) -> tuple[tuple[TimerCTCCandidate, ...], ...]:
        """Return compact, grammar-valid mobile CTC evidence for timer crops."""

        _validate_fixed_engine_model_preset(self.config, model_preset)
        if not crops:
            return ()
        text_rec = self._engine.text_rec
        alphabet = _timer_alphabet_indices(text_rec.postprocess_op)
        results: list[tuple[TimerCTCCandidate, ...]] = []
        for start in range(0, len(crops), self.config.rec_batch_num):
            batch_crops = crops[start : start + self.config.rec_batch_num]
            scheduled: list[OCRRecognitionCrop] = []
            for crop in batch_crops:
                image = _ensure_three_channel(crop)
                height, width = int(image.shape[0]), int(image.shape[1])
                aspect_ratio = width / float(max(height, 1))
                content_width = min(
                    _RAPIDOCR_REC_TENSORRT_MAX_WIDTH,
                    max(1, int(math.ceil(48 * aspect_ratio))),
                )
                scheduled.append(
                    OCRRecognitionCrop(
                        crop=image,
                        source=None,
                        box=None,
                        width=content_width,
                        aspect_ratio=aspect_ratio,
                        pixel_width=width,
                    )
                )
            bucket_width = min(
                _RAPIDOCR_REC_TENSORRT_MAX_WIDTH,
                max(32, int(math.ceil(max(item.width for item in scheduled) / 32)) * 32),
            )
            tensor = _prepare_scheduled_recognition_tensor(
                scheduled,
                bucket_width,
                mode=self.config.rec_preprocess,
            )
            binding = getattr(self, "_ort_bindings", {}).get("rec")
            compact: OCRCompactRecognition
            if binding is not None:
                torch, _functional = _lazy_torch_runtime()
                if not bool(getattr(tensor, "is_cuda", False)):
                    tensor = torch.as_tensor(
                        np.asarray(tensor),
                        device=torch.device("cuda", self.config.cuda_device_id),
                    )
                lease = binding.run_torch_input_cuda_outputs(tensor)
                compact = lease.compact(
                    lambda outputs, device_id: _compact_ort_recognizer_logits(
                        outputs,
                        device_id,
                        alphabet,
                    )
                )
            else:
                predictions = text_rec.session(np.asarray(tensor))
                if isinstance(predictions, (list, tuple)):
                    predictions = predictions[0]
                compact = _compact_numpy_recognizer_logits(
                    predictions,
                    alphabet,
                )
            if (
                compact.timer_token_indices is None
                or compact.timer_token_scores is None
            ):
                raise RuntimeError("Timer recognizer did not produce compact CTC evidence")
            for indices, scores in zip(
                compact.timer_token_indices,
                compact.timer_token_scores,
                strict=True,
            ):
                results.append(
                    decode_timer_ctc_candidates(
                        indices,
                        scores,
                        text_rec.postprocess_op.character,
                        timer_max_ms=timer_max_ms,
                    )
                )
        return tuple(results)

    def _recognize_default_crops(self, crops: list[Any]) -> list[OCRLine]:
        crop_images = [_ensure_three_channel(crop) for crop in crops]
        cls_started = time.perf_counter()
        if self._engine.use_cls:
            crop_images, _ = self._engine.cls_and_rotate(crop_images)
        cls_ms = (time.perf_counter() - cls_started) * 1000.0
        rec_started = time.perf_counter()
        rec_res = self._engine.recognize_txt(crop_images)
        rec_ms = (time.perf_counter() - rec_started) * 1000.0
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "OCR crop component timing crops=%d cls_ms=%.3f rec_ms=%.3f",
                len(crop_images),
                cls_ms,
                rec_ms,
            )

        txts = _coerce_sequence(getattr(rec_res, "txts", None))
        scores = _coerce_sequence(getattr(rec_res, "scores", None))
        lines: list[OCRLine] = []
        for index, text in enumerate(txts):
            score = float(scores[index]) if index < len(scores) and scores[index] is not None else None
            lines.append(OCRLine(text=str(text), score=score, box=[]))
        return lines

    def _recognize_digits_crop(self, crop: Any) -> OCRLine:
        import numpy as np

        crop_bgr = _ensure_three_channel(crop)
        text_rec = self._engine.text_rec

        _, img_h, img_w = text_rec.rec_image_shape[:3]
        max_wh_ratio = max(img_w / img_h, crop_bgr.shape[1] / float(crop_bgr.shape[0]))
        norm_img = text_rec.resize_norm_img(crop_bgr, max_wh_ratio)
        norm_img_batch = np.expand_dims(norm_img, axis=0).astype(np.float32)
        preds = text_rec.session(norm_img_batch)

        text, score = _decode_digits_only_preds(preds, text_rec.postprocess_op)
        return OCRLine(text=text, score=score, box=[])

    def _current_shape_log_context(self) -> str | None:
        state = getattr(self, "_shape_log_context", None)
        if isinstance(state, threading.local):
            return getattr(state, "value", None)
        return state if isinstance(state, str) else None

    def _push_shape_log_context(self, value: str) -> str | None:
        state = getattr(self, "_shape_log_context", None)
        if not isinstance(state, threading.local):
            state = threading.local()
            self._shape_log_context = state
        previous = getattr(state, "value", None)
        state.value = value
        return previous

    def _pop_shape_log_context(self, previous: str | None) -> None:
        state = getattr(self, "_shape_log_context", None)
        if not isinstance(state, threading.local):
            return
        state.value = previous

    def _log_execution_providers(self) -> None:
        component_sessions = {
            "det": _unwrap_rapidocr_session(getattr(self._engine, "text_det", None)),
            "cls": _unwrap_rapidocr_session(getattr(self._engine, "text_cls", None)),
            "rec": _unwrap_rapidocr_session(getattr(self._engine, "text_rec", None)),
        }
        available_providers = _get_onnxruntime_available_providers()
        active_providers = {
            name: session.get_providers()
            for name, session in component_sessions.items()
            if session is not None and hasattr(session, "get_providers")
        }
        requested_provider = _ort_runtime_config_from_ocr(self.config).preferred_provider
        logger.info(
            "RapidOCR initialized: requested_provider=%s use_gpu=%s cuda_device_id=%d "
            "tensorrt_cache_dir=%s "
            "available_ort_providers=%s active_component_providers=%s",
            requested_provider,
            self.config.use_gpu,
            self.config.cuda_device_id,
            self.config.tensorrt_cache_dir,
            available_providers,
            active_providers,
        )


def _map_enum(raw_value: str, enum_type: type[Any], field_name: str) -> Any:
    normalized = raw_value.strip().lower().replace("-", "")
    for item in enum_type:
        item_name = item.name.lower().replace("_", "")
        item_value = str(item.value).lower().replace("-", "")
        if normalized in (item_name, item_value):
            return item
    raise ValueError(f"Unsupported {field_name}: {raw_value}")


def _validate_fixed_engine_model_preset(
    config: OCRBackendConfig,
    model_preset: OCRModelPreset | None,
) -> None:
    if model_preset is None:
        return
    if (
        config.det_model_type == model_preset
        and config.cls_model_type == model_preset
        and config.rec_model_type == model_preset
    ):
        return
    raise ValueError(
        "This OCR engine instance is fixed to a different model preset; "
        "use create_ocr_engine() for on-demand switching."
    )


def _ocr_batch_context(image_names: Sequence[str], component: str) -> str:
    if not image_names:
        return f"batch:empty:0:{component}"
    return (
        f"batch:{image_names[0]}..{image_names[-1]}:"
        f"{len(image_names)}:{component}"
    )


def _resolve_cuda_enabled(config: OCRBackendConfig) -> bool:
    if not config.use_gpu:
        logger.info("OCR backend configured for CPU execution")
        return False

    _preload_onnxruntime_gpu_dlls()
    available_providers = _get_onnxruntime_available_providers()
    if "CUDAExecutionProvider" in available_providers:
        logger.info(
            "Enabling CUDA for OCR backend on device %d; available ORT providers=%s",
            config.cuda_device_id,
            available_providers,
        )
        return True

    logger.warning(
        "GPU OCR requested but CUDAExecutionProvider is unavailable; falling back to CPU. available ORT providers=%s",
        available_providers,
    )
    return False


def _get_onnxruntime_available_providers() -> list[str]:
    return get_available_providers()


def _preload_onnxruntime_gpu_dlls() -> None:
    preload_onnxruntime_gpu_dlls()


def _ort_runtime_config_from_ocr(config: OCRBackendConfig) -> OrtRuntimeConfig:
    if not config.use_gpu:
        preferred_provider: Literal["tensorrt", "cuda", "cpu"] = "cpu"
    elif config.use_tensorrt:
        preferred_provider = "tensorrt"
    else:
        preferred_provider = "cuda"
    return OrtRuntimeConfig(
        preferred_provider=preferred_provider,
        cuda_device_id=config.cuda_device_id,
        cache_root=config.tensorrt_cache_dir,
        fp16=config.tensorrt_fp16_enable,
        engine_cache_enable=config.tensorrt_engine_cache_enable,
        timing_cache_enable=config.tensorrt_timing_cache_enable,
    )


def _unwrap_rapidocr_session(component: Any) -> Any | None:
    wrapper = getattr(component, "session", None)
    return getattr(wrapper, "session", None)


class _ShapeLoggingOrtSession:
    def __init__(
        self,
        session: Any,
        component_name: str,
        context_provider: Callable[[], str | None],
        *,
        profiler_provider: Callable[[], PipelineProfiler | None] = lambda: None,
        max_input_width: int | None = None,
    ) -> None:
        self._session = session
        self._component_name = component_name
        self._context_provider = context_provider
        self._profiler_provider = profiler_provider
        self._max_input_width = max_input_width

    def run(self, output_names: Any, input_feed: Any, *args: Any, **kwargs: Any) -> Any:
        if logger.isEnabledFor(logging.DEBUG):
            shapes = {
                str(name): list(getattr(value, "shape", ()))
                for name, value in input_feed.items()
            }
            logger.debug(
                "OCR ORT input shape context=%s component=%s inputs=%s",
                self._context_provider() or "unknown",
                self._component_name,
                shapes,
            )
        bounded_feed = input_feed
        if self._max_input_width is not None:
            bounded_feed = _bound_ocr_input_width(
                input_feed,
                component_name=self._component_name,
                max_width=self._max_input_width,
            )
        profiler = self._profiler_provider()
        if profiler is None:
            return self._session.run(output_names, bounded_feed, *args, **kwargs)
        shape = tuple(getattr(next(iter(bounded_feed.values()), None), "shape", ()))
        providers = getattr(self._session, "get_providers", lambda: ())()
        with profile_span(
            profiler,
            "model",
            f"model.ocr.{self._component_name}.session_run",
            {
                "batch_size": int(shape[0]) if shape else 0,
                "input_shape": [int(value) for value in shape[:4]],
                "provider": str(providers[0]) if providers else "unknown",
            },
        ):
            return self._session.run(output_names, bounded_feed, *args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._session, name)


def _install_ocr_shape_logging(
    rapidocr_engine: Any,
    *,
    context_provider: Callable[[], str | None],
    profiler_provider: Callable[[], PipelineProfiler | None],
    rec_max_input_width: int | None = None,
) -> None:
    for component_name, component in (
        ("det", getattr(rapidocr_engine, "text_det", None)),
        ("cls", getattr(rapidocr_engine, "text_cls", None)),
        ("rec", getattr(rapidocr_engine, "text_rec", None)),
    ):
        wrapper = getattr(component, "session", None)
        session = getattr(wrapper, "session", None)
        if session is None or isinstance(session, _ShapeLoggingOrtSession):
            continue
        wrapper.session = _ShapeLoggingOrtSession(
            session,
            component_name,
            context_provider,
            profiler_provider=profiler_provider,
            max_input_width=(
                rec_max_input_width if component_name == "rec" else None
            ),
        )


def _bound_ocr_input_width(
    input_feed: Any,
    *,
    component_name: str,
    max_width: int,
) -> Any:
    for input_name, value in input_feed.items():
        shape = tuple(int(dimension) for dimension in getattr(value, "shape", ()))
        if len(shape) != 4 or shape[-1] <= max_width:
            continue

        resized_value = _resize_nchw_width(value, max_width)
        bounded_feed = dict(input_feed)
        bounded_feed[input_name] = resized_value
        logger.warning(
            "OCR ORT input resized to TensorRT profile component=%s input=%s "
            "original_shape=%s resized_shape=%s",
            component_name,
            input_name,
            list(shape),
            list(resized_value.shape),
        )
        return bounded_feed
    return input_feed


def _resize_nchw_width(value: Any, width: int) -> Any:
    cv2 = _lazy_cv2()

    array = np.asarray(value)
    batch_size, channels, height, _ = array.shape
    resized_batch = np.empty(
        (batch_size, channels, height, width),
        dtype=array.dtype,
    )
    for index, image in enumerate(array):
        image_hwc = np.transpose(image, (1, 2, 0))
        resized_hwc = cv2.resize(
            image_hwc,
            (width, height),
            interpolation=cv2.INTER_AREA,
        )
        if resized_hwc.ndim == 2:
            resized_hwc = resized_hwc[:, :, np.newaxis]
        resized_batch[index] = np.transpose(resized_hwc, (2, 0, 1))
    return resized_batch


def _bind_rapidocr_ort_sessions(
    rapidocr_engine: Any,
    config: OCRBackendConfig,
) -> dict[str, OrtSessionBinding]:
    runtime_config = _ort_runtime_config_from_ocr(config)
    bindings: dict[str, OrtSessionBinding] = {}
    for component_name, component in (
        ("det", getattr(rapidocr_engine, "text_det", None)),
        ("cls", getattr(rapidocr_engine, "text_cls", None)),
        ("rec", getattr(rapidocr_engine, "text_rec", None)),
    ):
        session = _unwrap_rapidocr_session(component)
        model_path = getattr(session, "_model_path", None)
        if session is None or model_path is None:
            raise RuntimeError(
                f"RapidOCR {component_name} does not expose an ONNX Runtime session and model path"
            )
        profile = (
            _rapidocr_tensorrt_profile(
                component_name,
                session,
                det_batch_num=config.det_batch_num,
                rec_batch_num=config.rec_batch_num,
            )
            if runtime_config.preferred_provider == "tensorrt"
            else None
        )
        bindings[component_name] = bind_ort_session(
            session,
            Path(model_path),
            runtime_config,
            profile,
        )

    logger.info(
        "Bound RapidOCR components through global ORT runtime: %s",
        {name: binding.active_providers for name, binding in bindings.items()},
    )
    return bindings


def _rapidocr_tensorrt_profile(
    component_name: str,
    session: Any,
    *,
    det_batch_num: int = 8,
    rec_batch_num: int = 16,
) -> TensorRTShapeProfile:
    inputs = list(session.get_inputs())
    if len(inputs) != 1 or not getattr(inputs[0], "name", None):
        raise RuntimeError(
            f"RapidOCR {component_name} must expose exactly one named ONNX input"
        )
    input_name = str(inputs[0].name)
    det_opt_batch = det_batch_num
    det_max_batch = det_batch_num
    shapes = {
        "det": (
            (
                1,
                3,
                _RAPIDOCR_DET_TENSORRT_HEIGHT,
                _RAPIDOCR_DET_TENSORRT_WIDTH,
            ),
            (
                det_opt_batch,
                3,
                _RAPIDOCR_DET_TENSORRT_HEIGHT,
                _RAPIDOCR_DET_TENSORRT_WIDTH,
            ),
            (
                det_max_batch,
                3,
                _RAPIDOCR_DET_TENSORRT_HEIGHT,
                _RAPIDOCR_DET_TENSORRT_WIDTH,
            ),
        ),
        "cls": (
            (1, 3, 80, 160),
            (6, 3, 80, 160),
            (64, 3, 80, 160),
        ),
        "rec": (
            (1, 3, 48, 32),
            (
                (
                    8 if rec_batch_num <= 16 else min(rec_batch_num, 32)
                ),
                3,
                48,
                128,
            ),
            (rec_batch_num, 3, 48, _RAPIDOCR_REC_TENSORRT_MAX_WIDTH),
        ),
    }
    try:
        minimum, optimum, maximum = shapes[component_name]
    except KeyError as exc:
        raise ValueError(f"Unsupported RapidOCR component: {component_name}") from exc
    return TensorRTShapeProfile(
        min_shapes={input_name: minimum},
        opt_shapes={input_name: optimum},
        max_shapes={input_name: maximum},
    )


def _build_deferred_frame_dump(
    image_name: str,
    item: dict[str, Any],
    texts: Sequence[Any],
    scores: Sequence[Any],
    *,
    text_score: float,
) -> OCRDump:
    """Build the mobile dump without materializing tensor-resident crop pixels."""

    from rapidocr.utils.process_img import map_boxes_to_original

    original = item["original"]
    detector = item["det"]
    boxes = np.asarray(detector.boxes, dtype=np.float32).copy()
    mapped_boxes = map_boxes_to_original(
        boxes,
        item["op_record"],
        int(original.shape[0]),
        int(original.shape[1]),
    )
    lines: list[OCRLine] = []
    for index, text_value in enumerate(texts):
        text = str(text_value)
        score = float(scores[index]) if index < len(scores) else 0.0
        if not text.strip() or score < text_score:
            continue
        lines.append(
            OCRLine(
                text=text,
                score=score,
                box=_normalize_box(mapped_boxes[index]),
            )
        )
    return OCRDump(
        image=image_name,
        line_count=len(lines),
        combined_text="\n".join(line.text for line in lines),
        lines=lines,
    )


def _build_dump(image_name: str, result: Any) -> OCRDump:
    lines: list[OCRLine] = []
    boxes = _coerce_sequence(getattr(result, "boxes", None))
    txts = _coerce_sequence(getattr(result, "txts", None))
    scores = _coerce_sequence(getattr(result, "scores", None))

    count = max(len(boxes), len(txts), len(scores))
    for index in range(count):
        box = _normalize_box(boxes[index]) if index < len(boxes) else []
        text = str(txts[index]) if index < len(txts) else ""
        score = float(scores[index]) if index < len(scores) and scores[index] is not None else None
        lines.append(OCRLine(text=text, score=score, box=box))

    combined_text = "\n".join(line.text for line in lines if line.text)
    return OCRDump(
        image=image_name,
        line_count=len(lines),
        combined_text=combined_text,
        lines=lines,
    )


def _normalize_box(box: Any) -> list[list[float]]:
    normalized: list[list[float]] = []
    for point in box:
        if hasattr(point, "tolist"):
            point = point.tolist()
        if isinstance(point, (list, tuple)) and len(point) >= 2:
            normalized.append([float(point[0]), float(point[1])])
    return normalized


def _coerce_sequence(value: Any) -> list[Any]:
    if value is None:
        return []
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def _ensure_three_channel(image: Any) -> Any:
    cv2 = _lazy_cv2()

    if len(image.shape) == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 3:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)


def _decode_digits_only_preds(preds: Any, decoder: Any) -> tuple[str, float]:
    import numpy as np

    preds_array = preds[0] if isinstance(preds, (list, tuple)) else preds
    allowed_indices = [0] + [
        index for index, character in enumerate(decoder.character) if character.isdigit()
    ]
    restricted_preds = preds_array[:, :, allowed_indices]
    restricted_argmax = restricted_preds.argmax(axis=2)
    preds_idx = np.take(np.array(allowed_indices), restricted_argmax)
    preds_prob = restricted_preds.max(axis=2)

    line_results, _ = decoder.decode(
        preds_idx,
        preds_prob,
        return_word_box=False,
        remove_duplicate=True,
    )
    if not line_results:
        return "", 0.0
    return line_results[0]
