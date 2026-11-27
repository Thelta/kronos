"""Benchmark CPU-only RapidOCR detector preparation on sampled video frames.

This deliberately never calls the detector session.  It measures the work that
turns BGR video frames into NCHW detector inputs, including RapidOCR's outer
resize/padding path and the detector's round-to-32 resize.  Construction of the
RapidOCR wrapper is reported separately as startup time.

Example (the default video is the local Binah sample)::

    .\\.venv\\Scripts\\python.exe tools\\benchmark_ocr_detector_preprocess.py \
      --batch-size 6 --sample-count 24 --warmup 2 --iterations 7 \
      --json benchmark-results\\ocr-det-preprocess-b6.json

The three compared paths are:

* ``rapidocr_legacy``: the former per-frame RapidOCR normalization plus the
  stable shape-group concatenation formerly performed by the detector stage.
* ``numpy_float32``: the same geometry, but float32 normalization throughout.
* ``opencv_blob``: the same geometry, with OpenCV constructing one NCHW batch
  per equal-shape group.  It is only enabled when the configured per-channel
  standard deviation is uniform, which is true for the current mobile preset.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import statistics
import sys
import time
import tracemalloc
from typing import Any, Callable, Iterable, Sequence

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


DEFAULT_VIDEO = Path(__file__).resolve().parents[1] / "samples" / "videos" / "raid_02.webm"


@dataclass(frozen=True)
class TensorGroup:
    """One stable, equal-shape detector batch and its source frame positions."""

    indices: tuple[int, ...]
    tensor: np.ndarray


def _build_detector_only_engine(batch_size: int) -> Any:
    """Build only the RapidOCR preprocessing objects needed by this benchmark.

    ``RapidOCREngine`` normally owns detector, classifier, and recognizer
    sessions. Loading them would make this isolated CPU benchmark look like an
    analyzer startup. No model session is constructed here. The wrapper still
    uses the project's actual ``prepare_detection_batch`` implementation and
    RapidOCR's actual config, image loader, outer resize, and ``DetPreProcess``.
    """

    from rapidocr import RapidOCR
    from rapidocr.ch_ppocr_det import TextDetector
    from rapidocr.main import DEFAULT_CFG_PATH
    from rapidocr.utils.load_image import LoadImage
    from rapidocr.utils.parse_parameters import ParseParams

    from kronos_analyzer.ocr_engine import (
        OCRBackendConfig,
        RapidOCREngine,
        build_rapidocr_params,
    )

    config = OCRBackendConfig(
        use_gpu=False,
        use_tensorrt=False,
        det_batch_num=batch_size,
    )
    params = build_rapidocr_params(config)
    rapidocr_config = ParseParams.update_batch(
        ParseParams.load(DEFAULT_CFG_PATH),
        params,
    )

    detector = TextDetector.__new__(TextDetector)
    detector.limit_side_len = rapidocr_config.Det.limit_side_len
    detector.limit_type = rapidocr_config.Det.limit_type
    detector.mean = rapidocr_config.Det.mean
    detector.std = rapidocr_config.Det.std
    detector.preprocess_op = None

    rapidocr_preprocess = RapidOCR.__new__(RapidOCR)
    rapidocr_preprocess.load_img = LoadImage()
    rapidocr_preprocess.max_side_len = rapidocr_config.Global.max_side_len
    rapidocr_preprocess.min_side_len = rapidocr_config.Global.min_side_len
    rapidocr_preprocess.min_height = rapidocr_config.Global.min_height
    rapidocr_preprocess.width_height_ratio = rapidocr_config.Global.width_height_ratio
    rapidocr_preprocess.text_det = detector

    engine = RapidOCREngine.__new__(RapidOCREngine)
    engine.config = config
    engine._engine = rapidocr_preprocess
    engine._ort_bindings = {}
    return engine


def rapidocr_reference_nchw(
    resized_bgr: np.ndarray,
    mean: Sequence[float],
    std: Sequence[float],
) -> np.ndarray:
    """Literal equivalent of RapidOCR ``DetPreProcess`` after ``resize``.

    This intentionally retains RapidOCR's float64 intermediate so numerical
    comparisons can distinguish it from the replacement candidates.
    """

    mean_array = np.asarray(mean)
    std_array = np.asarray(std)
    normalized = (resized_bgr.astype("float32") * (1.0 / 255.0) - mean_array) / std_array
    return np.expand_dims(normalized.transpose((2, 0, 1)), axis=0).astype(np.float32)


def numpy_float32_nchw(
    resized_bgr: np.ndarray,
    mean: Sequence[float],
    std: Sequence[float],
) -> np.ndarray:
    """RapidOCR's normalization equation with float32 intermediates only."""

    mean_array = np.asarray(mean, dtype=np.float32)
    std_array = np.asarray(std, dtype=np.float32)
    normalized = resized_bgr.astype(np.float32, copy=False)
    normalized *= np.float32(1.0 / 255.0)
    normalized -= mean_array
    normalized /= std_array
    return np.ascontiguousarray(normalized.transpose((2, 0, 1))[None, ...])


def opencv_blob_from_resized_bgr(
    resized_bgr_images: Sequence[np.ndarray],
    mean: Sequence[float],
    std: Sequence[float],
) -> np.ndarray:
    """Build an equivalent BGR NCHW batch with OpenCV.

    OpenCV ``blobFromImages`` has one scalar scale factor, so this is only
    algebraically equivalent when all configured standard deviations match.
    It never swaps BGR to RGB.
    """

    if not resized_bgr_images:
        raise ValueError("OpenCV preprocessing needs at least one image")
    first_shape = tuple(resized_bgr_images[0].shape)
    if any(tuple(image.shape) != first_shape for image in resized_bgr_images):
        raise ValueError("OpenCV preprocessing requires equal-shaped images")

    mean_array = np.asarray(mean, dtype=np.float32)
    std_array = np.asarray(std, dtype=np.float32)
    if mean_array.shape != (3,) or std_array.shape != (3,):
        raise ValueError("detector normalization must have exactly three BGR channels")
    if not np.allclose(std_array, std_array[0], rtol=0.0, atol=0.0):
        raise ValueError("OpenCV blob path requires equal BGR standard deviations")

    import cv2

    height, width = first_shape[:2]
    return cv2.dnn.blobFromImages(
        list(resized_bgr_images),
        scalefactor=float(1.0 / (255.0 * std_array[0])),
        size=(width, height),
        mean=tuple(float(value * 255.0) for value in mean_array),
        swapRB=False,
        crop=False,
        ddepth=cv2.CV_32F,
    )


def stable_equal_shape_groups(
    indexed_images: Iterable[tuple[int, np.ndarray]],
) -> list[list[tuple[int, np.ndarray]]]:
    """Group by exact array shape without changing first-seen group/order."""

    groups: dict[tuple[int, ...], list[tuple[int, np.ndarray]]] = {}
    for index, image in indexed_images:
        groups.setdefault(tuple(image.shape), []).append((index, image))
    return list(groups.values())


def tensor_metadata(tensor_groups: Sequence[TensorGroup]) -> list[dict[str, Any]]:
    return [
        {
            "source_indices": list(group.indices),
            "shape": list(group.tensor.shape),
            "dtype": str(group.tensor.dtype),
            "c_contiguous": bool(group.tensor.flags.c_contiguous),
        }
        for group in tensor_groups
    ]


def _outer_preprocess(engine: Any, image_array: np.ndarray) -> tuple[np.ndarray, Any]:
    """Keep RapidOCR's outer resize/padding and detector resize exactly intact."""

    from rapidocr.utils.process_img import apply_vertical_padding

    original = engine._engine.load_img(image_array)
    image, op_record = engine._engine.preprocess_img(original)
    image, _op_record = apply_vertical_padding(
        image,
        op_record,
        engine._engine.width_height_ratio,
        engine._engine.min_height,
    )
    detector_preprocess = engine._engine.text_det.get_preprocess(
        max(image.shape[0], image.shape[1])
    )
    resized = detector_preprocess.resize(image)
    if resized is None:
        raise ValueError("RapidOCR detector resize returned no image")
    return resized, detector_preprocess


def _legacy_rapidocr_prepare_batch(
    engine: Any,
    image_arrays: Sequence[np.ndarray],
    names: Sequence[str],
) -> list[TensorGroup]:
    """Former project path, including its detector-stage concatenation."""

    del names
    indexed_tensors: list[tuple[int, np.ndarray]] = []
    for index, image_array in enumerate(image_arrays):
        resized, preprocess = _outer_preprocess(engine, image_array)
        indexed_tensors.append(
            (
                index,
                rapidocr_reference_nchw(
                    resized,
                    preprocess.mean,
                    preprocess.std,
                ),
            )
        )
    return [
        TensorGroup(
            indices=tuple(index for index, _tensor in group),
            tensor=np.concatenate([tensor for _index, tensor in group], axis=0),
        )
        for group in stable_equal_shape_groups(indexed_tensors)
    ]


def _numpy_prepare_batch(engine: Any, image_arrays: Sequence[np.ndarray]) -> list[TensorGroup]:
    indexed_tensors: list[tuple[int, np.ndarray]] = []
    for index, image_array in enumerate(image_arrays):
        resized, preprocess = _outer_preprocess(engine, image_array)
        indexed_tensors.append(
            (index, numpy_float32_nchw(resized, preprocess.mean, preprocess.std))
        )
    return [
        TensorGroup(
            indices=tuple(index for index, _tensor in group),
            tensor=np.concatenate([tensor for _index, tensor in group], axis=0),
        )
        for group in stable_equal_shape_groups(indexed_tensors)
    ]


def _opencv_prepare_batch(engine: Any, image_arrays: Sequence[np.ndarray]) -> list[TensorGroup]:
    indexed_resized: list[tuple[int, np.ndarray, Any]] = []
    for index, image_array in enumerate(image_arrays):
        resized, preprocess = _outer_preprocess(engine, image_array)
        indexed_resized.append((index, resized, preprocess))

    groups: dict[tuple[tuple[int, ...], tuple[float, ...], tuple[float, ...]], list[tuple[int, np.ndarray, Any]]] = {}
    for item in indexed_resized:
        index, image, preprocess = item
        key = (
            tuple(image.shape),
            tuple(float(value) for value in preprocess.mean),
            tuple(float(value) for value in preprocess.std),
        )
        groups.setdefault(key, []).append(item)

    return [
        TensorGroup(
            indices=tuple(index for index, _image, _preprocess in group),
            tensor=opencv_blob_from_resized_bgr(
                [image for _index, image, _preprocess in group],
                group[0][2].mean,
                group[0][2].std,
            ),
        )
        for group in groups.values()
    ]


def _prepare_all(
    prepare_batch: Callable[[Sequence[np.ndarray], Sequence[str]], list[TensorGroup]],
    frames: Sequence[np.ndarray],
    batch_size: int,
) -> list[TensorGroup]:
    result: list[TensorGroup] = []
    for batch_start in range(0, len(frames), batch_size):
        image_arrays = frames[batch_start : batch_start + batch_size]
        names = [f"sample_{batch_start + offset:05d}" for offset in range(len(image_arrays))]
        for group in prepare_batch(image_arrays, names):
            result.append(
                TensorGroup(
                    indices=tuple(batch_start + index for index in group.indices),
                    tensor=group.tensor,
                )
            )
    return result


def _flatten_tensor_groups(groups: Sequence[TensorGroup]) -> dict[int, np.ndarray]:
    flattened: dict[int, np.ndarray] = {}
    for group in groups:
        for batch_index, source_index in enumerate(group.indices):
            if source_index in flattened:
                raise ValueError(f"duplicate source frame index {source_index}")
            flattened[source_index] = group.tensor[batch_index : batch_index + 1]
    return flattened


def numerical_delta(
    reference: Sequence[TensorGroup], candidate: Sequence[TensorGroup]
) -> dict[str, float | int]:
    reference_by_frame = _flatten_tensor_groups(reference)
    candidate_by_frame = _flatten_tensor_groups(candidate)
    if reference_by_frame.keys() != candidate_by_frame.keys():
        raise ValueError("candidate did not produce exactly the reference frame keys")

    max_abs = 0.0
    sum_abs = 0.0
    element_count = 0
    changed = 0
    for frame_index in sorted(reference_by_frame):
        reference_tensor = reference_by_frame[frame_index]
        candidate_tensor = candidate_by_frame[frame_index]
        if reference_tensor.shape != candidate_tensor.shape:
            raise ValueError(f"shape mismatch for source frame {frame_index}")
        difference = np.abs(reference_tensor - candidate_tensor)
        max_abs = max(max_abs, float(difference.max(initial=0.0)))
        sum_abs += float(difference.sum(dtype=np.float64))
        element_count += difference.size
        changed += int(np.count_nonzero(difference))
    return {
        "max_abs": max_abs,
        "mean_abs": sum_abs / element_count if element_count else 0.0,
        "changed_elements": changed,
        "element_count": element_count,
    }


def _summarize_seconds(samples: Sequence[float], frame_count: int) -> dict[str, float | int]:
    if not samples:
        raise ValueError("timing samples are required")
    ordered = sorted(samples)
    percentile_index = max(0, min(len(ordered) - 1, int(np.ceil(len(ordered) * 0.95)) - 1))
    median = float(statistics.median(samples))
    return {
        "iterations": len(samples),
        "mean_seconds": float(statistics.fmean(samples)),
        "median_seconds": median,
        "p95_seconds": float(ordered[percentile_index]),
        "min_seconds": float(ordered[0]),
        "max_seconds": float(ordered[-1]),
        "frames_per_second_median": frame_count / median,
    }


def _read_sampled_frames(
    video_path: Path,
    sample_count: int,
    *,
    start_frame: int = 0,
    frame_stride: int = 1,
) -> tuple[list[np.ndarray], dict[str, Any]]:
    """Decode a small bounded window sequentially.

    Random frame seeking is intentionally avoided.  Seeking near the reported
    end of a WebM is both expensive and unreliable because container frame
    counts and keyframe positions are often only approximate.
    """

    import cv2

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Unable to open video: {video_path}")
    try:
        reported_frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        frames: list[np.ndarray] = []
        actual_indices: list[int] = []
        decoded_index = 0
        final_needed_index = start_frame + (sample_count - 1) * frame_stride
        while decoded_index <= final_needed_index and len(frames) < sample_count:
            ok, frame = capture.read()
            if not ok or frame is None:
                break
            if decoded_index >= start_frame and (decoded_index - start_frame) % frame_stride == 0:
                frames.append(np.ascontiguousarray(frame))
                actual_indices.append(decoded_index)
            decoded_index += 1
        if len(frames) != sample_count:
            raise RuntimeError(
                f"Decoded only {len(frames)} of {sample_count} requested sample frames "
                f"from bounded window {start_frame}..{final_needed_index} in {video_path}"
            )
        return frames, {
            "reported_video_frame_count": reported_frame_count,
            "sampled_frame_indices": actual_indices,
            "source_shapes": [list(frame.shape) for frame in frames],
        }
    finally:
        capture.release()


def _memory_snapshot() -> dict[str, int | None]:
    try:
        import psutil
    except ImportError:
        return {"rss_bytes": None}
    return {"rss_bytes": int(psutil.Process().memory_info().rss)}


def _measure_memory(
    action: Callable[[], list[TensorGroup]],
) -> dict[str, int | None]:
    """Run separately so allocation tracing does not pollute wall-time samples."""

    before = _memory_snapshot()["rss_bytes"]
    tracemalloc.start()
    try:
        output = action()
        _current, traced_peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    after = _memory_snapshot()["rss_bytes"]
    del output
    return {
        "rss_before_bytes": before,
        "rss_after_bytes": after,
        "tracemalloc_peak_bytes": int(traced_peak),
        "note": "tracemalloc excludes NumPy/OpenCV native array allocations; RSS is sampled before/after only",
    }


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, default=DEFAULT_VIDEO, help="Input video to sample.")
    parser.add_argument("--sample-count", type=int, default=24, help="Number of frames in the bounded sample.")
    parser.add_argument("--start-frame", type=int, default=0, help="First frame in the sequentially decoded sample window.")
    parser.add_argument("--frame-stride", type=int, default=1, help="Keep every Nth frame while decoding the bounded window.")
    parser.add_argument("--batch-size", type=int, default=6, choices=range(1, 9), help="Frames per detector microbatch.")
    parser.add_argument("--warmup", type=int, default=2, help="Unreported warm preparation passes per method.")
    parser.add_argument("--iterations", type=int, default=7, help="Reported preparation passes per method.")
    parser.add_argument("--measure-memory", action="store_true", help="Run one separate allocation/RSS probe per method.")
    parser.add_argument("--json", type=Path, help="Optional JSON report path.")
    args = parser.parse_args(argv)
    if args.sample_count <= 0:
        parser.error("--sample-count must be positive")
    if args.start_frame < 0:
        parser.error("--start-frame cannot be negative")
    if args.frame_stride <= 0:
        parser.error("--frame-stride must be positive")
    if args.warmup < 0:
        parser.error("--warmup cannot be negative")
    if args.iterations <= 0:
        parser.error("--iterations must be positive")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    if not args.video.is_file():
        raise SystemExit(f"Video does not exist: {args.video}")

    # GPU/TensorRT are deliberately disabled.  RapidOCR still constructs its
    # normal CPU model wrappers, but no detector/cls/rec inference is invoked.
    startup_started = time.perf_counter()
    engine = _build_detector_only_engine(args.batch_size)
    startup_seconds = time.perf_counter() - startup_started
    try:
        decode_started = time.perf_counter()
        frames, video_metadata = _read_sampled_frames(
            args.video,
            args.sample_count,
            start_frame=args.start_frame,
            frame_stride=args.frame_stride,
        )
        decode_seconds = time.perf_counter() - decode_started

        methods: dict[str, Callable[[Sequence[np.ndarray], Sequence[str]], list[TensorGroup]]] = {
            "rapidocr_legacy": lambda images, names: _legacy_rapidocr_prepare_batch(engine, images, names),
            "numpy_float32": lambda images, _names: _numpy_prepare_batch(engine, images),
            "opencv_blob": lambda images, _names: _opencv_prepare_batch(engine, images),
        }
        reference = _prepare_all(methods["rapidocr_legacy"], frames, args.batch_size)
        report: dict[str, Any] = {
            "benchmark": "rapidocr_detector_preprocessing_only",
            "detector_inference_called": False,
            "video": str(args.video.resolve()),
            "sample_count": len(frames),
            "batch_size": args.batch_size,
            "startup_seconds": startup_seconds,
            "video_decode_seconds_excluded_from_timing": decode_seconds,
            "video": str(args.video.resolve()),
            "video_metadata": video_metadata,
            "methods": {},
        }

        for name, method in methods.items():
            action = lambda method=method: _prepare_all(method, frames, args.batch_size)
            for _ in range(args.warmup):
                warmup_result = action()
                del warmup_result
            timing_samples: list[float] = []
            last_output: list[TensorGroup] | None = None
            for _ in range(args.iterations):
                started = time.perf_counter()
                last_output = action()
                timing_samples.append(time.perf_counter() - started)
            assert last_output is not None
            entry: dict[str, Any] = {
                **_summarize_seconds(timing_samples, len(frames)),
                "tensor_groups": tensor_metadata(last_output),
                "numerical_delta_against_rapidocr_legacy": numerical_delta(reference, last_output),
            }
            if args.measure_memory:
                entry["separate_memory_probe"] = _measure_memory(action)
            report["methods"][name] = entry
            del last_output

        rendered = json.dumps(report, indent=2, sort_keys=True)
        print(rendered)
        if args.json:
            args.json.parent.mkdir(parents=True, exist_ok=True)
            args.json.write_text(rendered + "\n", encoding="utf-8")
        return 0
    finally:
        engine.close()


if __name__ == "__main__":
    raise SystemExit(main())
