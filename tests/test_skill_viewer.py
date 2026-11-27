from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np

from kronos_analyzer.skill_viewer import VideoFrameReader


class _Frame:
    def __init__(self, data: object) -> None:
        self.data = data


class _Tensor:
    def __init__(self, image: np.ndarray) -> None:
        self.image = image
        self.detached = False
        self.moved_to_cpu = False

    def detach(self) -> _Tensor:
        self.detached = True
        return self

    def cpu(self) -> _Tensor:
        self.moved_to_cpu = True
        return self

    @property
    def shape(self) -> tuple[int, ...]:
        return self.image.shape

    def flip(self, dim: int) -> _Tensor:
        self.image = np.flip(self.image, dim)
        return self

    def contiguous(self) -> _Tensor:
        self.image = np.ascontiguousarray(self.image)
        return self

    def numpy(self) -> np.ndarray:
        return self.image


class _Decoder:
    def __init__(self, path: Path, **kwargs: object) -> None:
        self.path = path
        self.kwargs = kwargs
        self.timestamps: list[float] = []
        self.closed = False
        self.tensor = _Tensor(np.array([[[1, 2, 3]]], dtype=np.uint8))

    def get_frame_played_at(self, seconds: float) -> _Frame:
        self.timestamps.append(seconds)
        return _Frame(self.tensor)

    def close(self) -> None:
        self.closed = True


class VideoFrameReaderTests(unittest.TestCase):
    def test_frame_at_uses_timestamp_decoder_and_returns_contiguous_bgr(self) -> None:
        created: list[_Decoder] = []

        def decoder_factory(path: Path, **kwargs: object) -> _Decoder:
            decoder = _Decoder(path, **kwargs)
            created.append(decoder)
            return decoder

        with tempfile.TemporaryDirectory() as directory:
            video_path = Path(directory) / "raid.webm"
            video_path.write_bytes(b"video")
            reader = VideoFrameReader(video_path, decoder_factory=decoder_factory)
            image = reader.frame_at(1_250)
            reader.close()

        decoder = created[0]
        self.assertEqual(decoder.timestamps, [1.25])
        self.assertEqual(decoder.kwargs["dimension_order"], "NHWC")
        self.assertEqual(decoder.kwargs["device"], "cpu")
        self.assertEqual(decoder.kwargs["seek_mode"], "exact")
        np.testing.assert_array_equal(image, np.array([[[3, 2, 1]]], dtype=np.uint8))
        self.assertTrue(image.flags.c_contiguous)
        self.assertTrue(decoder.tensor.detached)
        self.assertTrue(decoder.tensor.moved_to_cpu)
        self.assertTrue(decoder.closed)

    def test_device_is_forwarded_for_future_gpu_path(self) -> None:
        created: list[_Decoder] = []

        def decoder_factory(path: Path, **kwargs: object) -> _Decoder:
            decoder = _Decoder(path, **kwargs)
            created.append(decoder)
            return decoder

        with tempfile.TemporaryDirectory() as directory:
            video_path = Path(directory) / "raid.webm"
            video_path.write_bytes(b"video")
            VideoFrameReader(video_path, device="cuda", decoder_factory=decoder_factory)

        self.assertEqual(created[0].kwargs["device"], "cuda")

    def test_missing_file_and_decode_errors_are_helpful(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / "missing.webm"
            with self.assertRaisesRegex(FileNotFoundError, "Video input not found"):
                VideoFrameReader(missing, decoder_factory=_Decoder)

            video_path = Path(directory) / "raid.webm"
            video_path.write_bytes(b"video")

            def broken_factory(*args: object, **kwargs: object) -> object:
                raise RuntimeError("no video stream")

            with self.assertRaisesRegex(ValueError, "Unable to open video decoder"):
                VideoFrameReader(video_path, decoder_factory=broken_factory)

            reader = VideoFrameReader(video_path, decoder_factory=_Decoder)
            with self.assertRaisesRegex(ValueError, "video_time_ms must be non-negative"):
                reader.frame_at(-1)


if __name__ == "__main__":
    unittest.main()
