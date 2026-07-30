from __future__ import annotations

import unittest

import numpy as np

from tools.benchmark_ocr_detector_preprocess import (
    _read_sampled_frames,
    numpy_float32_nchw,
    opencv_blob_from_resized_bgr,
    rapidocr_reference_nchw,
    stable_equal_shape_groups,
)


class DetectorPreprocessBenchmarkHelpersTests(unittest.TestCase):
    def test_float32_normalization_matches_rapidocr_reference_closely(self) -> None:
        image = np.array(
            [[[0, 1, 2], [127, 128, 129]], [[252, 253, 254], [255, 128, 0]]],
            dtype=np.uint8,
        )

        reference = rapidocr_reference_nchw(image, [0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
        candidate = numpy_float32_nchw(image, [0.5, 0.5, 0.5], [0.5, 0.5, 0.5])

        self.assertEqual(candidate.dtype, np.float32)
        self.assertTrue(candidate.flags.c_contiguous)
        np.testing.assert_allclose(candidate, reference, rtol=0.0, atol=2e-7)

    def test_opencv_blob_matches_detector_equation_without_channel_swap(self) -> None:
        image = np.array(
            [[[0, 20, 40], [60, 80, 100]], [[120, 140, 160], [180, 200, 255]]],
            dtype=np.uint8,
        )

        reference = rapidocr_reference_nchw(image, [0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
        candidate = opencv_blob_from_resized_bgr([image], [0.5, 0.5, 0.5], [0.5, 0.5, 0.5])

        self.assertEqual(candidate.dtype, np.float32)
        self.assertTrue(candidate.flags.c_contiguous)
        np.testing.assert_allclose(candidate, reference, rtol=0.0, atol=2e-7)

    def test_shape_groups_keep_first_seen_shape_and_input_order(self) -> None:
        image_a = np.zeros((4, 6, 3), dtype=np.uint8)
        image_b = np.zeros((5, 6, 3), dtype=np.uint8)
        image_c = np.ones((4, 6, 3), dtype=np.uint8)

        groups = stable_equal_shape_groups([(7, image_a), (8, image_b), (9, image_c)])

        self.assertEqual([[index for index, _image in group] for group in groups], [[7, 9], [8]])

    def test_opencv_rejects_per_channel_scales_it_cannot_represent(self) -> None:
        image = np.zeros((2, 2, 3), dtype=np.uint8)

        with self.assertRaisesRegex(ValueError, "equal BGR standard deviations"):
            opencv_blob_from_resized_bgr([image], [0.5, 0.5, 0.5], [0.4, 0.5, 0.6])

    def test_video_reader_uses_bounded_sequential_window(self) -> None:
        import tempfile
        from pathlib import Path

        import cv2

        with tempfile.TemporaryDirectory() as temp_dir:
            video_path = Path(temp_dir) / "sample.avi"
            writer = cv2.VideoWriter(
                str(video_path),
                cv2.VideoWriter_fourcc(*"MJPG"),
                10.0,
                (8, 8),
            )
            self.assertTrue(writer.isOpened())
            try:
                for value in range(10):
                    writer.write(np.full((8, 8, 3), value * 20, dtype=np.uint8))
            finally:
                writer.release()

            frames, metadata = _read_sampled_frames(
                video_path,
                3,
                start_frame=2,
                frame_stride=2,
            )

        self.assertEqual(metadata["sampled_frame_indices"], [2, 4, 6])
        self.assertEqual(len(frames), 3)
