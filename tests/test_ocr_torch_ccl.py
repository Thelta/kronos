"""Tensor component topology tests run on CPU; CUDA uses identical operations."""
import unittest

import numpy as np

from kronos_analyzer.ocr_torch_ccl import component_records


class TorchCCLTests(unittest.TestCase):
    def records(self, mask, device='cpu', **kwargs):
        import torch
        return component_records(torch.tensor(mask, dtype=torch.float32, device=device), .3, .5, 0, 10000, **kwargs).cpu().numpy()

    def test_eight_connected_and_disjoint(self):
        mask = np.zeros((12, 14), np.float32)
        mask[1, 1] = mask[2, 2] = mask[3, 3] = 1
        mask[7:10, 8:12] = 1
        records = self.records(mask)
        self.assertEqual(sorted(records[:, 9]), [3, 12])
        np.testing.assert_allclose(records[:, 8], 1)

    def test_long_winding_component_converges(self):
        mask = np.zeros((71, 101), np.float32)
        for row in range(1, 70, 2):
            mask[row, 1:100] = 1
            if row < 69:
                mask[row + 1, 99 if (row // 2) % 2 == 0 else 1] = 1
        records = self.records(mask)
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0, 9], mask.sum())

    def test_random_topology_matches_opencv(self):
        import cv2
        for seed in range(5):
            mask = (np.random.default_rng(seed).random((45, 57)) > .73).astype(np.uint8)
            _, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
            records = self.records(mask)
            self.assertEqual(sorted(records[:, 9]), sorted(stats[1:, cv2.CC_STAT_AREA]))

    def test_empty_and_threshold_score(self):
        self.assertEqual(self.records(np.zeros((5, 7))).shape, (0, 10))
        self.assertEqual(len(self.records(np.full((5, 7), .4))), 0)
        records = self.records(np.full((5, 7), .8))
        np.testing.assert_allclose(records[0, 8], .8, atol=1e-6)
        np.testing.assert_allclose(records[0, :8].reshape(4, 2).min(axis=0), [0, 0], atol=1e-5)
        np.testing.assert_allclose(records[0, :8].reshape(4, 2).max(axis=0), [6, 4], atol=1e-5)

    def test_dilation_matches_opencv_even_anchor(self):
        import cv2
        mask = np.zeros((8, 10), np.float32)
        mask[2:4, 3:5] = 1
        kernel = np.ones((2, 2), dtype=np.uint8)
        # Include dilation-added pixels with a zero score threshold.
        import torch
        records = component_records(torch.tensor(mask), .3, 0, 0, 100, kernel).numpy()
        self.assertEqual(records[0, 9], cv2.dilate(mask, kernel).sum())

    def test_translation_preserves_small_component_geometry(self):
        base = np.zeros((12, 18), np.float32)
        base[2:6, 3:14] = 1
        base[6, 10:14] = 1
        large = np.zeros((1100, 1940), np.float32)
        large[1060:1072, 1900:1918] = base
        expected = self.records(base)[0, :8].reshape(4, 2)
        actual = self.records(large)[0, :8].reshape(4, 2)
        np.testing.assert_allclose(actual - [1900, 1060], expected, atol=.0003)

    def test_cuda_matches_cpu(self):
        import torch
        if not torch.cuda.is_available():
            self.skipTest('CUDA unavailable')
        mask = (np.random.default_rng(2).random((43, 61)) > .6).astype(np.float32)
        np.testing.assert_allclose(self.records(mask), self.records(mask, 'cuda'), rtol=1e-4, atol=.001)


class TorchCCLIntegrationTests(unittest.TestCase):
    def test_compact_geometry_scales_and_filters(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        import torch
        from rapidocr.ch_ppocr_det.utils import DBPostProcess
        from kronos_analyzer.ocr_engine import _compact_ort_detector_ccl
        probability = torch.zeros((1, 1, 32, 48))
        probability[0, 0, 10:20, 10:30] = .9
        detector = SimpleNamespace(postprocess_op=DBPostProcess())
        with patch('kronos_analyzer.ocr_engine._adapt_ort_cuda_tensor', return_value=probability):
            result, = _compact_ort_detector_ccl([], 0, detector, [(64, 96)])
        self.assertEqual(result.mask_shape, (32, 48))
        self.assertEqual(result.boxes.shape, (1, 4, 2))
        self.assertAlmostEqual(result.scores[0], .9, places=5)
        self.assertGreater(result.boxes[0, :, 0].max(), 58)

    def test_config_is_opt_in_and_validated(self):
        from kronos_analyzer.ocr_engine import OCRBackendConfig
        self.assertEqual(OCRBackendConfig().det_postprocess, 'rapidocr')
        self.assertEqual(OCRBackendConfig(det_postprocess='torch_ccl').det_postprocess, 'torch_ccl')
        with self.assertRaises(ValueError):
            OCRBackendConfig(det_postprocess='invalid')

    def test_checkpoint_policy_separates_experimental_evidence(self):
        from kronos_analyzer.ocr_engine import OCRBackendConfig, OnDemandOCREngine
        from kronos_analyzer.offline_analyzer import _ocr_postprocess_checkpoint_policy
        from kronos_analyzer.evidence_checkpoint import policy_fingerprint
        default = OnDemandOCREngine()
        experimental = OnDemandOCREngine(
            base_config=OCRBackendConfig(det_postprocess='torch_ccl'),
        )
        self.assertEqual(_ocr_postprocess_checkpoint_policy(default), {})
        self.assertEqual(_ocr_postprocess_checkpoint_policy(experimental),
                         {'ocr_det_postprocess': 'torch_ccl'})
        self.assertNotEqual(
            policy_fingerprint(_ocr_postprocess_checkpoint_policy(default)),
            policy_fingerprint(_ocr_postprocess_checkpoint_policy(experimental)),
        )
        self.assertIsNone(experimental._active_engine)
