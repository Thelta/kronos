from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import json
import tempfile
import unittest

import numpy as np

from kronos_analyzer.battle_cost_recognition import (
    BattleCostAcceptancePolicy, BattleCostModelConfig, BattleCostModelLayer,
    CostBadgeROIConfig, decode_battle_cost_probabilities, resolve_cost_badge_roi,
)
from kronos_analyzer.ort_runtime import OrtSessionBinding
from kronos_analyzer.pipeline_profiler import PipelineProfiler


class _Session:
    def __init__(self) -> None:
        self._inputs, self._outputs, self.tensor = [SimpleNamespace(name="images")], [SimpleNamespace(name="logits")], None
    def get_inputs(self): return self._inputs
    def get_outputs(self): return self._outputs
    def get_providers(self): return ["CPUExecutionProvider"]
    def get_modelmeta(self): return SimpleNamespace(custom_metadata_map={"model_kind": "battle_cost_direct", "input_layout": "NCHW", "input_color": "RGB", "input_size": "[192,160]", "class_count": "45", "temperature": "1.0"})
    def run(self, names, feeds):
        self.tensor = feeds["images"]
        logits = np.zeros((1, 45), dtype=np.float32); logits[0, 22] = 4.0
        return [logits]


class BattleCostRecognitionTests(unittest.TestCase):
    def test_roi_contains_complete_current_cost_label_without_clipping(self) -> None:
        image = np.zeros((1080, 1920, 3), dtype=np.uint8)
        label = SimpleNamespace(left=1192, top=895, right=1247, bottom=920)
        roi = resolve_cost_badge_roi(image, label, CostBadgeROIConfig())
        self.assertEqual(roi, (1168, 891, 1266, 973))
        self.assertLessEqual(roi[0], label.left)
        self.assertLessEqual(roi[1], label.top)
        self.assertGreaterEqual(roi[2], label.right)
        self.assertGreaterEqual(roi[3], label.bottom)

    def test_roi_rejects_boundary_clipping_instead_of_distorting_aspect(self) -> None:
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        label = SimpleNamespace(left=2, top=2, right=20, bottom=12)
        self.assertIsNone(resolve_cost_badge_roi(image, label, CostBadgeROIConfig()))

    def test_model_sign_wins_over_contradicting_color(self) -> None:
        probabilities = np.zeros(45); probabilities[17] = 0.98; probabilities[27] = 0.02  # -5 vs +5
        decision = decode_battle_cost_probabilities(probabilities, color_state="nonnegative", policy=BattleCostAcceptancePolicy())
        self.assertTrue(decision.accepted); self.assertEqual(decision.final_value, -5)
        self.assertTrue(decision.color_disagrees)

    def test_split_sign_is_rejected_instead_of_guessed(self) -> None:
        # Magnitude 1 is certain but the sign is not; color must not break the tie.
        probabilities = np.zeros(45); probabilities[21], probabilities[23], probabilities[22] = 0.35, 0.40, 0.25
        decision = decode_battle_cost_probabilities(probabilities, color_state="negative", policy=BattleCostAcceptancePolicy(-11, 11, 0.70))
        self.assertAlmostEqual(decision.magnitude_confidence, 0.75)
        self.assertFalse(decision.accepted); self.assertEqual(decision.issue, "low_calibrated_confidence")
        self.assertIsNone(decision.final_value)

    def test_zero_is_accepted_whatever_the_color(self) -> None:
        probabilities = np.zeros(45); probabilities[22] = 1.0
        decision = decode_battle_cost_probabilities(probabilities, color_state="negative", policy=BattleCostAcceptancePolicy(unknown_color_value_threshold=0.5))
        self.assertTrue(decision.accepted); self.assertEqual(decision.final_value, 0)
        self.assertFalse(decision.color_disagrees)

    def test_default_game_mode_range_is_negative_five_through_eleven(self) -> None:
        probabilities = np.zeros(45); probabilities[16] = 1.0  # value -6
        decision = decode_battle_cost_probabilities(
            probabilities,
            color_state="unknown",
            policy=BattleCostAcceptancePolicy(),
        )
        self.assertFalse(decision.accepted)
        self.assertEqual(decision.issue, "outside_game_mode_range")

    def test_layer_preprocesses_bgr_to_shared_contract(self) -> None:
        session = _Session()
        binding = OrtSessionBinding(session, Path("cost.onnx"), "hash", ("CPUExecutionProvider",), None, None)
        layer = BattleCostModelLayer(BattleCostModelConfig(Path("cost.onnx"), policy=BattleCostAcceptancePolicy(unknown_color_value_threshold=0.5)), binding=binding)
        image = np.zeros((160, 192, 3), dtype=np.uint8); image[:, :, 2] = 255
        layer.predict(image, "nonnegative")
        self.assertEqual(session.tensor.shape, (1, 3, 160, 192))
        np.testing.assert_allclose(session.tensor[0, :, 0, 0], [1.0, -1.0, -1.0])

    def test_layer_records_one_bounded_stage_per_batch_operation(self) -> None:
        session = _Session()
        binding = OrtSessionBinding(session, Path("cost.onnx"), "hash", ("CPUExecutionProvider",), None, None)
        with tempfile.TemporaryDirectory() as directory:
            trace_path = Path(directory) / "cost.pipeline-trace.json"
            profiler = PipelineProfiler(trace_path)
            layer = BattleCostModelLayer(
                BattleCostModelConfig(Path("cost.onnx")),
                binding=binding,
                profiler=profiler,
            )
            layer.predict(np.zeros((160, 192, 3), dtype=np.uint8), "nonnegative")
            profiler.finalize(success=True)
            events = json.loads(trace_path.read_text(encoding="utf-8"))["traceEvents"]
        stages = {event["name"]: event["args"] for event in events}
        self.assertEqual(stages["model.battle_cost.preprocess"]["items"], 1)
        self.assertEqual(stages["model.battle_cost.session_run"]["batch_size"], 1)
        self.assertEqual(stages["model.battle_cost.session_run"]["input_shape"], [1, 3, 160, 192])
        self.assertEqual(stages["model.battle_cost.postprocess"]["items"], 1)
