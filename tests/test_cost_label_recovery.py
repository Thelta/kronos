from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from kronos_analyzer.config import CostLabelRecoveryConfig
from kronos_analyzer.cost_label_recovery import CostLabelRecoverer, CostLabelRecovery
from kronos_analyzer.raid_tracker import RaidTracker
from kronos_analyzer.schemas import OCRDump, OCRLine
from kronos_analyzer.battle_cost_recognition import (
    BattleCostAcceptancePolicy, decode_battle_cost_probabilities,
)


def label(text="COST", score=0.98):
    return OCRLine(text, score, [[120, 120], [160, 120], [160, 140], [120, 140]])


def engine(readings):
    return SimpleNamespace(
        recognize_crops=Mock(return_value=readings),
        detect_text=Mock(return_value=[]),
    )


@pytest.mark.parametrize("text,score", [
    ("", 0.99), ("OST", 0.99), ("ICOST", 0.99), ("COST8", 0.99),
    ("5", 1.0), ("COST", 0.89), ("COST", float("nan")), ("COST", None),
])
def test_old_location_does_not_authorize_classification(text, score):
    image = np.zeros((200, 300, 3), dtype=np.uint8)
    recoverer = CostLabelRecoverer()
    recoverer.observe(label(), image.shape)
    ocr = engine([OCRLine(text, score, [])])
    result = recoverer.recover(image, ocr, video_time_ms=1000)
    assert result.line is None
    ocr.recognize_crops.assert_called_once()
    ocr.detect_text.assert_not_called()


def test_current_text_verifies_without_detector_and_padding_does_not_inflate_box():
    image = np.zeros((200, 300, 3), dtype=np.uint8)
    recoverer = CostLabelRecoverer()
    recoverer.observe(label(), image.shape)
    ocr = engine([OCRLine("COST", 0.98, [])])
    result = recoverer.recover(image, ocr, video_time_ms=1000)
    assert result.line.box == label().box
    assert ocr.recognize_crops.call_args.args[0][0].shape == (24, 48, 3)
    ocr.detect_text.assert_not_called()
    assert result.evidence["method"] == "label_recognition"


def test_tile_discovers_without_previous_ocr_and_maps_coordinates():
    image = np.zeros((200, 300, 3), dtype=np.uint8)
    recoverer = CostLabelRecoverer()
    ocr = engine([OCRLine("COST", 0.98, [])])
    ocr.detect_text.return_value = [[[20, 40], [100, 40], [100, 80], [20, 80]]]
    result = recoverer.recover(image, ocr, video_time_ms=0)
    assert result.line.box == [[160, 120], [200, 120], [200, 140], [160, 140]]
    assert result.evidence["method"] == "tile_discovery"
    ocr.detect_text.reset_mock()
    result = recoverer.recover(image, ocr, video_time_ms=200)
    assert result.line is not None
    ocr.detect_text.assert_not_called()


def test_ambiguous_discovery_abstains_and_cooldown_bounds_detector_work():
    image = np.zeros((200, 300, 3), dtype=np.uint8)
    recoverer = CostLabelRecoverer()
    ocr = engine([label(), label()])
    ocr.detect_text.return_value = [label().box, label().box]
    assert recoverer.recover(image, ocr, video_time_ms=0).line is None
    for ms in [200, 400, 1000, 9999]:
        assert recoverer.recover(image, ocr, video_time_ms=ms).line is None
    assert ocr.detect_text.call_count == 1
    recoverer.recover(image, ocr, video_time_ms=10000)
    assert ocr.detect_text.call_count == 2


def test_resolution_change_discards_old_position():
    recoverer = CostLabelRecoverer()
    recoverer.observe(label(), (200, 300, 3))
    ocr = engine([])
    result = recoverer.recover(np.zeros((400, 600, 3), np.uint8), ocr, video_time_ms=1000)
    assert result.line is None
    ocr.recognize_crops.assert_not_called()
    ocr.detect_text.assert_called_once()


def test_disabled_recovery_does_no_work():
    recoverer = CostLabelRecoverer(CostLabelRecoveryConfig(enabled=False))
    ocr = engine([])
    assert recoverer.recover(np.zeros((200, 300, 3), np.uint8), ocr, video_time_ms=0).line is None
    ocr.detect_text.assert_not_called()
    ocr.recognize_crops.assert_not_called()


@pytest.mark.parametrize("kwargs", [
    {"min_confidence": 0}, {"recognition_padding": (-0.1,)},
    {"discovery_regions": ((0, 0, 1.1, 1),)}, {"discovery_interval_ms": 0},
])
def test_invalid_policy_is_rejected(kwargs):
    with pytest.raises(ValueError):
        CostLabelRecoveryConfig(**kwargs)


def test_precomputed_recovery_is_reused_without_another_ocr_call():
    from kronos_analyzer.video import build_scene_observation

    image = np.zeros((200, 300, 3), np.uint8)
    ocr = engine([OCRLine("COST", 0.98, [])])
    ocr.detect_text.return_value = [[[20, 40], [100, 40], [100, 80], [20, 80]]]
    dump = OCRDump("frame", 0, "", [])
    classifier = SimpleNamespace(predict=Mock())
    preparation = RaidTracker(cost_classifier=classifier)
    preparation.extract(dump, image, ocr, frame_index=0, video_time_ms=0,
                        cost_decision=None, skill_detections=())
    recovered = preparation.last_cost_label_recovery
    assert recovered.line is not None
    assert preparation.prepared_cost_classifier_input(image) is not None
    calls = ocr.recognize_crops.call_count, ocr.detect_text.call_count
    probabilities = [0.0] * 45
    probabilities[26] = 1.0
    decision = decode_battle_cost_probabilities(
        probabilities, color_state="nonnegative", policy=BattleCostAcceptancePolicy(),
    )
    reducer = RaidTracker(cost_classifier=classifier)
    observation = build_scene_observation(
        frame_index=0, video_time_ms=0, dump=dump, image_array=image,
        engine=ocr, image_stem="frame", detected_scene="raid", raid_tracker=reducer,
        precomputed_inference=True, cost_decision=decision,
        cost_label_recovery=recovered,
    )
    assert observation.raid.cost == 4
    assert (ocr.recognize_crops.call_count, ocr.detect_text.call_count) == calls
    classifier.predict.assert_not_called()


def test_precomputed_abstention_does_not_repeat_discovery():
    tracker = RaidTracker(cost_classifier=SimpleNamespace(predict=Mock()))
    ocr = engine([])
    result = tracker.extract(OCRDump("frame", 0, "", []),
                             np.zeros((200, 300, 3), np.uint8), ocr,
                             cost_label_recovery=CostLabelRecovery())
    assert result.cost is None
    ocr.detect_text.assert_not_called()
    ocr.recognize_crops.assert_not_called()
