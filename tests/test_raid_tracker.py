from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from kronos_analyzer.raid import RaidResult
from kronos_analyzer.raid_tracker import (
    AxisAlignedBox,
    RaidFieldTracker,
    RaidTracker,
    _mean_frame_brightness,
    detect_cost_color,
)
from kronos_analyzer.battle_cost_recognition import (
    BattleCostAcceptancePolicy,
    decode_battle_cost_probabilities,
)
from kronos_analyzer.cost_badge_localization import CostBadgeBox, CostBadgeLocalization
from kronos_analyzer.schemas import OCRDump, OCRLine


def _make_dump(
    hp_text: str = "50000/100000",
    timer_text: str = "03:00.000",
    cost_text: str | None = "3",
    hp_box: list[list[float]] | None = None,
    timer_box: list[list[float]] | None = None,
    cost_label_box: list[list[float]] | None = None,
    cost_box: list[list[float]] | None = None,
) -> OCRDump:
    if hp_box is None:
        hp_box = [[1200, 50], [1360, 50], [1360, 80], [1200, 80]]
    if timer_box is None:
        timer_box = [[2200, 50], [2300, 50], [2300, 80], [2200, 80]]
    if cost_label_box is None:
        cost_label_box = [[1550, 1280], [1625, 1280], [1625, 1316], [1550, 1316]]
    if cost_box is None:
        cost_box = [[1560, 1314], [1608, 1314], [1608, 1365], [1560, 1365]]
    lines = [
        OCRLine(text=hp_text, score=0.95, box=hp_box),
        OCRLine(text=timer_text, score=0.95, box=timer_box),
    ]
    if cost_text is not None:
        lines.extend([
            OCRLine(text="COST", score=0.99, box=cost_label_box),
            OCRLine(text=cost_text, score=0.99, box=cost_box),
        ])
    return OCRDump(
        image="test.png",
        line_count=len(lines),
        combined_text="\n".join(l.text for l in lines),
        lines=lines,
    )


def _make_image(w: int = 2560, h: int = 1440) -> np.ndarray:
    return np.zeros((h, w, 3), dtype=np.uint8)


def _make_cost_color_image(state: str) -> np.ndarray:
    image = _make_image()
    color = (0, 150, 255) if state == "negative" else (255, 174, 0)
    # Badge body bounds derived from the native asset and default COST label.
    image[1312:1380, 1530:1633] = color
    return image


def _make_engine() -> MagicMock:
    return MagicMock()


def _set_local_cost_candidate(
    engine: MagicMock,
    text: str,
    *,
    score: float = 0.98,
    box: list[list[float]] | None = None,
) -> None:
    engine.detect_text.return_value = [
        box
        or [[90.0, 20.0], [140.0, 20.0], [140.0, 72.0], [90.0, 72.0]]
    ]
    engine.recognize_crops.return_value = [
        OCRLine(text=text, score=score, box=[])
    ]


class TestColdStart:
    def test_first_frames_no_fallback(self):
        tracker = RaidTracker()
        engine = _make_engine()
        image = _make_image()

        r1 = tracker.extract(_make_dump("50000/100000", "03:00.000"), image, engine)
        assert r1.boss_remaining_hp == 50000
        assert r1.boss_total_hp == 100000
        assert r1.timer == "03:00.000"
        assert r1.cost is None

        r2 = tracker.extract(_make_dump("45000/100000", "02:55.000"), image, engine)
        assert r2.boss_remaining_hp == 45000
        assert r2.timer == "02:55.000"
        assert r2.cost is None

        engine.recognize_crops.assert_not_called()


class TestEMAConvergence:
    def test_avg_box_after_5_frames(self):
        ft = RaidFieldTracker()
        boxes = [
            AxisAlignedBox(100, 50, 200, 80),
            AxisAlignedBox(102, 52, 202, 82),
            AxisAlignedBox(98, 48, 198, 78),
            AxisAlignedBox(104, 54, 204, 84),
            AxisAlignedBox(100, 50, 200, 80),
        ]
        for box in boxes:
            ft.update_box(box)

        assert ft.sample_count == 5
        assert ft.avg_box is not None
        # First box sets initial, subsequent apply EMA
        # Values should be near 100, 50, 200, 80 (the mean-ish)
        assert 98 < ft.avg_box.left < 104
        assert 48 < ft.avg_box.top < 54
        assert 198 < ft.avg_box.right < 204
        assert 78 < ft.avg_box.bottom < 84


class TestHPParseFailure:
    def test_none_hp_holds_last_valid_without_recognition(self):
        tracker = RaidTracker()
        engine = _make_engine()
        image = _make_image()

        # 3 good frames to build up bbox
        for hp in ["50000/100000", "48000/100000", "46000/100000"]:
            tracker.extract(_make_dump(hp, "03:00.000"), image, engine)

        result = tracker.extract(
            _make_dump("garbled", "02:50.000"), image, engine
        )
        engine.recognize_crops.assert_not_called()
        assert result.boss_remaining_hp == 46000
        assert result.boss_total_hp == 100000
        evidence = tracker.last_field_diagnostics["boss_hp"]
        assert evidence["fallback"] is None
        assert evidence["selected_source"] == "held_last_valid"


class TestHPIncrease:
    def test_hp_increase_holds_last_valid_without_recognition(self):
        tracker = RaidTracker()
        engine = _make_engine()
        image = _make_image()

        for hp in ["50000/100000", "48000/100000", "46000/100000"]:
            tracker.extract(_make_dump(hp, "03:00.000"), image, engine)

        result = tracker.extract(
            _make_dump("60000/100000", "02:50.000"), image, engine
        )
        engine.recognize_crops.assert_not_called()
        assert result.boss_remaining_hp == 46000
        assert tracker.prev_remaining_hp == 46000


class TestTotalHPChange:
    def test_total_hp_change_holds_last_valid_without_recognition(self):
        tracker = RaidTracker()
        engine = _make_engine()
        image = _make_image()

        for hp in ["50000/100000", "48000/100000", "46000/100000"]:
            tracker.extract(_make_dump(hp, "03:00.000"), image, engine)

        result = tracker.extract(
            _make_dump("44000/200000", "02:50.000"), image, engine
        )
        engine.recognize_crops.assert_not_called()
        assert result.boss_total_hp == 100000
        assert result.boss_remaining_hp == 46000


class TestTimerIncrease:
    def test_timer_increase_holds_last_valid_without_recognition(self):
        tracker = RaidTracker()
        engine = _make_engine()
        image = _make_image()

        # Use decreasing timers (< 3s gap so no team change)
        for timer in ["03:00.000", "02:59.000", "02:58.000"]:
            tracker.extract(_make_dump("50000/100000", timer), image, engine)

        result = tracker.extract(
            _make_dump("49000/100000", "02:59.500"), image, engine
        )
        engine.recognize_crops.assert_not_called()
        assert result.timer == "02:58.000"

    def test_invalid_timer_fallback_holds_last_valid_without_advancing_state(self):
        tracker = RaidTracker()
        engine = _make_engine()
        image = _make_image()

        for timer in ["03:00.000", "02:59.000", "02:58.000"]:
            tracker.extract(_make_dump("50000/100000", timer), image, engine)

        result = tracker.extract(
            _make_dump("49000/100000", "02:59.000"), image, engine
        )

        assert result.timer == "02:58.000"
        assert tracker.prev_timer_text == "02:58.000"
        assert tracker.prev_timer_ms == 178_000
        assert tracker.timer_tracker.sample_count == 3
        evidence = tracker.last_field_diagnostics["timer"]
        assert evidence["fallback"] is None
        assert evidence["primary"]["issue"] == "timer_increased"
        assert evidence["selected_source"] == "held_last_valid"
        engine.recognize_crops.assert_not_called()


class TestAnomalyHolding:
    def test_last_valid_result_is_held_without_secondary_recognition(self):
        tracker = RaidTracker()
        engine = _make_engine()
        image = _make_image()

        for hp in ["50000/100000", "48000/100000", "46000/100000"]:
            tracker.extract(_make_dump(hp, "03:00.000"), image, engine)

        result = tracker.extract(
            _make_dump("garbled", "02:50.000"), image, engine
        )
        assert result.boss_remaining_hp == 46000
        assert result.boss_total_hp == 100000
        assert tracker.prev_remaining_hp == 46000
        assert tracker.last_field_diagnostics["boss_hp"]["selected_source"] == "held_last_valid"
        engine.recognize_crops.assert_not_called()

    def test_parseable_invalid_primary_is_not_committed(self):
        tracker = RaidTracker()
        engine = _make_engine()
        image = _make_image()

        for timer in ["02:14.566", "02:14.366", "02:14.166"]:
            tracker.extract(
                _make_dump("30,933,709/50,000,000", timer), image, engine
            )

        result = tracker.extract(
            _make_dump("30.930.615/50.000,0001", "02:13.966"), image, engine
        )

        assert (result.boss_remaining_hp, result.boss_total_hp) == (
            30_933_709,
            50_000_000,
        )
        assert (tracker.prev_remaining_hp, tracker.prev_total_hp) == (
            30_933_709,
            50_000_000,
        )
        assert tracker.hp_tracker.sample_count == 3
        evidence = tracker.last_field_diagnostics["boss_hp"]
        assert evidence["primary"]["value"] == [30_930_615, 500_000_001]
        assert evidence["fallback"] is None
        assert evidence["accepted"] is False
        assert evidence["selected_source"] == "held_last_valid"
        engine.recognize_crops.assert_not_called()


class TestTeamChange:
    def test_timer_jump_resets_prev_no_reocr(self):
        tracker = RaidTracker()
        engine = _make_engine()
        image = _make_image()

        for hp, timer in [
            ("50000/100000", "03:00.000"),
            ("48000/100000", "02:55.000"),
            ("46000/100000", "02:50.000"),
        ]:
            tracker.extract(_make_dump(hp, timer), image, engine)

        # Timer jumps up by >= 3s — team change
        result = tracker.extract(
            _make_dump("100000/100000", "03:00.000"), image, engine
        )
        # Should NOT trigger re-OCR because prev values were reset
        engine.recognize_crops.assert_not_called()
        assert result.boss_remaining_hp == 100000
        assert result.timer == "03:00.000"

        # Bbox trackers should still have samples
        assert tracker.hp_tracker.sample_count >= 3
        assert tracker.timer_tracker.sample_count >= 3


class LegacyCostTracking:
    def test_classifier_repairs_stable_ocr_disagreement_only_after_temporal_support(self):
        class Classifier:
            def predict(self, image, color_state):
                probabilities = np.zeros(45)
                probabilities[29] = 1.0  # value 7
                return decode_battle_cost_probabilities(
                    probabilities,
                    color_state=color_state,
                    policy=BattleCostAcceptancePolicy(unknown_color_value_threshold=0.5),
                )

        tracker = RaidTracker(cost_classifier=Classifier())
        engine = _make_engine()
        first = tracker.extract(
            _make_dump(cost_text="9"), _make_cost_color_image("nonnegative"), engine
        )
        second = tracker.extract(
            _make_dump(timer_text="02:59.000", cost_text="9"),
            _make_cost_color_image("nonnegative"), engine,
        )
        assert first.cost == 9
        assert second.cost == 7
        assert tracker.last_field_diagnostics["cost"]["classifier_selected"] == "temporal_disagreement_repair"

    def test_local_detection_fallback_works_before_digit_tracker_training(self):
        tracker = RaidTracker()
        engine = _make_engine()
        _set_local_cost_candidate(engine, "2", score=0.9978)

        result = tracker.extract(
            _make_dump(cost_text="garbled"),
            _make_cost_color_image("nonnegative"),
            engine,
        )

        evidence = tracker.last_field_diagnostics["cost"]
        assert result.cost == 2
        assert tracker.nonnegative_cost_tracker.sample_count == 0
        assert evidence["fallback_method"] == "local_detection"
        assert evidence["selected_source"] == "fallback"
        assert evidence["fallback"]["confidence"] == 0.9978
        engine.detect_text.assert_called_once()

    def test_local_detection_crop_includes_complete_cost_label(self):
        tracker = RaidTracker()
        engine = _make_engine()
        engine.detect_text.return_value = []
        image = _make_image()
        image[1280:1316] = (10, 20, 30)
        image[1316:1406] = (40, 50, 60)

        result = tracker.extract(
            _make_dump(cost_text="garbled"),
            image,
            engine,
        )

        evidence = tracker.last_field_diagnostics["cost"]
        detection_crop = engine.detect_text.call_args.args[0]
        assert result.cost is None
        assert evidence["region_xyxy"][1] == 1280
        assert detection_crop.shape == (126, 150, 3)
        assert np.all(detection_crop[:36] == (10, 20, 30))
        assert np.all(detection_crop[36:] == (40, 50, 60))
        assert evidence["selected_source"] == "missing"
        engine.recognize_crops.assert_not_called()

    def test_low_confidence_parseable_cost_fallback_is_rejected(self):
        tracker = RaidTracker()
        engine = _make_engine()
        _set_local_cost_candidate(engine, "2", score=0.28177)

        result = tracker.extract(
            _make_dump(cost_text="garbled"),
            _make_cost_color_image("nonnegative"),
            engine,
        )

        evidence = tracker.last_field_diagnostics["cost"]
        assert result.cost is None
        assert evidence["selected_source"] == "missing"
        assert evidence["fallback"]["confidence"] == 0.28177
        assert evidence["local_detection_candidates"][0]["issue"] == "cost_low_confidence"

    def test_local_detection_selects_highest_confidence_parseable_candidate(self):
        tracker = RaidTracker()
        engine = _make_engine()
        engine.detect_text.return_value = [
            [[75.0, 20.0], [105.0, 20.0], [105.0, 66.0], [75.0, 66.0]],
            [[110.0, 20.0], [140.0, 20.0], [140.0, 66.0], [110.0, 66.0]],
        ]
        engine.recognize_crops.return_value = [
            OCRLine(text="1", score=0.72, box=[]),
            OCRLine(text="2", score=0.96, box=[]),
        ]

        result = tracker.extract(
            _make_dump(cost_text="garbled"),
            _make_cost_color_image("nonnegative"),
            engine,
        )

        evidence = tracker.last_field_diagnostics["cost"]
        assert result.cost == 2
        assert [candidate["parsed_value"] for candidate in evidence["local_detection_candidates"]] == [1, 2]
        assert [
            candidate.get("selected", False)
            for candidate in evidence["local_detection_candidates"]
        ] == [False, True]
        assert evidence["fallback"]["confidence"] == 0.96

    def test_skewed_cost_uses_axis_aligned_current_box(self):
        tracker = RaidTracker()
        engine = _make_engine()
        skewed_box = [
            [1568, 1314],
            [1608, 1334],
            [1583, 1378],
            [1543, 1358],
        ]
        engine.recognize_crops.return_value = [
            OCRLine(text="7", score=0.99652, box=[])
        ]

        result = tracker.extract(
            _make_dump(cost_text="1", cost_box=skewed_box),
            _make_cost_color_image("nonnegative"),
            engine,
        )

        crop = engine.recognize_crops.call_args.args[0][0]
        evidence = tracker.last_field_diagnostics["cost"]
        assert crop.shape == (88, 89, 3)
        assert result.cost == 7
        assert tracker.prev_cost == 7
        assert tracker.nonnegative_cost_tracker.sample_count == 0
        assert evidence["initial_issue"] == "cost_bbox_skewed"
        assert evidence["primary"]["value"] == 1
        assert evidence["primary"]["issue"] == "cost_bbox_skewed"
        assert evidence["fallback"]["value"] == 7
        assert evidence["fallback"]["confidence"] == 0.99652
        assert evidence["fallback"]["region_xyxy"] == [1531, 1302, 1620, 1390]
        assert evidence["fallback_method"] == "axis_aligned_current_bbox"
        assert evidence["selected_source"] == "fallback"
        assert evidence["bbox_skew_degrees"] == pytest.approx(26.565, abs=0.001)

    def test_skewed_cost_applies_authoritative_negative_sign(self):
        tracker = RaidTracker()
        engine = _make_engine()
        skewed_box = [
            [1568, 1314],
            [1608, 1334],
            [1583, 1378],
            [1543, 1358],
        ]
        engine.recognize_crops.return_value = [
            OCRLine(text="5", score=0.98, box=[])
        ]

        result = tracker.extract(
            _make_dump(cost_text="5", cost_box=skewed_box),
            _make_cost_color_image("negative"),
            engine,
        )

        evidence = tracker.last_field_diagnostics["cost"]
        assert result.cost == -5
        assert evidence["fallback"]["raw_value"] == 5
        assert evidence["fallback"]["value"] == -5
        assert evidence["selected_source"] == "fallback"

    def test_failed_skewed_cost_is_missing_and_does_not_update_state(self):
        tracker = RaidTracker()
        engine = _make_engine()
        skewed_box = [
            [1568, 1314],
            [1608, 1334],
            [1583, 1378],
            [1543, 1358],
        ]
        engine.recognize_crops.return_value = [
            OCRLine(text="garbled", score=0.2, box=[])
        ]

        result = tracker.extract(
            _make_dump(cost_text="1", cost_box=skewed_box),
            _make_cost_color_image("nonnegative"),
            engine,
        )

        evidence = tracker.last_field_diagnostics["cost"]
        assert result.cost is None
        assert tracker.prev_cost is None
        assert tracker.nonnegative_cost_tracker.sample_count == 0
        assert evidence["fallback"]["issue"] == "cost_parse_failure"
        assert evidence["selected_source"] == "missing"
        assert evidence["final_issue"] == "cost_bbox_skewed"

    def test_nearly_horizontal_cost_keeps_primary_without_reocr(self):
        tracker = RaidTracker()
        engine = _make_engine()
        nearly_horizontal_box = [
            [1560, 1314],
            [1608, 1322],
            [1608, 1373],
            [1560, 1365],
        ]

        result = tracker.extract(
            _make_dump(cost_text="7", cost_box=nearly_horizontal_box),
            _make_cost_color_image("nonnegative"),
            engine,
        )

        assert result.cost == 7
        assert tracker.nonnegative_cost_tracker.sample_count == 1
        assert tracker.last_field_diagnostics["cost"]["selected_source"] == "primary"
        assert tracker.last_field_diagnostics["cost"]["fallback_method"] is None
        engine.recognize_crops.assert_not_called()

    def test_orange_is_authoritative_for_primary_sign(self):
        tracker = RaidTracker()
        engine = _make_engine()

        result = tracker.extract(
            _make_dump(cost_text="5"),
            _make_cost_color_image("negative"),
            engine,
        )

        assert result.cost == -5
        evidence = tracker.last_field_diagnostics["cost"]
        assert evidence["primary"]["raw_value"] == 5
        assert evidence["primary"]["value"] == -5
        assert evidence["color_evidence"]["state"] == "negative"
        assert tracker.negative_cost_tracker.sample_count == 1
        assert tracker.nonnegative_cost_tracker.sample_count == 0

    def test_blue_is_authoritative_and_preserves_zero(self):
        tracker = RaidTracker()
        engine = _make_engine()
        image = _make_cost_color_image("nonnegative")

        positive = tracker.extract(_make_dump(cost_text="-5"), image, engine)
        zero = tracker.extract(
            _make_dump(timer_text="02:59.000", cost_text="0"), image, engine
        )

        assert positive.cost == 5
        assert zero.cost == 0
        assert tracker.negative_cost_tracker.sample_count == 0
        assert tracker.nonnegative_cost_tracker.sample_count == 2

    def test_unknown_color_preserves_ocr_sign_and_does_not_update_boxes(self):
        tracker = RaidTracker()
        engine = _make_engine()

        result = tracker.extract(
            _make_dump(cost_text="-5"), _make_image(), engine
        )

        assert result.cost == -5
        assert tracker.last_field_diagnostics["cost"]["color_evidence"]["state"] == "unknown"
        assert tracker.negative_cost_tracker.sample_count == 0
        assert tracker.nonnegative_cost_tracker.sample_count == 0

    def test_negative_and_nonnegative_fallback_boxes_are_separate(self):
        tracker = RaidTracker()
        engine = _make_engine()
        negative_box = [[1500, 1314], [1608, 1314], [1608, 1365], [1500, 1365]]
        nonnegative_box = [[1560, 1314], [1608, 1314], [1608, 1365], [1560, 1365]]

        for index in range(3):
            tracker.extract(
                _make_dump(
                    timer_text=f"02:5{9-index}.000",
                    cost_text="-5",
                    cost_box=negative_box,
                ),
                _make_cost_color_image("negative"),
                engine,
            )
            tracker.extract(
                _make_dump(
                    timer_text=f"02:5{8-index}.500",
                    cost_text="5",
                    cost_box=nonnegative_box,
                ),
                _make_cost_color_image("nonnegative"),
                engine,
            )

        assert tracker.negative_cost_tracker.avg_box is not None
        assert tracker.nonnegative_cost_tracker.avg_box is not None
        assert tracker.negative_cost_tracker.avg_box.left == 1500
        assert tracker.nonnegative_cost_tracker.avg_box.left == 1560

    def test_orange_normalizes_local_detection_fallback(self):
        tracker = RaidTracker()
        engine = _make_engine()
        image = _make_cost_color_image("negative")
        negative_box = [[1500, 1314], [1608, 1314], [1608, 1365], [1500, 1365]]

        for cost in ["-3", "-4", "-5"]:
            tracker.extract(
                _make_dump(cost_text=cost, cost_box=negative_box), image, engine
            )

        _set_local_cost_candidate(engine, "3")
        result = tracker.extract(
            _make_dump(cost_text="garbled"), image, engine
        )

        crop = engine.recognize_crops.call_args.args[0][0]
        evidence = tracker.last_field_diagnostics["cost"]
        assert crop.shape == (76, 74, 3)
        assert result.cost == -3
        assert evidence["selected_source"] == "fallback"
        assert evidence["fallback_bbox_state"] == "negative"
        assert evidence["fallback_method"] == "local_detection"
        assert evidence["fallback"]["raw_value"] == 3
        assert evidence["fallback"]["value"] == -3

    def test_reocr_triggered_on_invalid_cost(self):
        tracker = RaidTracker()
        engine = _make_engine()
        training_image = _make_cost_color_image("nonnegative")

        for cost in ["3", "4", "5"]:
            tracker.extract(
                _make_dump("50000/100000", "03:00.000", cost),
                training_image,
                engine,
            )

        _set_local_cost_candidate(engine, "-11", score=0.9)
        result = tracker.extract(
            _make_dump("49000/100000", "02:59.000", "12"),
            _make_image(),
            engine,
        )

        engine.recognize_crops.assert_called_once()
        assert result.cost == -11

    def test_reocr_cost_uses_label_anchored_local_detection(self):
        tracker = RaidTracker()
        engine = _make_engine()
        training_image = _make_cost_color_image("nonnegative")

        for cost in ["3", "4", "5"]:
            tracker.extract(
                _make_dump("50000/100000", "03:00.000", cost),
                training_image,
                engine,
            )

        _set_local_cost_candidate(engine, "2", score=0.9)
        result = tracker.extract(
            _make_dump("49000/100000", "02:59.000", "garbled"),
            _make_image(),
            engine,
        )

        crop = engine.recognize_crops.call_args.args[0][0]
        assert crop.shape == (76, 74, 3)
        assert result.cost == 2
        assert tracker.last_field_diagnostics["cost"]["region_xyxy"] == [
            1512,
            1280,
            1662,
            1406,
        ]
        assert (
            tracker.last_field_diagnostics["cost"]["fallback_method"]
            == "local_detection"
        )

    def test_average_box_remains_backup_without_label_anchor(self):
        tracker = RaidTracker()
        engine = _make_engine()
        tracker.nonnegative_cost_tracker = RaidFieldTracker(
            avg_box=AxisAlignedBox(left=1560, top=1314, right=1608, bottom=1365),
            sample_count=3,
        )
        engine.recognize_crops.return_value = [
            OCRLine(text="2", score=0.9, box=[])
        ]

        result = tracker.extract(
            _make_dump("49000/100000", "02:59.000", cost_text=None),
            _make_image(),
            engine,
        )

        crop = engine.recognize_crops.call_args.args[0][0]
        assert crop.shape == (75, 72, 3)
        assert result.cost == 2
        assert tracker.last_field_diagnostics["cost"]["fallback_method"] == "averaged_bbox"
        engine.detect_text.assert_not_called()

    def test_negative_to_positive_cost_uses_negative_fallback(self):
        tracker = RaidTracker()
        engine = _make_engine()
        image = _make_cost_color_image("negative")

        for cost in ["3", "4", "-5"]:
            tracker.extract(
                _make_dump("50000/100000", "03:00.000", cost), image, engine
            )

        _set_local_cost_candidate(engine, "-5")
        result = tracker.extract(
            _make_dump("49000/100000", "02:59.000", "5"),
            _make_image(),
            engine,
        )

        assert result.cost == -5
        assert tracker.prev_cost == -5
        assert tracker.last_field_diagnostics["cost"]["selected_source"] == "fallback"

    def test_negative_to_zero_cost_is_verified(self):
        tracker = RaidTracker()
        engine = _make_engine()
        image = _make_cost_color_image("negative")

        for cost in ["3", "4", "-5"]:
            tracker.extract(
                _make_dump("50000/100000", "03:00.000", cost), image, engine
            )

        _set_local_cost_candidate(engine, "-5")
        result = tracker.extract(
            _make_dump("49000/100000", "02:59.000", "0"),
            _make_image(),
            engine,
        )

        assert result.cost == -5
        assert tracker.last_field_diagnostics["cost"]["selected_source"] == "fallback"

    def test_verified_non_negative_transition_keeps_primary(self):
        tracker = RaidTracker()
        engine = _make_engine()
        image = _make_cost_color_image("negative")

        for cost in ["3", "4", "-5"]:
            tracker.extract(
                _make_dump("50000/100000", "03:00.000", cost), image, engine
            )

        _set_local_cost_candidate(engine, "0")
        result = tracker.extract(
            _make_dump("49000/100000", "02:59.000", "0"),
            _make_image(),
            engine,
        )

        assert result.cost == 0
        assert tracker.prev_cost == 0
        assert tracker.last_field_diagnostics["cost"]["selected_source"] == "primary"

    def test_invalid_cost_does_not_update_tracker_box(self):
        tracker = RaidTracker()
        engine = _make_engine()
        training_image = _make_cost_color_image("nonnegative")

        for cost in ["3", "4", "5"]:
            tracker.extract(
                _make_dump("50000/100000", "03:00.000", cost),
                training_image,
                engine,
            )

        assert tracker.nonnegative_cost_tracker.sample_count == 3
        _set_local_cost_candidate(engine, "garbled", score=0.1)
        result = tracker.extract(
            _make_dump("49000/100000", "02:59.000", "garbled"),
            _make_image(),
            engine,
        )

        assert result.cost is None
        assert tracker.nonnegative_cost_tracker.sample_count == 3

    def test_cost_can_jump_without_triggering_anomaly(self):
        tracker = RaidTracker()
        engine = _make_engine()
        image = _make_image()

        result_1 = tracker.extract(_make_dump("50000/100000", "03:00.000", "0"), image, engine)
        result_2 = tracker.extract(_make_dump("49000/100000", "02:59.000", "11"), image, engine)
        result_3 = tracker.extract(_make_dump("48000/100000", "02:58.000", "-11"), image, engine)

        assert result_1.cost == 0
        assert result_2.cost == 11
        assert result_3.cost == -11
        engine.recognize_crops.assert_not_called()


class TestClassifierOnlyCost:
    class _Classifier:
        def __init__(self, value: int, *, accepted: bool = True) -> None:
            self.value = value
            self.accepted = accepted
            self.calls: list[tuple[object, str]] = []

        def predict(self, image, color_state):
            self.calls.append((image, color_state))
            probabilities = np.zeros(45)
            probabilities[self.value + 22] = 1.0 if self.accepted else 0.9
            if not self.accepted:
                probabilities[22] = 0.1
            policy = BattleCostAcceptancePolicy(
                unknown_color_value_threshold=0.5 if self.accepted else 0.95,
            )
            return decode_battle_cost_probabilities(
                probabilities, color_state=color_state, policy=policy
            )

    @staticmethod
    def _label_without_numeric_value() -> OCRDump:
        dump = _make_dump(cost_text=None)
        dump.lines.append(OCRLine(
            text="COST", score=0.99,
            box=[[1550, 1280], [1625, 1280], [1625, 1316], [1550, 1316]],
        ))
        dump.line_count = len(dump.lines)
        return dump

    @staticmethod
    def _cost_image(state: str) -> np.ndarray:
        return np.pad(_make_cost_color_image(state), ((0, 200), (0, 0), (0, 0)))

    def test_classifier_overrides_conflicting_numeric_ocr(self):
        classifier = self._Classifier(7)
        tracker = RaidTracker(cost_classifier=classifier)
        engine = _make_engine()
        result = tracker.extract(_make_dump(cost_text="2"), self._cost_image("nonnegative"), engine)
        assert result.cost == 7
        assert tracker.last_field_diagnostics["cost"]["selected_source"] == "classifier"
        assert len(classifier.calls) == 1

    def test_classifier_works_without_numeric_ocr_value(self):
        classifier = self._Classifier(4)
        tracker = RaidTracker(cost_classifier=classifier)
        result = tracker.extract(self._label_without_numeric_value(), self._cost_image("nonnegative"), _make_engine())
        assert result.cost == 4
        assert tracker.last_field_diagnostics["cost"]["selected_source"] == "classifier"

    def test_numeric_ocr_alone_never_supplies_cost(self):
        result = RaidTracker().extract(_make_dump(cost_text="9"), _make_image(), _make_engine())
        assert result.cost is None
        assert result.cost != 9

    def test_ocr_cost_mode_accepts_valid_primary_without_secondary_recognition(self):
        engine = _make_engine()
        result = RaidTracker(cost_source="ocr").extract(
            _make_dump(cost_text="9"), _make_image(), engine
        )
        assert result.cost == 9
        engine.detect_text.assert_not_called()
        engine.recognize_crops.assert_not_called()

    def test_ocr_cost_mode_invalid_primary_is_missing_without_secondary_recognition(self):
        engine = _make_engine()
        tracker = RaidTracker(cost_source="ocr")

        result = tracker.extract(
            _make_dump(cost_text="12"), _make_image(), engine
        )

        assert result.cost is None
        evidence = tracker.last_field_diagnostics["cost"]
        assert evidence["primary"]["issue"] == "cost_parse_failure"
        assert evidence["fallback"] is None
        assert evidence["selected_source"] == "missing"
        engine.detect_text.assert_not_called()
        engine.recognize_crops.assert_not_called()

    def test_ocr_cost_mode_skewed_primary_is_missing_without_secondary_recognition(self):
        engine = _make_engine()
        tracker = RaidTracker(cost_source="ocr")
        skewed_box = [
            [1568, 1314],
            [1608, 1334],
            [1583, 1378],
            [1543, 1358],
        ]

        result = tracker.extract(
            _make_dump(cost_text="7", cost_box=skewed_box),
            _make_cost_color_image("nonnegative"),
            engine,
        )

        assert result.cost is None
        evidence = tracker.last_field_diagnostics["cost"]
        assert evidence["primary"]["issue"] == "cost_bbox_skewed"
        assert evidence["fallback"] is None
        assert evidence["selected_source"] == "missing"
        engine.detect_text.assert_not_called()
        engine.recognize_crops.assert_not_called()

    def test_ocr_cost_mode_unverified_sign_transition_is_missing(self):
        engine = _make_engine()
        tracker = RaidTracker(cost_source="ocr")
        negative = _make_cost_color_image("negative")

        first = tracker.extract(_make_dump(cost_text="5"), negative, engine)
        second = tracker.extract(
            _make_dump(timer_text="02:59.000", cost_text="5"),
            _make_image(),
            engine,
        )

        assert first.cost == -5
        assert second.cost is None
        evidence = tracker.last_field_diagnostics["cost"]
        assert evidence["primary"]["issue"] == "cost_sign_transition_unverified"
        assert evidence["fallback"] is None
        assert evidence["selected_source"] == "missing"
        assert tracker.prev_cost == -5
        engine.detect_text.assert_not_called()
        engine.recognize_crops.assert_not_called()

    def test_missing_current_label_without_visual_anchor_leaves_cost_missing(self):
        classifier = self._Classifier(7)
        tracker = RaidTracker(cost_classifier=classifier)
        tracker.cost_label_tracker = RaidFieldTracker(
            avg_box=AxisAlignedBox(1550, 1280, 1625, 1316), sample_count=3
        )
        result = tracker.extract(_make_dump(cost_text=None), _make_image(), _make_engine())
        assert result.cost is None
        assert classifier.calls == []
        assert tracker.last_field_diagnostics["cost"]["final_issue"] == "anchor_unavailable"

    def test_missing_current_label_uses_accepted_visual_match_only(self):
        class Localizer:
            def __init__(self) -> None:
                self.calls = 0

            def localize(self, image, anchor):
                self.calls += 1
                assert anchor is not None
                return CostBadgeLocalization(
                    accepted=True,
                    issue=None,
                    label_box=CostBadgeBox(1550, 1280, 1625, 1316),
                    badge_box=CostBadgeBox(1530, 1274, 1638, 1388),
                    search_region_xyxy=(1450, 1200, 1720, 1440),
                    template_keypoint_count=54,
                    local_keypoint_count=100,
                    good_match_count=9,
                    inlier_count=7,
                    inlier_ratio=7 / 9,
                    scale=0.64,
                    rotation_degrees=0.2,
                )

        classifier = self._Classifier(7)
        tracker = RaidTracker(cost_classifier=classifier)
        tracker.cost_badge_localizer = Localizer()
        image = self._cost_image("nonnegative")
        for _ in range(3):
            tracker.extract(_make_dump(cost_text="2"), image, _make_engine())

        result = tracker.extract(_make_dump(cost_text=None), image, _make_engine())

        assert result.cost == 7
        assert tracker.cost_badge_localizer.calls == 1
        assert tracker.last_field_diagnostics["cost"]["classifier"]["anchor_source"] == "sift"
        assert tracker.last_field_diagnostics["cost"]["color_evidence"]["anchor_source"] == "sift"

    def test_established_anchor_selects_nearest_of_multiple_cost_labels(self):
        classifier = self._Classifier(7)
        tracker = RaidTracker(cost_classifier=classifier)
        image = self._cost_image("nonnegative")
        for _ in range(3):
            tracker.extract(_make_dump(cost_text="2"), image, _make_engine())

        dump = _make_dump(cost_text="2")
        dump.lines.append(OCRLine(
            text="COST8",
            score=0.99,
            box=[[200, 1340], [350, 1340], [350, 1385], [200, 1385]],
        ))
        dump.line_count = len(dump.lines)

        result = tracker.extract(dump, image, _make_engine())

        assert result.cost == 7
        assert tracker.last_field_diagnostics["cost"]["current_label_bbox_xyxy"] == [
            1550,
            1280,
            1625,
            1316,
        ]
        assert len(tracker.last_field_diagnostics["cost"]["cost_label_candidates"]) == 2

    def test_distant_cost_like_line_falls_through_to_sift(self):
        classifier = self._Classifier(7)
        tracker = RaidTracker(cost_classifier=classifier)
        image = self._cost_image("nonnegative")
        for _ in range(3):
            tracker.extract(_make_dump(cost_text="2"), image, _make_engine())

        tracker.cost_badge_localizer = MagicMock()
        tracker.cost_badge_localizer.localize.return_value = CostBadgeLocalization(
            accepted=True,
            issue=None,
            label_box=CostBadgeBox(1550, 1280, 1625, 1316),
            badge_box=CostBadgeBox(1530, 1274, 1638, 1388),
            search_region_xyxy=(1450, 1200, 1720, 1440),
            template_keypoint_count=54,
            local_keypoint_count=100,
            good_match_count=9,
            inlier_count=7,
            inlier_ratio=7 / 9,
            scale=0.64,
            rotation_degrees=0.2,
        )
        dump = _make_dump(cost_text=None)
        dump.lines.append(OCRLine(
            text="COST8",
            score=0.99,
            box=[[200, 1340], [350, 1340], [350, 1385], [200, 1385]],
        ))
        dump.line_count = len(dump.lines)

        result = tracker.extract(dump, image, _make_engine())

        assert result.cost == 7
        tracker.cost_badge_localizer.localize.assert_called_once()
        assert tracker.last_field_diagnostics["cost"]["classifier"]["anchor_source"] == "sift"

    def test_out_of_bounds_current_label_roi_never_calls_classifier(self):
        classifier = self._Classifier(7)
        dump = _make_dump(
            cost_text="9",
            cost_label_box=[[0, 0], [50, 0], [50, 25], [0, 25]],
        )
        result = RaidTracker(cost_classifier=classifier).extract(
            dump, _make_image(), _make_engine()
        )
        assert result.cost is None
        assert classifier.calls == []

    def test_rejected_classifier_and_engine_digit_paths_leave_cost_missing(self):
        classifier = self._Classifier(7, accepted=False)
        engine = _make_engine()
        tracker = RaidTracker(cost_classifier=classifier)
        result = tracker.extract(
            _make_dump(cost_text="3"), self._cost_image("nonnegative"), engine
        )
        assert result.cost is None
        assert tracker.last_field_diagnostics["cost"]["final_issue"] == "low_calibrated_confidence"
        assert engine.detect_text.call_count == 0
        assert engine.recognize_crops.call_count == 0

    def test_classifier_sign_is_kept_when_badge_color_disagrees(self):
        # A red debt badge on a blue floor reads as "nonnegative" color; the
        # model's signed class is the decision and the conflict is recorded.
        classifier = self._Classifier(-5)
        tracker = RaidTracker(cost_classifier=classifier)
        result = tracker.extract(_make_dump(cost_text="2"), self._cost_image("nonnegative"), _make_engine())
        assert result.cost == -5
        evidence = tracker.last_field_diagnostics["cost"]
        assert evidence["color_evidence"]["anchor_source"] == "current"
        assert evidence["classifier"]["color_disagrees"] is True

    def test_established_anchor_prevents_undersized_current_crop(self):
        classifier = self._Classifier(2)
        tracker = RaidTracker(cost_classifier=classifier)
        image = self._cost_image("nonnegative")

        for index in range(3):
            tracker.extract(
                _make_dump(timer_text=f"02:5{9-index}.000", cost_text="2"),
                image,
                _make_engine(),
            )
        stable_crop_shape = classifier.calls[-1][0].shape

        undersized_label = [
            [1563, 1289],
            [1612, 1289],
            [1612, 1307],
            [1563, 1307],
        ]
        result = tracker.extract(
            _make_dump(
                timer_text="02:56.000",
                cost_text="2",
                cost_label_box=undersized_label,
            ),
            image,
            _make_engine(),
        )

        assert result.cost == 2
        assert classifier.calls[-1][0].shape == stable_crop_shape
        diagnostic = tracker.last_field_diagnostics["cost"]["classifier"]
        assert diagnostic["anchor_source"] == "current"
        assert diagnostic["geometry_source"] == "tracked"

    def test_dim_orange_current_box_remains_negative(self):
        image = _make_image(h=1600)
        image[1312:1380, 1530:1633] = (67, 127, 184)
        evidence = detect_cost_color(
            image, AxisAlignedBox(1550, 1280, 1625, 1316), anchor_source="current"
        )
        assert evidence.state == "negative"
        assert evidence.anchor_source == "current"

    def test_badge_mask_ignores_orange_outside_the_badge_body(self):
        image = np.full((1600, 2560, 3), (0, 150, 255), dtype=np.uint8)
        image[1312:1380, 1530:1633] = (255, 174, 0)

        evidence = detect_cost_color(
            image, AxisAlignedBox(1550, 1280, 1625, 1316), anchor_source="current"
        )

        assert evidence.state == "nonnegative"
        assert evidence.blue_support > evidence.orange_support * 3

    def test_mixed_badge_color_abstains_without_dominance(self):
        image = _make_image(h=1600)
        image[1312:1380, 1530:1581] = (0, 150, 255)
        image[1312:1380, 1581:1633] = (255, 174, 0)

        evidence = detect_cost_color(
            image, AxisAlignedBox(1550, 1280, 1625, 1316), anchor_source="current"
        )

        assert evidence.state == "unknown"
        assert evidence.orange_support > 0
        assert evidence.blue_support > 0


class TestBrightnessRecovery:
    def test_opencv_brightness_matches_previous_numpy_calculation(self):
        rng = np.random.default_rng(20260731)
        image = rng.integers(0, 256, size=(1080, 1920, 3), dtype=np.uint8)
        b = image[..., 0].astype(np.float32)
        g = image[..., 1].astype(np.float32)
        r = image[..., 2].astype(np.float32)
        previous = float(np.mean((0.114 * b) + (0.587 * g) + (0.299 * r)))

        actual = _mean_frame_brightness(image)

        assert actual == pytest.approx(previous, abs=2e-5)

    def test_supplied_brightness_skips_image_scan_but_updates_state(self):
        tracker = RaidTracker()
        image = np.full((32, 32, 3), 255, dtype=np.uint8)

        with patch(
            "kronos_analyzer.raid_tracker._mean_frame_brightness",
            side_effect=AssertionError("brightness image scan must be skipped"),
        ):
            result = tracker.extract(
                _make_dump(),
                image,
                _make_engine(),
                frame_brightness=70.0,
            )

        assert result.frame_brightness == 70.0
        assert result.brightness_state == "dark"
        assert result.brightness_darkened_triggered is True

    def test_dark_then_bright_triggers_once(self):
        tracker = RaidTracker()
        engine = _make_engine()

        dark = np.full((32, 32, 3), 80, dtype=np.uint8)
        bright = np.full((32, 32, 3), 120, dtype=np.uint8)

        first = tracker.extract(_make_dump(), dark, engine)
        second = tracker.extract(_make_dump(timer_text="02:59.000"), bright, engine)
        third = tracker.extract(_make_dump(timer_text="02:58.000"), bright, engine)

        assert first.brightness_recovery_triggered is False
        assert second.brightness_recovery_triggered is True
        assert third.brightness_recovery_triggered is False

    def test_multiple_dark_frames_arm_single_recovery(self):
        tracker = RaidTracker()
        engine = _make_engine()

        dark = np.full((32, 32, 3), 70, dtype=np.uint8)
        bright = np.full((32, 32, 3), 140, dtype=np.uint8)

        first = tracker.extract(_make_dump(), dark, engine)
        second = tracker.extract(_make_dump(timer_text="02:59.000"), dark, engine)
        third = tracker.extract(_make_dump(timer_text="02:58.000"), bright, engine)

        assert first.brightness_recovery_triggered is False
        assert second.brightness_recovery_triggered is False
        assert third.brightness_recovery_triggered is True

    def test_bright_to_bright_never_triggers(self):
        tracker = RaidTracker()
        engine = _make_engine()
        bright = np.full((32, 32, 3), 120, dtype=np.uint8)

        first = tracker.extract(_make_dump(), bright, engine)
        second = tracker.extract(_make_dump(timer_text="02:59.000"), bright, engine)

        assert first.brightness_recovery_triggered is False
        assert second.brightness_recovery_triggered is False

    def test_dark_to_dark_never_triggers(self):
        tracker = RaidTracker()
        engine = _make_engine()
        dark = np.full((32, 32, 3), 60, dtype=np.uint8)

        first = tracker.extract(_make_dump(), dark, engine)
        second = tracker.extract(_make_dump(timer_text="02:59.000"), dark, engine)

        assert first.brightness_recovery_triggered is False
        assert second.brightness_recovery_triggered is False

    def test_new_recovery_requires_new_dark_period(self):
        tracker = RaidTracker()
        engine = _make_engine()

        dark = np.full((32, 32, 3), 75, dtype=np.uint8)
        bright = np.full((32, 32, 3), 130, dtype=np.uint8)

        first = tracker.extract(_make_dump(), dark, engine)
        second = tracker.extract(_make_dump(timer_text="02:59.000"), bright, engine)
        third = tracker.extract(_make_dump(timer_text="02:58.000"), bright, engine)
        fourth = tracker.extract(_make_dump(timer_text="02:57.000"), dark, engine)
        fifth = tracker.extract(_make_dump(timer_text="02:56.000"), bright, engine)

        assert first.brightness_recovery_triggered is False
        assert second.brightness_recovery_triggered is True
        assert third.brightness_recovery_triggered is False
        assert fourth.brightness_recovery_triggered is False
        assert fifth.brightness_recovery_triggered is True
