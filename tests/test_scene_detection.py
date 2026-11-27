"""Scene classification, dialog masking and slot eligibility on real OCR lines.

The fixtures are OCR lines copied from S89 analysis artifacts (text plus the
axis-aligned box of each line); see the comment above each fixture.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kronos_analyzer.character_select import (  # noqa: E402
    build_slots_from_lv_lines_no_anchor,
    extract_students,
    find_boundary_anchors,
    find_slot_eligibility,
)
from kronos_analyzer.cli import detect_scene_details  # noqa: E402
from kronos_analyzer.config import CHARACTER_SELECT_CONFIG  # noqa: E402
from kronos_analyzer.formation_frames import is_deployable_formation_frame  # noqa: E402
from kronos_analyzer.phase_normalization import (  # noqa: E402
    RaidNormalizationConfig,
    _canonical_total,
    _hp_candidates,
)
from kronos_analyzer.raid import RaidResult  # noqa: E402
from kronos_analyzer.scene_detection import (  # noqa: E402
    detect_dialog_overlay,
    load_scene_definitions,
)
from kronos_analyzer.schemas import OCRDump, OCRLine  # noqa: E402
from kronos_analyzer.session_aggregator import (  # noqa: E402
    RaidFieldCandidateEvidence,
    RaidFieldEvidence,
    SceneObservation,
)


def dump_of(rows: list[tuple[str, float, float, float, float]]) -> OCRDump:
    lines = [
        OCRLine(
            text=text,
            score=0.9,
            box=[[left, top], [right, top], [right, bottom], [left, bottom]],
        )
        for text, left, top, right, bottom in rows
    ]
    return OCRDump(
        image="frame.png",
        line_count=len(lines),
        combined_text="\n".join(line.text for line in lines),
        lines=lines,
    )


# cmmmmAZ3nbk 288.6 s: loading Tip with a miniature battle screenshot.
TIP_FRAME = [
    ("Tip!", 433, 122, 612, 237),
    ("ドラム缶ガニ", 929, 195, 1012, 218),
    ("386.762/400.000", 745, 220, 852, 237),
    ("x147", 972, 214, 1017, 240),
    ("BATTLE-BOSS", 514, 246, 593, 266),
    ("48170/90000", 724, 255, 801, 269),
    ("ARQO", 1096, 597, 1173, 627),
    ("ドラム缶ガ二が防御態勢の時、貨物クレーンを使用するとグロッキー状態にできます。", 323, 737, 1583, 783),
]

# rrX07fIFtu4 264.0 s: same Tip screen, different capture layout.
TIP_FRAME_OFFSET = [
    ("Tip!", 498, 171, 657, 279),
    ("ドラム缶ガニ", 933, 238, 1007, 258),
    ("386762/4001000", 772, 260, 866, 274),
    ("x14", 971, 257, 1009, 275),
    ("BATTEBOSS", 568, 282, 637, 299),
    ("48170790000", 752, 288, 823, 305),
    ("AEDO", 1079, 591, 1145, 615),
]

# cmmmmAZ3nbk 292.6 s: Battle Select menu with the "raid already running" box.
BATTLE_SELECT_FRAME = [
    ("総力戦", 153, 9, 286, 61),
    ("Battle Select", 989, 135, 1352, 195),
    ("ドラム缶ガニ", 238, 360, 566, 434),
    ("109,626,712/240.000,000", 250, 445, 593, 481),
    ("すでに実行中の総力戦があ", 1188, 454, 1633, 513),
    ("AX", 1615, 454, 1668, 493),
    ("ギブアップ", 1114, 825, 1309, 873),
    ("再入場", 1441, 819, 1591, 878),
]

# 6wAdicaJYZs 1212.8 s: same menu, header not read; 区ギブアップ-style hit.
BATTLE_SELECT_NO_HEADER = [
    ("総力戦", 153, 9, 286, 62),
    ("attio", 1034, 141, 1169, 171),
    ("Calart", 1165, 137, 1349, 174),
    ("66,021,869 / 480,000,000", 248, 413, 578, 450),
    ("すでに実行中の総力戦があ", 1188, 422, 1630, 483),
    ("AX", 1618, 424, 1666, 459),
    ("ギブアップ", 1112, 795, 1312, 849),
    ("再入場", 1441, 792, 1592, 852),
]

# 6wAdicaJYZs 660.0 s: real gameplay (with a キヤンセル skill-cancel button).
RAID_FRAME = [
    ("ドラム缶ガニ", 1219, 25, 1364, 56),
    ("00:07.466", 1643, 34, 1800, 71),
    ("271.663.971/4801000.000", 863, 66, 1123, 88),
    ("BATTLE-BOSS", 511, 114, 641, 138),
    ("キヤンセル", 1277, 962, 1405, 999),
    ("COST", 1176, 976, 1229, 1001),
    ("AUTO", 1767, 993, 1881, 1037),
]

# --FquWKNDdM 903.6 s: start-skill picker over character select.
START_SKILL_POPUP = [
    ("総力戦編成", 152, 7, 366, 63),
    ("開始スキル", 846, 116, 1077, 171),
    ("X", 1533, 114, 1583, 164),
    ("V.90", 407, 271, 465, 305),
    ("Lv.90", 592, 270, 671, 306),
    ("LV.90", 1407, 271, 1481, 304),
    ("生徒情報を見る", 40, 450, 222, 483),
    ("選択されたスキルカード", 801, 597, 1120, 632),
    ("EMPTY", 891, 688, 985, 725),
    ("LV.90", 55, 839, 121, 872),
    ("キャンセル", 668, 836, 886, 889),
    ("OK", 1105, 834, 1187, 888),
    ("OK", 1716, 863, 1798, 917),
    ("リオ", 1277, 994, 1338, 1031),
    ("Lv.90", 1140, 1013, 1219, 1049),
]

# --FquWKNDdM 915.8 s: support-request dialog over character select.
SUPPORT_REQUEST_POPUP = [
    ("総力戦編成", 154, 10, 360, 61),
    ("助っ人依頼", 844, 220, 1080, 278),
    ("X", 1349, 224, 1382, 256),
    ("部隊1", 40, 258, 147, 309),
    ("助っ人を依頼しますか。", 749, 360, 1148, 409),
    ("部隊2", 40, 376, 153, 426),
    ("LV00", 899, 464, 979, 498),
    ("開始スキル", 1735, 471, 1871, 504),
    ("部隊3", 39, 492, 152, 546),
    ("部隊4", 40, 609, 158, 665),
    ("40,000", 910, 617, 1045, 666),
    ("FRONT", 359, 741, 441, 775),
    ("キャンセル", 662, 742, 879, 796),
    ("OK", 1114, 741, 1195, 795),
    ("プリセット", 1735, 771, 1871, 809),
    ("イズナ", 440, 797, 507, 833),
    ("シノ(水着）", 1411, 797, 1565, 834),
    ("LV.90", 311, 815, 391, 855),
    ("CSTRIKER", 48, 836, 227, 876),
    ("出撃", 1718, 957, 1817, 1016),
    ("エリカ", 741, 996, 824, 1030),
    ("リオ", 1278, 994, 1338, 1031),
    ("Lv.90", 615, 1014, 694, 1050),
    ("Lv.90", 1139, 1014, 1218, 1050),
]

# 6wAdicaJYZs 1215.2 s: every placed student already used ("参加不可").
INELIGIBLE_ROSTER = [
    ("総力戦編成", 153, 11, 359, 62),
    ("部隊1", 39, 258, 147, 309),
    ("部隊2", 41, 378, 151, 425),
    ("開始スキル", 1734, 470, 1872, 506),
    ("部隊3", 40, 494, 151, 545),
    ("部隊4", 42, 611, 156, 663),
    ("部隊情報", 1744, 619, 1859, 659),
    ("参加不可", 390, 657, 522, 699),
    ("参加不可", 726, 657, 859, 699),
    ("参加不可", 1062, 657, 1194, 699),
    ("参加不可", 1398, 657, 1530, 699),
    ("FRONT", 363, 744, 439, 772),
    ("MIDDLE", 690, 742, 784, 773),
    ("FRONT", 1035, 744, 1110, 772),
    ("FRONT", 1368, 742, 1446, 773),
    ("5", 328, 786, 359, 818),
    ("イズナ", 440, 797, 522, 833),
    ("セイア", 722, 794, 810, 836),
    ("(水着)", 817, 799, 891, 832),
    ("ハルカ（ドレ", 1074, 783, 1232, 817),
    ("ホシノ", 1396, 797, 1487, 832),
    ("(水着)", 1481, 798, 1564, 833),
    ("プリセット", 1735, 772, 1871, 809),
    ("LV.90", 311, 815, 391, 855),
    ("Lv.90", 651, 819, 725, 852),
    ("Lv.90", 984, 818, 1062, 853),
    ("ス)", 1124, 814, 1166, 847),
    ("Lv.90", 1322, 819, 1398, 853),
    ("STRIKER", 91, 838, 225, 875),
    ("EMPTY", 449, 969, 567, 1010),
    ("出撃", 1718, 960, 1816, 1015),
    ("SPECIAL SLOT", 657, 993, 876, 1025),
    ("リオ", 1278, 995, 1338, 1031),
    ("参加不可", 974, 1020, 1072, 1048),
    ("Lv.90", 1140, 1015, 1218, 1050),
]


class _NoDigitsEngine:
    """Star crops are irrelevant here; abstain on every crop."""

    def recognize_crops(self, crops, **_kwargs):
        return [None] * len(crops)


def _students(rows):
    students, _ = extract_students(
        dump=dump_of(rows),
        image_array=np.zeros((1100, 1950, 3), dtype=np.uint8),
        image_stem="fixture",
        output_dir=None,
        engine=_NoDigitsEngine(),
        config=CHARACTER_SELECT_CONFIG,
    )
    return students


class SceneDefinitionTests(unittest.TestCase):
    def test_definitions_are_loaded_from_package_data(self) -> None:
        definitions = load_scene_definitions()
        self.assertIn("character_select", definitions.scenes)
        self.assertNotIn("区ギブアップ", definitions.scenes["raid"])
        self.assertEqual(
            [rule.name for rule in definitions.blockers],
            ["loading_tip", "battle_select"],
        )
        self.assertEqual(
            {kind.name for kind in definitions.dialog.kinds},
            {"start_skill_popup", "support_request"},
        )


class SceneClassificationTests(unittest.TestCase):
    def test_tip_screen_with_battle_miniature_is_not_raid(self) -> None:
        for rows in (TIP_FRAME, TIP_FRAME_OFFSET):
            detection = detect_scene_details(dump_of(rows))
            self.assertIsNone(detection.scene)
            self.assertEqual(detection.failure_reason, "loading_tip")
            # Raid keywords are still reported for diagnostics.
            self.assertIn("raid", detection.matched_keywords)

    def test_battle_select_menu_is_not_raid(self) -> None:
        for rows in (BATTLE_SELECT_FRAME, BATTLE_SELECT_NO_HEADER):
            detection = detect_scene_details(dump_of(rows))
            self.assertIsNone(detection.scene)
            self.assertEqual(detection.failure_reason, "battle_select")

    def test_giveup_button_alone_is_not_a_raid_keyword(self) -> None:
        detection = detect_scene_details(dump_of([("区ギブアップ", 0, 0, 100, 20)]))
        self.assertIsNone(detection.scene)
        self.assertNotIn("raid", detection.matched_keywords)

    def test_gameplay_with_cancel_button_stays_raid(self) -> None:
        detection = detect_scene_details(dump_of(RAID_FRAME))
        self.assertEqual(detection.scene, "raid")
        self.assertIsNone(detection.overlay)

    def test_start_skill_popup_keeps_character_select(self) -> None:
        dump = dump_of(START_SKILL_POPUP)
        detection = detect_scene_details(dump)
        self.assertEqual(detection.scene, "character_select")
        self.assertEqual(detection.overlay, "start_skill_popup")

        overlay = detect_dialog_overlay(dump)
        assert overlay is not None and overlay.box is not None
        left, top, right, bottom = overlay.box
        # Title through the paired buttons; the card row is inside.
        self.assertLessEqual(top, 116)
        self.assertEqual(bottom, 889)
        self.assertTrue(left <= 436 <= right)  # "V.90" skill card
        self.assertGreater(left, 121)  # the left info panel's "LV.90"
        self.assertGreaterEqual(right, 1583)  # close glyph

    def test_support_request_box_is_derived_from_its_own_lines(self) -> None:
        dump = dump_of(SUPPORT_REQUEST_POPUP)
        self.assertEqual(detect_scene_details(dump).overlay, "support_request")
        overlay = detect_dialog_overlay(dump)
        assert overlay is not None and overlay.box is not None
        left, top, right, bottom = overlay.box
        self.assertTrue(left <= 939 <= right and top <= 481 <= bottom)  # "LV00"
        self.assertFalse(left <= 473 <= right and top <= 815 <= bottom)  # "イズナ"

    def test_dialog_overlay_follows_offset_layouts(self) -> None:
        shifted = [
            (text, l * 0.75 + 120, t * 0.75 + 90, r * 0.75 + 120, b * 0.75 + 90)
            for text, l, t, r, b in SUPPORT_REQUEST_POPUP
        ]
        overlay = detect_dialog_overlay(dump_of(shifted))
        assert overlay is not None and overlay.box is not None
        left, top, right, bottom = overlay.box
        self.assertTrue(left <= 939 * 0.75 + 120 <= right)
        self.assertTrue(top <= 481 * 0.75 + 90 <= bottom)


class CharacterSelectExtractionTests(unittest.TestCase):
    def test_variant_deploy_glyph_is_a_bottom_anchor(self) -> None:
        rows = [
            (text.replace("出撃", "出擊"), *box)
            for text, *box in INELIGIBLE_ROSTER
        ]
        top, bottom = find_boundary_anchors(dump_of(rows).lines, CHARACTER_SELECT_CONFIG.boundary)
        self.assertIsNotNone(top)
        self.assertIsNotNone(bottom)
        self.assertEqual(bottom.text, "出擊")
        self.assertEqual(len(_students(rows)), 5)

    def test_ineligible_badges_are_assigned_per_slot(self) -> None:
        students = _students(INELIGIBLE_ROSTER)
        self.assertEqual(
            [student.name for student in students],
            ["イズナ", "セイア（水着）", "ハルカ（ドレス）", "ホシノ（水着）", "リオ"],
        )
        self.assertEqual([student.eligible for student in students], [False] * 5)

    def test_slots_without_badges_are_eligible(self) -> None:
        rows = [row for row in INELIGIBLE_ROSTER if row[0] != "参加不可"]
        self.assertEqual({student.eligible for student in _students(rows)}, {True})

    def test_one_badge_marks_only_its_own_slot(self) -> None:
        rows = [
            row
            for row in INELIGIBLE_ROSTER
            if row[0] != "参加不可" or row[1:] == (726, 657, 859, 699)
        ]
        lines = dump_of(rows).lines
        slots = build_slots_from_lv_lines_no_anchor(lines, CHARACTER_SELECT_CONFIG)
        eligibility = find_slot_eligibility(lines, slots, CHARACTER_SELECT_CONFIG)
        self.assertEqual(eligibility, {1: True, 2: False, 3: True, 4: True, 5: True})

    def test_ineligible_roster_frame_is_not_deployable(self) -> None:
        # 6wAdicaJYZs 1215.2 s: every placed student is 参加不可.
        self.assertFalse(is_deployable_formation_frame(_students(INELIGIBLE_ROSTER)))
        rows = [row for row in INELIGIBLE_ROSTER if row[0] != "参加不可"]
        self.assertTrue(is_deployable_formation_frame(_students(rows)))

    def test_one_badge_makes_the_whole_frame_undeployable(self) -> None:
        rows = [
            row
            for row in INELIGIBLE_ROSTER
            if row[0] != "参加不可" or row[1:] == (726, 657, 859, 699)
        ]
        self.assertFalse(is_deployable_formation_frame(_students(rows)))

    def test_unknown_eligibility_under_dialog_stays_deployable(self) -> None:
        self.assertTrue(is_deployable_formation_frame(_students(SUPPORT_REQUEST_POPUP)))

    def test_support_request_popup_masks_dialog_and_keeps_roster(self) -> None:
        students = _students(SUPPORT_REQUEST_POPUP)
        self.assertEqual([s.name for s in students], ["イズナ", "エリカ", "リオ"])
        # Slot 1's badge area is under the dialog: unknown, not "eligible".
        self.assertEqual([s.eligible for s in students], [None, True, True])

    def test_start_skill_popup_does_not_invent_students(self) -> None:
        # Roster anchors are hidden by the picker: nothing is inferred.
        self.assertEqual(_students(START_SKILL_POPUP), [])


def _hp_observation(index: int, held_total: int, raw: list[int | None], issue: str | None) -> SceneObservation:
    return SceneObservation(
        frame_index=index,
        video_time_ms=index * 200,
        scene="raid",
        raid=RaidResult(boss_remaining_hp=300_000, boss_total_hp=held_total, timer="03:00.000"),
        raid_field_evidence={
            "boss_hp": RaidFieldEvidence(
                primary=RaidFieldCandidateEvidence(value=raw, confidence=0.99, issue=issue),
                fallback=None,
                selected_source="held_last_valid" if issue else "primary",
                final_value=[300_000, held_total],
            )
        },
    )


class CanonicalTotalTests(unittest.TestCase):
    def test_stale_held_total_yields_to_fresh_primary_evidence(self) -> None:
        # 6wAdicaJYZs teams 3-4: the tracker held a Tip screen's 400,000 total
        # while every fresh reading showed 480,000,000.
        observations = [
            _hp_observation(i, 400_000, [256_000_000 - i, 480_000_000], "total_hp_changed")
            for i in range(6)
        ]
        config = RaidNormalizationConfig(timer_max_ms=240_000)
        canonical = _canonical_total(observations, config)
        self.assertEqual(canonical, 480_000_000)
        candidates = _hp_candidates(observations[0], 0, canonical)
        self.assertEqual([c.value for c in candidates], [256_000_000])

    def test_confirmed_held_total_wins_over_digit_garbage(self) -> None:
        raws = [
            [90_000_000, 100_000_000],
            [89_000_000, 10_010_000_001],
            [88_000_000, 10_010_000_001],
            [87_000_000, 10_010_000_001],
            [86_000_000, 100_000_000],
        ]
        observations = [
            _hp_observation(i, 100_000_000, raw, None if raw[1] == 100_000_000 else "total_hp_changed")
            for i, raw in enumerate(raws)
        ]
        config = RaidNormalizationConfig(timer_max_ms=240_000)
        canonical = _canonical_total(observations, config)
        self.assertEqual(canonical, 100_000_000)
        # Disagreeing totals stay rejected (popup protection).
        self.assertEqual(_hp_candidates(observations[1], 1, canonical), [])


if __name__ == "__main__":
    unittest.main()
