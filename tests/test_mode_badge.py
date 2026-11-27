"""Two-mode students (ホシノ（臨戦）, シュン（水着）) carry a 「1番」/「2番」 tag."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kronos_analyzer.character_select import (  # noqa: E402
    StudentResult,
    build_slots_from_lv_lines_no_anchor,
    extract_students,
    find_slot_modes,
    mode_student_id,
)
from kronos_analyzer.config import CHARACTER_SELECT_CONFIG  # noqa: E402
from kronos_analyzer.session_aggregator import (  # noqa: E402
    SceneObservation,
    _aggregate_students,
    _attach_students,
)
from kronos_analyzer.schemas import OCRDump, OCRLine  # noqa: E402

KNOWN = ["ホシノ（臨戦）", "シュン（水着）", "キサキ（水着）", "トキ", "ココナ",
         "カンナ（水着）", "ハルカ（ドレス）", "ナギサ（水着）", "シロコ（水着）", "イロハ"]

# S91 5pfBc6bStzs 1014.8 s: Hoshino (Armed) in slot 4 with 「1番」.
HOSHINO_1 = [
    ("総力戦編成 ?", 155, 10, 414, 61),
    ("部隊1", 39, 256, 149, 310),
    ("部隊2", 39, 374, 152, 426),
    ("開始スキル", 1732, 469, 1873, 506),
    ("部隊3", 38, 491, 153, 546),
    ("部隊4", 39, 599, 197, 673),  # OCR read 部家4 on this frame

    ("部隊情報", 1744, 616, 1861, 661),
    ("1番", 1324, 678, 1409, 716),
    (" mIDDLE", 310, 741, 451, 774),
    ("MIDDLE", 649, 740, 789, 776),
    ("FRONT", 972, 738, 1118, 775),
    ("0 FRONT", 1312, 738, 1453, 775),
    ("プリセット", 1734, 771, 1872, 809),
    ("トキ", 789, 798, 846, 833),
    ("キサキ (水着)", 1058, 793, 1230, 836),
    ("ホシノ (臨戦)", 1393, 795, 1566, 835),
    ("LV.90", 311, 818, 391, 853),
    ("Lv.90", 645, 815, 729, 855),
    ("LV.90", 982, 818, 1062, 853),
    ("Lv.90", 1317, 818, 1397, 853),
    ("C STRIKER", 42, 834, 227, 877),
    ("出撃", 1716, 956, 1814, 1014),
    ("ナギサ (水着)", 616, 975, 864, 1043),
    ("シロコ (水着)", 1148, 977, 1389, 1041),
    ("Lv.90", 616, 1014, 695, 1049),
    ("LV.90", 1142, 1013, 1221, 1048),
]

# S91 lg7DNliVkf8 842.8 s: Shun (Swimsuit) in slot 4 with 「2番」.
SHUN_2 = [
    ("総力戦編成", 153, 10, 359, 61),
    ("部隊1", 39, 257, 147, 308),
    ("部隊2", 38, 372, 154, 428),
    ("開始スキル", 1734, 470, 1872, 506),
    ("部隊3", 39, 492, 152, 546),
    ("部隊4", 41, 609, 157, 664),
    ("部隊情報", 1745, 620, 1859, 658),
    ("2番", 1363, 684, 1404, 712),
    ("FRONT", 363, 744, 439, 772),
    ("MIDDLE", 690, 742, 784, 773),
    ("MIDDLE", 1028, 744, 1119, 772),
    ("BACK", 1375, 742, 1442, 774),
    ("プリセット", 1734, 770, 1871, 810),
    ("ハルカ（ドレ", 400, 781, 561, 818),
    ("カンナ", 724, 797, 812, 833),
    ("(水着)", 813, 798, 892, 833),
    ("ココナ", 1111, 798, 1194, 833),
    ("シュン", 1393, 794, 1485, 836),
    ("(水着)", 1487, 797, 1564, 833),
    ("Lv.90", 314, 819, 390, 853),
    ("LV.90", 647, 816, 727, 855),
    ("LV.90", 985, 817, 1062, 853),
    ("Lv.90", 1320, 818, 1398, 854),
    ("STRIKER", 90, 838, 225, 875),
    ("出擊", 1718, 959, 1816, 1015),
    ("イロハ", 741, 995, 824, 1030),
    ("シロコ", 1215, 992, 1300, 1032),
    ("(水着)", 1304, 995, 1383, 1029),
    ("Lv.90", 615, 1013, 694, 1052),
    ("Lv.90", 1140, 1014, 1218, 1049),
]


def dump_of(rows):
    lines = [OCRLine(text=text, score=0.9,
                     box=[[left, top], [right, top], [right, bottom], [left, bottom]])
             for text, left, top, right, bottom in rows]
    return OCRDump(image="frame.png", line_count=len(lines),
                   combined_text="\n".join(line.text for line in lines), lines=lines)


class _NoDigitsEngine:
    def recognize_crops(self, crops, **_kwargs):
        return [None] * len(crops)


def students_of(rows):
    with patch("kronos_analyzer.character_select.load_student_names", return_value=KNOWN):
        students, _ = extract_students(
            dump=dump_of(rows), image_array=np.zeros((1100, 1950, 3), dtype=np.uint8),
            image_stem="fixture", output_dir=None, engine=_NoDigitsEngine(),
            config=CHARACTER_SELECT_CONFIG)
    return {student.name: (student.mode, student.student_id) for student in students}


def without(rows, text):
    return [row for row in rows if row[0] != text]


class ExtractionTests(unittest.TestCase):
    def test_hoshino_armed_reads_mode_1(self) -> None:
        modes = students_of(HOSHINO_1)
        self.assertEqual(modes["ホシノ（臨戦）"], (1, 10098))
        self.assertEqual(modes["キサキ（水着）"], (None, None))

    def test_shun_swimsuit_reads_mode_2(self) -> None:
        self.assertEqual(students_of(SHUN_2)["シュン（水着）"], (2, 10144))

    def test_missing_tag_is_unread_not_a_mode(self) -> None:
        self.assertEqual(students_of(without(HOSHINO_1, "1番"))["ホシノ（臨戦）"], (None, None))

    def test_only_two_mode_students_are_searched(self) -> None:
        # A tag near another student is ignored, never reassigned.
        lines = dump_of(HOSHINO_1).lines
        slots = build_slots_from_lv_lines_no_anchor(lines, CHARACTER_SELECT_CONFIG)
        names = {slot.slot_index: "" for slot in slots}
        names[4] = "キサキ（水着）"
        self.assertEqual(find_slot_modes(lines, slots, names, CHARACTER_SELECT_CONFIG), {})

    def test_tag_of_a_neighbour_does_not_count(self) -> None:
        # Hoshino in slot 3, the 「1番」 tag above slot 4: slot 3 stays unread.
        lines = dump_of(HOSHINO_1).lines
        slots = build_slots_from_lv_lines_no_anchor(lines, CHARACTER_SELECT_CONFIG)
        names = {slot.slot_index: "" for slot in slots}
        names[3] = "ホシノ（臨戦）"
        self.assertEqual(find_slot_modes(lines, slots, names, CHARACTER_SELECT_CONFIG), {3: None})


def student(mode, name="ホシノ（臨戦）"):
    return StudentResult(slot_index=4, name=name, level="90", star_yellow="5",
                         star_blue=None, raw_name=name, mode=mode)


def select(frame, *students):
    return SceneObservation(frame_index=frame, video_time_ms=frame * 100,
                            scene="character_select", students=list(students))


class MappingTests(unittest.TestCase):
    def test_config_ids_match_packaged_students(self) -> None:
        # 1番 is CombatStyleIndex 0, which carries the _01 dev name except for
        # Hoshino (Armed), whose tank form is CH0258_02.
        data = json.loads((ROOT / "src/kronos_analyzer/data/skill_portrait_students.json")
                          .read_text(encoding="utf-8"))["students"]
        expected = {"ホシノ（臨戦）": ("CH0258_02", "CH0258_01"),
                    "シュン（水着）": ("CH0355_01", "CH0355_02")}
        for name, ids in CHARACTER_SELECT_CONFIG.mode_badge_students:
            self.assertEqual(tuple(data[str(sid)]["dev"] for sid in ids), expected[name])
            self.assertEqual({data[str(sid)]["jp"] for sid in ids}, {name})

    def test_mode_student_id(self) -> None:
        self.assertEqual(mode_student_id("ホシノ (臨戦)", 2, CHARACTER_SELECT_CONFIG), 10099)
        self.assertIsNone(mode_student_id("ホシノ（臨戦）", None, CHARACTER_SELECT_CONFIG))
        self.assertIsNone(mode_student_id("ホシノ（水着）", 1, CHARACTER_SELECT_CONFIG))


class GateTests(unittest.TestCase):
    def setUp(self) -> None:
        names = patch("kronos_analyzer.session_aggregator._load_student_names",
                      return_value=KNOWN)
        names.start()
        self.addCleanup(names.stop)

    def test_latest_read_frame_wins_over_the_majority(self) -> None:
        # Mode 1 on most frames, switched to 2 just before deploying.
        frames = [select(i, student(1)) for i in range(1, 6)] + [select(6, student(2))]
        result = _aggregate_students(frames)[0]
        self.assertEqual((result.mode, result.student_id), (2, 10099))

    def test_unread_frames_are_skipped(self) -> None:
        frames = [select(1, student(2)), select(2, student(None)), select(3, student(None))]
        self.assertEqual(_aggregate_students(frames)[0].mode, 2)

    def test_frames_showing_another_student_do_not_count(self) -> None:
        frames = [select(1, student(1)), select(2, student(1)),
                  select(3, student(2, name="シュン（水着）"))]
        result = _aggregate_students(frames)[0]
        self.assertEqual((result.name, result.mode), ("ホシノ（臨戦）", 1))

    def test_never_read_mode_warns(self) -> None:
        class _Segment:
            students = None
            roster_frames = None
        warnings = _attach_students(_Segment(), [select(1, student(None)), select(2, student(None))])
        self.assertIn("character_select_mode_unread", warnings)
        warnings = _attach_students(_Segment(), [select(1, student(1))])
        self.assertNotIn("character_select_mode_unread", warnings)


if __name__ == "__main__":
    unittest.main()
