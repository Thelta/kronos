"""Selected 部隊1-4 tab on the formation screen."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kronos_analyzer.character_select import (  # noqa: E402
    classify_squad_tabs,
    detect_selected_squad,
    find_squad_tab_lines,
)
from kronos_analyzer.config import CHARACTER_SELECT_CONFIG  # noqa: E402
from kronos_analyzer.schemas import OCRLine  # noqa: E402

TAB = CHARACTER_SELECT_CONFIG.squad_tab


def line(text: str, left: float, top: float, width: float = 112, height: float = 50) -> OCRLine:
    box = [[left, top], [left + width, top], [left + width, top + height], [left, top + height]]
    return OCRLine(text=text, score=0.99, box=box)


class ClassifyTests(unittest.TestCase):
    """Per-tab median brightness as measured on 6wAdicaJYZs."""

    def test_clean_frame(self) -> None:
        self.assertEqual(classify_squad_tabs({1: 64, 2: 242, 3: 243, 4: 241}, TAB)[0], 1)

    def test_fade_dims_all_tabs_but_the_ratio_holds(self) -> None:
        # 937.4 s: absolute gap only ~91, ratio ~0.21.
        squad, reason, darkest, _ = classify_squad_tabs({1: 115, 2: 116, 3: 115, 4: 24}, TAB)
        self.assertEqual((squad, reason), (4, "selected"))
        self.assertLess(darkest, 0.25)

    def test_tap_circle_darkening_an_unselected_tab(self) -> None:
        self.assertEqual(classify_squad_tabs({1: 213, 2: 211, 3: 212, 4: 55}, TAB)[0], 4)

    def test_three_tabs_are_enough(self) -> None:
        # 1215.4 s: a tap circle hides label 1.
        self.assertEqual(classify_squad_tabs({2: 250, 3: 251, 4: 66}, TAB)[0], 4)

    def test_too_few_tabs(self) -> None:
        self.assertEqual(classify_squad_tabs({3: 66, 4: 250}, TAB)[:2], (None, "too_few_tabs"))
        self.assertEqual(classify_squad_tabs({}, TAB)[:2], (None, "too_few_tabs"))

    def test_no_dark_tab(self) -> None:
        self.assertEqual(classify_squad_tabs({1: 250, 2: 252, 3: 249, 4: 251}, TAB)[:2],
                         (None, "no_dark_tab"))

    def test_two_dark_tabs_are_ambiguous(self) -> None:
        self.assertEqual(classify_squad_tabs({1: 60, 2: 90, 3: 250, 4: 251}, TAB)[:2],
                         (None, "ambiguous"))


class LabelTests(unittest.TestCase):
    def test_only_squad_labels_count(self) -> None:
        lines = [
            line("部隊1", 0, 0), line("部隊 2", 0, 60), line("部隊３", 0, 120),
            line("部隊情報", 0, 180), line("4", 0, 240), line("4部隊", 0, 300),
            line("部隊1のメイン火力", 0, 360),
        ]
        self.assertEqual(sorted(find_squad_tab_lines(lines, TAB)), [1, 2, 3])

    def test_a_label_read_twice_is_dropped(self) -> None:
        lines = [line("部隊1", 0, 0), line("部隊1", 500, 0), line("部隊2", 0, 60)]
        self.assertEqual(sorted(find_squad_tab_lines(lines, TAB)), [2])


class DetectTests(unittest.TestCase):
    def _frame(self, selected: int | None, tabs=(1, 2, 3, 4)) -> tuple[np.ndarray, list[OCRLine]]:
        image = np.full((1080, 1920, 3), 250, dtype=np.uint8)
        lines = []
        for squad in tabs:
            top = 200 + (squad - 1) * 120
            region = image[top:top + 50, 60:172]
            if squad == selected:
                region[:] = (100, 69, 43)          # navy tab
                region[15:35, 20:90] = (0, 220, 255)  # yellow label text
            else:
                region[15:35, 20:90] = (40, 40, 40)   # dark label text
            lines.append(line(f"部隊{squad}", 60, top))
        return image, lines

    def test_navy_tab_is_selected(self) -> None:
        image, lines = self._frame(3)
        selection = detect_selected_squad(lines, image, TAB)
        self.assertEqual(selection.selected_squad, 3)
        self.assertEqual([tab.squad for tab in selection.tabs], [1, 2, 3, 4])
        self.assertLess(selection.darkest_ratio, 0.5)

    def test_preset_screen_without_labels_is_unknown(self) -> None:
        image, _ = self._frame(None)
        selection = detect_selected_squad([line("1", 60, 200), line("2", 60, 320)], image, TAB)
        self.assertIsNone(selection.selected_squad)
        self.assertEqual(selection.reason, "too_few_tabs")

    def test_box_outside_the_frame_is_not_measured(self) -> None:
        image, lines = self._frame(2, tabs=(1, 2, 3))
        lines.append(line("部隊4", 5000, 5000))
        selection = detect_selected_squad(lines, image, TAB)
        self.assertEqual(selection.selected_squad, 2)
        self.assertIsNone(selection.tabs[-1].median_brightness)


if __name__ == "__main__":
    unittest.main()
