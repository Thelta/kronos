from __future__ import annotations

import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kronos_analyzer.result import (  # noqa: E402
    extract_result_fields,
    parse_battle_time_ms,
)
from kronos_analyzer.schemas import OCRDump, OCRLine  # noqa: E402


def make_line(
    text: str,
    *,
    left: float = 0,
    top: float = 0,
    right: float = 100,
    bottom: float = 20,
) -> OCRLine:
    return OCRLine(
        text=text,
        score=0.99,
        box=[[left, top], [right, top], [right, bottom], [left, bottom]],
    )


def make_dump(*lines: OCRLine) -> OCRDump:
    return OCRDump(
        image="result.png",
        line_count=len(lines),
        combined_text="\n".join(line.text for line in lines),
        lines=list(lines),
    )


class ResultExtractionTests(unittest.TestCase):
    def test_victory_extracts_neighboring_ranking_points_and_battle_time(self) -> None:
        result = extract_result_fields(
            make_dump(
                make_line("Battle Complete"),
                make_line("Ranking Point", left=100, top=40, right=220, bottom=60),
                make_line("123,456", left=230, top=40, right=300, bottom=60),
                make_line("戦闘時間", left=100, top=80, right=180, bottom=100),
                make_line("03:42.666", left=190, top=80, right=280, bottom=100),
            )
        )

        self.assertEqual(result.outcome, "victory")
        self.assertEqual(result.ranking_point, 123456)
        self.assertEqual(result.battle_time_ms, 222666)

    def test_victory_extracts_same_line_fields_with_spaced_punctuation_label(self) -> None:
        result = extract_result_fields(
            make_dump(
                make_line("RANKING. POINT: 789,012"),
                make_line("戦闘時間 00:10.000", top=40),
            )
        )

        self.assertEqual(result.outcome, "victory")
        self.assertEqual(result.ranking_point, 789012)
        self.assertEqual(result.battle_time_ms, 10000)

    def test_ranking_point_split_into_touching_fragments_is_joined(self) -> None:
        # Observed on Ci8hw5lAp3E: "49," and "616,905" as two OCR lines.
        result = extract_result_fields(make_dump(
            make_line("RankingPoint", left=981, top=46, right=1215, bottom=78),
            make_line("616,905", left=1338, top=39, right=1477, bottom=81),
            make_line("49,", left=1290, top=46, right=1340, bottom=79),
            make_line("戦健時間03:54.433", left=1588, top=47, right=1857, bottom=78),
            make_line("85211824", left=1290, top=302, right=1440, bottom=339),
        ))
        self.assertEqual(result.ranking_point, 49616905)
        self.assertEqual(result.battle_time_ms, 234433)

    def test_partial_ranking_point_from_fade_frame_is_rejected(self) -> None:
        # Observed on c_qe1YYLnUI: the last result frame read only "39.9".
        for text in ("39.9", "49,", "1,23,456"):
            result = extract_result_fields(make_dump(
                make_line("Battle Complete"),
                make_line("RankingPoint", left=1227, top=82, right=1406, bottom=112),
                make_line(text, left=1459, top=87, right=1497, bottom=106),
            ))
            self.assertIsNone(result.ranking_point, text)
            self.assertEqual(result.outcome, "victory")

    def test_full_ranking_point_with_dropped_or_misread_separator_is_kept(self) -> None:
        # Observed on mqwOOT5v6Ig, _peVKW4WdF8 and 3MdJDSqWGFs.
        for text, expected in (("52.048104", 52048104), ("48215.978", 48215978),
                               ("52.048-104", 52048104), ("49616905", 49616905)):
            result = extract_result_fields(make_dump(
                make_line("RankingPoint", left=985, top=126, right=1208, bottom=153),
                make_line(text, left=1280, top=117, right=1465, bottom=162),
            ))
            self.assertEqual(result.ranking_point, expected, text)

    def test_number_on_another_row_is_not_joined(self) -> None:
        result = extract_result_fields(make_dump(
            make_line("RankingPoint", left=100, top=40, right=220, bottom=60),
            make_line("123,456", left=230, top=40, right=300, bottom=60),
            make_line("789", left=300, top=90, right=340, bottom=110),
        ))
        self.assertEqual(result.ranking_point, 123456)

    def test_defeat_without_ranking_points_still_extracts_battle_time(self) -> None:
        result = extract_result_fields(
            make_dump(
                make_line("DEFEAT"),
                make_line("戦闘時間", left=100, top=40, right=180, bottom=60),
                make_line("01:23.456", left=190, top=40, right=280, bottom=60),
            )
        )

        self.assertEqual(result.outcome, "defeat")
        self.assertIsNone(result.ranking_point)
        self.assertEqual(result.battle_time_ms, 83456)

    def test_time_falls_back_when_the_label_is_unreadable(self) -> None:
        result = extract_result_fields(make_dump(make_line("02:03.004")))

        self.assertEqual(result.outcome, "unknown")
        self.assertIsNone(result.ranking_point)
        self.assertEqual(result.battle_time_ms, 123004)

    def test_conflicting_outcome_evidence_is_unknown(self) -> None:
        result = extract_result_fields(
            make_dump(make_line("Battle Complete"), make_line("DEFEAT"))
        )

        self.assertEqual(result.outcome, "unknown")

    def test_invalid_or_missing_time_is_none(self) -> None:
        self.assertIsNone(parse_battle_time_ms("01:60.000"))
        self.assertIsNone(parse_battle_time_ms("not a time"))
        self.assertEqual(parse_battle_time_ms("1:02.003"), 62003)
        self.assertEqual(parse_battle_time_ms("01:02.003"), 62003)


if __name__ == "__main__":
    unittest.main()
