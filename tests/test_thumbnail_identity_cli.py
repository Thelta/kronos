from __future__ import annotations

import unittest

from kronos_analyzer.cli import build_parser


class ThumbnailIdentityCliTests(unittest.TestCase):
    def test_thumbnail_analysis_requires_paired_english_student_catalog(self) -> None:
        required = [
            "analyze-thumbnail",
            "--input", "thumbnail.jpg",
            "--video-id", "video",
            "--analysis", "analysis.duckdb",
            "--artifact-output", "thumbnail.json",
            "--yolo-model", "detector.onnx",
            "--character-model", "character.onnx",
            "--cache", "portraits.duckdb",
            "--students-json", "students.jp.json",
        ]
        with self.assertRaises(SystemExit):
            build_parser().parse_args(required)

        args = build_parser().parse_args(required + ["--students-en-json", "students.en.json"])
        self.assertEqual(str(args.students_en_json), "students.en.json")


if __name__ == "__main__":
    unittest.main()
