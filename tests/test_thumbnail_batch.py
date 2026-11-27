from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from kronos_analyzer.cli import build_parser, main
from kronos_analyzer.thumbnail_batch import plan_thumbnail_batch, run_thumbnail_batch


def _season(root: Path, thumbnails: list[str], analyses: list[str]) -> tuple[Path, Path]:
    thumbnail_dir = root / "thumbnails"
    analysis_dir = root / "analysis"
    thumbnail_dir.mkdir()
    analysis_dir.mkdir()
    for video_id in thumbnails:
        (thumbnail_dir / f"{video_id}.jpg").write_bytes(b"x")
    for video_id in analyses:
        (analysis_dir / f"{video_id}.analysis.duckdb").write_bytes(b"x")
    (thumbnail_dir / "notes.txt").write_text("ignored")
    return thumbnail_dir, analysis_dir


class ThumbnailBatchPlanTests(unittest.TestCase):
    def test_pairs_thumbnails_and_reports_missing_and_attached(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            thumbs, analyses = _season(Path(tmp), ["b", "a", "c", "d"], ["a", "b", "c"])
            plan = plan_thumbnail_batch(
                thumbs, analyses, is_attached=lambda path: path.name.startswith("b"),
            )
            self.assertEqual([job.video_id for job in plan.jobs], ["a", "c"])
            self.assertEqual(plan.missing_analysis, ["d"])
            self.assertEqual(plan.already_attached, ["b"])
            self.assertEqual(plan.jobs[0].analysis, analyses / "a.analysis.duckdb")
            self.assertEqual(plan.jobs[0].artifact_output, thumbs / "a.json")

    def test_force_ignores_attached_and_video_ids_restrict(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            thumbs, analyses = _season(Path(tmp), ["a", "b"], ["a", "b"])
            out = Path(tmp) / "out"
            plan = plan_thumbnail_batch(
                thumbs, analyses, out, video_ids=["b"], force=True,
                is_attached=lambda _path: self.fail("is_attached must not run under force"),
            )
            self.assertEqual([job.video_id for job in plan.jobs], ["b"])
            self.assertEqual(plan.jobs[0].artifact_output, out / "b.json")

    def test_missing_thumbnail_directory_is_an_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                plan_thumbnail_batch(Path(tmp) / "nope", Path(tmp))


class ThumbnailBatchRunTests(unittest.TestCase):
    def test_one_failure_does_not_stop_the_batch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            thumbs, analyses = _season(Path(tmp), ["a", "b", "c"], ["a", "b", "c"])
            plan = plan_thumbnail_batch(thumbs, analyses)
            seen: list[str] = []

            def process(job) -> None:
                seen.append(job.video_id)
                if job.video_id == "b":
                    raise ValueError("bad image")

            summary = run_thumbnail_batch(plan, process)
            self.assertEqual(seen, ["a", "b", "c"])
            self.assertEqual(summary.attached, ["a", "c"])
            self.assertEqual(summary.failed, {"b": "ValueError: bad image"})
            self.assertEqual(summary.as_dict()["failed"], 1)


class AnalyzeThumbnailsCliTests(unittest.TestCase):
    REQUIRED = [
        "analyze-thumbnails",
        "--thumbnails-dir", "thumbs", "--analysis-dir", "analysis",
        "--yolo-model", "detector.onnx", "--character-model", "character.onnx",
        "--cache", "portraits.duckdb", "--students-json", "jp.json",
    ]

    def test_requires_paired_english_catalog_and_shares_single_video_options(self) -> None:
        with self.assertRaises(SystemExit):
            build_parser().parse_args(self.REQUIRED)
        args = build_parser().parse_args(self.REQUIRED + ["--students-en-json", "en.json", "--force", "--video-id", "x"])
        self.assertTrue(args.force)
        self.assertEqual(args.video_id, ["x"])
        self.assertEqual(args.minimum_margin, 0.12)
        self.assertEqual(args.input_size, 1280)

    def test_dry_run_loads_no_models_and_writes_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            thumbs, analyses = _season(Path(tmp), ["a", "b"], ["a"])
            argv = [
                "analyze-thumbnails", "--thumbnails-dir", str(thumbs), "--analysis-dir", str(analyses),
                "--yolo-model", "missing.onnx", "--character-model", "missing.onnx",
                "--cache", "missing.duckdb", "--students-json", "jp.json", "--students-en-json", "en.json",
                "--dry-run", "--force",
            ]
            buffer = io.StringIO()
            with redirect_stdout(buffer):
                self.assertEqual(main(argv), 0)
            report = json.loads(buffer.getvalue())
            self.assertEqual(report["to_process"], ["a"])
            self.assertEqual(report["missing_analysis"], 1)
            self.assertFalse((thumbs / "a.json").exists())


if __name__ == "__main__":
    unittest.main()
