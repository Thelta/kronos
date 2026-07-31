from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kronos_analyzer.video_discovery import connect_database  # noqa: E402
from kronos_analyzer.video_discovery import (  # noqa: E402
    DEFAULT_MAX_RESULTS_PER_QUERY,
    DEFAULT_QUERY_SLICE_HOURS,
)
from kronos_analyzer.cli import build_parser  # noqa: E402
from kronos_analyzer.youtube_batch import (  # noqa: E402
    BatchCandidate,
    BatchPaths,
    BatchRunner,
    YtDlpDownloader,
    load_candidates,
)


SEASON = "S87"


class RecordingDownloader:
    def __init__(self, *, failing_ids: set[str] | None = None) -> None:
        self.failing_ids = failing_ids or set()
        self.calls: list[tuple[str, Path]] = []

    def download(self, video, destination: Path) -> Path:
        self.calls.append((video.video_id, destination))
        if video.video_id in self.failing_ids:
            raise RuntimeError(f"download failed: {video.video_id}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(video.video_id.encode("utf-8"))
        return destination


class YouTubeBatchTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        self.discovery_db = self.root / "discovery.sqlite3"
        self.paths = BatchPaths(self.root / SEASON)

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def add_discovered_video(self, video_id: str, points: int) -> None:
        connection = connect_database(self.discovery_db)
        try:
            cursor = connection.execute(
                """
                INSERT INTO discovery_runs(
                    started_at, finished_at, status, raid_season, raid_label,
                    error_message, discovery_count
                ) VALUES (?, ?, 'success', ?, 'test raid', NULL, 1)
                """,
                ("2026-07-21T00:00:00Z", "2026-07-21T00:00:00Z", SEASON),
            )
            run_id = int(cursor.lastrowid)
            connection.execute(
                """
                INSERT INTO videos(
                    video_id, title, description, channel_id, channel_title,
                    published_at, thumbnail_url, first_seen_at, last_seen_at
                ) VALUES (?, ?, '', 'channel', 'Channel', ?, NULL, ?, ?)
                """,
                (
                    video_id,
                    f"{points:,} clear",
                    "2026-07-21T00:00:00Z",
                    "2026-07-21T00:00:00Z",
                    "2026-07-21T00:00:00Z",
                ),
            )
            connection.execute(
                """
                INSERT INTO discoveries(
                    run_id, video_id, query_language, query_text, result_position,
                    discovered_at
                ) VALUES (?, ?, 'test', 'test query', 1, ?)
                """,
                (run_id, video_id, "2026-07-21T00:00:00Z"),
            )
            connection.commit()
        finally:
            connection.close()

    def test_runner_orders_by_score_descending_and_caps_default_batch_at_twenty(self) -> None:
        for index in range(25):
            self.add_discovered_video(f"video-{index:02d}", 12_000_000 + index)

        candidates = load_candidates(self.discovery_db, SEASON)
        self.assertEqual(
            [candidate.video_id for candidate in candidates],
            [f"video-{index:02d}" for index in range(24, -1, -1)],
        )

        downloader = RecordingDownloader()

        def analyzer(candidate, _video_path: Path, analysis_path: Path) -> None:
            analysis_path.parent.mkdir(parents=True, exist_ok=True)
            analysis_path.write_bytes(b"analysis artifact")

        result = BatchRunner(
            catalog_path=self.discovery_db,
            season=SEASON,
            paths=self.paths,
            downloader=downloader,
            analyzer=analyzer,
        ).run_batch()

        self.assertEqual(
            list(result.attempted_video_ids),
            [f"video-{index:02d}" for index in range(24, 4, -1)],
        )

    def test_completed_artifact_is_skipped_and_download_is_kept_at_its_viewable_path(self) -> None:
        self.add_discovered_video("already-done", 12_999_999)
        self.add_discovered_video("next-video", 12_000_000)
        completed_artifact = self.paths.analysis_path("already-done")
        completed_artifact.parent.mkdir(parents=True, exist_ok=True)
        completed_artifact.write_bytes(b"existing artifact")

        downloader = RecordingDownloader()
        analyzed: list[tuple[str, Path, Path]] = []

        def analyzer(candidate, video_path: Path, analysis_path: Path) -> None:
            analyzed.append((candidate.video_id, video_path, analysis_path))
            self.assertEqual(video_path, self.paths.video_path(candidate.video_id))
            self.assertTrue(video_path.is_file())
            analysis_path.parent.mkdir(parents=True, exist_ok=True)
            analysis_path.write_bytes(b"analysis artifact")

        BatchRunner(
            catalog_path=self.discovery_db,
            season=SEASON,
            paths=self.paths,
            downloader=downloader,
            analyzer=analyzer,
        ).run_batch()

        self.assertEqual([video_id for video_id, _ in downloader.calls], ["next-video"])
        self.assertEqual(analyzed, [("next-video", self.paths.video_path("next-video"), self.paths.analysis_path("next-video"))])
        self.assertTrue(self.paths.video_path("next-video").is_file())
        self.assertTrue(self.paths.analysis_path("next-video").is_file())

    def test_failure_does_not_block_later_candidate_and_saved_artifacts_resume(self) -> None:
        self.add_discovered_video("fails-first", 12_900_000)
        self.add_discovered_video("succeeds-second", 12_800_000)
        downloader = RecordingDownloader(failing_ids={"fails-first"})
        analyzed: list[str] = []

        def analyzer(candidate, video_path: Path, analysis_path: Path) -> None:
            self.assertEqual(video_path, self.paths.video_path(candidate.video_id))
            analysis_path.parent.mkdir(parents=True, exist_ok=True)
            analysis_path.write_bytes(b"analysis artifact")
            analyzed.append(candidate.video_id)

        runner = BatchRunner(
            catalog_path=self.discovery_db,
            season=SEASON,
            paths=self.paths,
            downloader=downloader,
            analyzer=analyzer,
        )
        runner.run_batch()

        self.assertEqual(analyzed, ["succeeds-second"])
        self.assertTrue(self.paths.analysis_path("succeeds-second").is_file())
        self.assertFalse(self.paths.analysis_path("fails-first").exists())

        resumed_runner = BatchRunner(
            catalog_path=self.discovery_db,
            season=SEASON,
            paths=self.paths,
            downloader=downloader,
            analyzer=analyzer,
        )
        resumed_runner.run_batch()

        self.assertEqual(analyzed, ["succeeds-second"])
        self.assertEqual(
            [video_id for video_id, _ in downloader.calls],
            ["fails-first", "succeeds-second", "fails-first"],
        )

    def test_missing_catalog_discovers_before_loading_candidates(self) -> None:
        downloader = RecordingDownloader()
        calls: list[str] = []

        def discover() -> None:
            calls.append("discover")
            self.add_discovered_video("discovered-first", 12_345_678)

        def analyzer(candidate, _video_path: Path, analysis_path: Path) -> None:
            calls.append(f"analyze:{candidate.video_id}")
            analysis_path.parent.mkdir(parents=True, exist_ok=True)
            analysis_path.write_bytes(b"analysis artifact")

        result = BatchRunner(
            catalog_path=self.discovery_db,
            season=SEASON,
            paths=self.paths,
            downloader=downloader,
            analyzer=analyzer,
            discover=discover,
        ).run_batch()

        self.assertTrue(result.discovery_ran)
        self.assertEqual(calls, ["discover", "analyze:discovered-first"])

    def test_entire_batch_downloads_before_analysis_starts(self) -> None:
        self.add_discovered_video("higher", 12_900_000)
        self.add_discovered_video("lower", 12_800_000)
        operations: list[str] = []

        class OrderedDownloader(RecordingDownloader):
            def download(inner_self, video, destination: Path) -> Path:
                operations.append(f"download:{video.video_id}")
                return super().download(video, destination)

        def analyzer(candidate, _video_path: Path, analysis_path: Path) -> None:
            operations.append(f"analyze:{candidate.video_id}")
            analysis_path.parent.mkdir(parents=True, exist_ok=True)
            analysis_path.write_bytes(b"analysis artifact")

        BatchRunner(
            catalog_path=self.discovery_db,
            season=SEASON,
            paths=self.paths,
            downloader=OrderedDownloader(),
            analyzer=analyzer,
        ).run_batch()

        self.assertEqual(
            operations,
            ["download:higher", "download:lower", "analyze:higher", "analyze:lower"],
        )

    def test_downloaded_backlog_is_analyzed_before_any_new_download(self) -> None:
        self.add_discovered_video("missing-higher", 13_000_000)
        self.add_discovered_video("downloaded-higher", 12_900_000)
        self.add_discovered_video("downloaded-lower", 12_800_000)
        self.add_discovered_video("missing-lower", 12_700_000)
        for video_id in ("downloaded-higher", "downloaded-lower"):
            path = self.paths.video_path(video_id)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"existing video")

        downloader = RecordingDownloader()
        analyzed: list[str] = []

        def analyzer(candidate, _video_path: Path, analysis_path: Path) -> None:
            analyzed.append(candidate.video_id)
            analysis_path.parent.mkdir(parents=True, exist_ok=True)
            analysis_path.write_bytes(b"analysis artifact")

        runner = BatchRunner(
            catalog_path=self.discovery_db,
            season=SEASON,
            paths=self.paths,
            downloader=downloader,
            analyzer=analyzer,
        )
        backlog_result = runner.run_batch()

        self.assertEqual(downloader.calls, [])
        self.assertEqual(
            list(backlog_result.attempted_video_ids),
            ["downloaded-higher", "downloaded-lower"],
        )
        self.assertEqual(analyzed, ["downloaded-higher", "downloaded-lower"])

        runner.run_batch()
        self.assertEqual(
            [video_id for video_id, _path in downloader.calls],
            ["missing-higher", "missing-lower"],
        )

    def test_loop_retries_transient_failure_after_idle_boundary(self) -> None:
        self.add_discovered_video("retry-me", 12_900_000)
        attempts = 0

        class FailOnceDownloader(RecordingDownloader):
            def download(inner_self, video, destination: Path) -> Path:
                nonlocal attempts
                attempts += 1
                if attempts == 1:
                    raise RuntimeError("temporary network failure")
                return super().download(video, destination)

        def analyzer(_candidate, _video_path: Path, analysis_path: Path) -> None:
            analysis_path.parent.mkdir(parents=True, exist_ok=True)
            analysis_path.write_bytes(b"analysis artifact")

        runner = BatchRunner(
            catalog_path=self.discovery_db,
            season=SEASON,
            paths=self.paths,
            downloader=FailOnceDownloader(),
            analyzer=analyzer,
        )
        batches = runner.run_forever(idle_seconds=1.0)

        first = next(batches)
        empty = next(batches)
        with patch("kronos_analyzer.youtube_batch.time.sleep") as sleep_mock:
            retried = next(batches)

        self.assertEqual(first.failures[0].stage, "download")
        self.assertEqual(empty.attempted_count, 0)
        sleep_mock.assert_called_once_with(1.0)
        self.assertEqual(retried.analyzed_video_ids, ("retry-me",))

    def test_yt_dlp_uses_permanent_mp4_target_and_canonical_url(self) -> None:
        candidate = BatchCandidate(
            video_id="safe_id-1",
            title="12,345,678 clear",
            published_at="2026-07-21T00:00:00Z",
            points=12_345_678,
            raid_label="Slumpia: Goz",
        )
        destination = self.paths.video_path(candidate.video_id)

        with patch("kronos_analyzer.youtube_batch.subprocess.run") as run_mock:
            YtDlpDownloader("custom-yt-dlp").download(candidate, destination)

        arguments = run_mock.call_args.args[0]
        self.assertEqual(arguments[0], "custom-yt-dlp")
        self.assertIn("--no-playlist", arguments)
        self.assertIn("--remux-video", arguments)
        self.assertEqual(arguments[arguments.index("--output") + 1], str(destination))
        self.assertEqual(arguments[-1], "https://www.youtube.com/watch?v=safe_id-1")
        self.assertTrue(run_mock.call_args.kwargs["check"])

    def test_youtube_batch_cli_defaults_to_twenty_and_requires_model_inputs(self) -> None:
        parser = build_parser()
        required_arguments = [
            "youtube-batch",
            "--raid-season", SEASON,
            "--raid-skill-yolo-model", "models/raid-skill-yolo.onnx",
            "--raid-skill-model", "models/raid-skill.onnx",
            "--raid-skill-cache", "models/raid-skill-cache.duckdb",
            "--battle-cost-model", "models/battle-cost.onnx",
            "--loop",
        ]

        args = parser.parse_args(required_arguments)

        self.assertEqual(args.command, "youtube-batch")
        self.assertEqual(args.raid_season, SEASON)
        self.assertEqual(args.batch_size, 20)
        self.assertEqual(args.cuda_schedule, "blocking")
        self.assertEqual(args.max_results_per_query, DEFAULT_MAX_RESULTS_PER_QUERY)
        self.assertEqual(args.query_slice_hours, DEFAULT_QUERY_SLICE_HOURS)
        self.assertTrue(args.loop)
        self.assertEqual(args.raid_skill_yolo_model, Path("models/raid-skill-yolo.onnx"))
        self.assertEqual(args.raid_skill_model, Path("models/raid-skill.onnx"))
        self.assertEqual(args.raid_skill_cache, Path("models/raid-skill-cache.duckdb"))
        self.assertEqual(args.battle_cost_model, Path("models/battle-cost.onnx"))

        with self.assertRaises(SystemExit):
            parser.parse_args(required_arguments[:-3])


if __name__ == "__main__":
    unittest.main()
