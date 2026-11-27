from __future__ import annotations

import sys
import tempfile
import threading
import unittest
import logging
import queue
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

    def add_discovered_video(self, video_id: str, points: int, *, channel_id: str = "channel") -> None:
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
                ) VALUES (?, ?, '', ?, 'Channel', ?, NULL, ?, ?)
                """,
                (
                    video_id,
                    f"{points:,} clear",
                    channel_id,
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

    def test_video_filter_limits_downloads_and_backlog_without_dropping_pending_ids(self) -> None:
        for video_id, points in (("unselected", 13000000), ("selected", 12000000), ("other", 11000000)):
            self.add_discovered_video(video_id, points)
        self.paths.ensure_directories()
        self.paths.video_path("unselected").write_bytes(b"existing download")
        downloader = RecordingDownloader()
        analyzed = []
        runner = BatchRunner(
            self.discovery_db, season=SEASON, paths=self.paths,
            downloader=downloader,
            analyzer=lambda candidate, *_: analyzed.append(candidate.video_id),
            video_ids=("selected", "selected", "outside-season"),
        )
        result = runner.run_batch()
        self.assertEqual(result.attempted_video_ids, ("selected",))
        self.assertEqual(analyzed, ["selected"])
        self.assertEqual([video_id for video_id, _ in downloader.calls], ["selected"])
        self.assertEqual(set(self.paths.queue_path("not-analyzed").read_text().splitlines()),
                         {"unselected", "other"})
        self.assertEqual(runner.run_batch().attempted_video_ids, ())

    def test_direct_ids_run_without_discovery_catalog(self) -> None:
        downloader = RecordingDownloader()
        analyzed = []
        def analyze_direct(candidate, source, output):
            analyzed.append(candidate)
            output.write_bytes(b"analysis")
        runner = BatchRunner(
            self.discovery_db, season="S90", paths=self.paths,
            downloader=downloader, analyzer=analyze_direct,
            video_ids=("first", "second", "first"), direct_video_ids=True,
            raid_boss="Gregorius",
        )
        result = runner.run_batch()
        self.assertEqual(result.analyzed_video_ids, ("first", "second"))
        self.assertFalse(result.discovery_ran)
        self.assertFalse(self.discovery_db.exists())
        self.assertTrue(all(candidate.raid_label == "Communio Sanctorum: Gregorius" for candidate in analyzed))
        self.assertEqual(runner.run_batch().attempted_video_ids, ())

    def test_direct_ids_use_local_season_boss(self) -> None:
        connection = connect_database(self.discovery_db)
        connection.execute("INSERT INTO raid_seasons VALUES (?, ?, ?, ?, ?, ?, ?)",
                           (SEASON, "Communio Sanctorum: Gregorius", "", "", "", "", ""))
        connection.commit()
        connection.close()
        runner = BatchRunner(
            self.discovery_db, season=SEASON, paths=self.paths,
            downloader=RecordingDownloader(), analyzer=lambda candidate, source, output: output.write_bytes(b"analysis"),
            video_ids=("selected",), direct_video_ids=True,
        )
        self.assertEqual(runner.run_batch().analyzed_video_ids, ("selected",))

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
            ["fails-first", "succeeds-second"],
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

    def test_analysis_starts_while_the_next_download_is_still_running(self) -> None:
        self.add_discovered_video("higher", 12_900_000)
        self.add_discovered_video("lower", 12_800_000)
        second_download_started = threading.Event()
        release_second_download = threading.Event()
        analyzed_first_while_second_downloaded = threading.Event()

        class OrderedDownloader(RecordingDownloader):
            def download(inner_self, video, destination: Path) -> Path:
                if video.video_id == "lower":
                    second_download_started.set()
                    logging.getLogger("kronos_analyzer.youtube_batch").info("downloader-only marker")
                    self.assertTrue(release_second_download.wait(2.0))
                return super().download(video, destination)

        def analyzer(candidate, _video_path: Path, analysis_path: Path) -> None:
            if candidate.video_id == "higher":
                self.assertTrue(second_download_started.wait(2.0))
                self.assertFalse(release_second_download.is_set())
                analyzed_first_while_second_downloaded.set()
                def log_from_analyzer_child() -> None:
                    logging.getLogger("kronos_analyzer.video").info("analysis-child marker")

                child = threading.Thread(target=log_from_analyzer_child)
                child.start()
                child.join()
                release_second_download.set()
            analysis_path.parent.mkdir(parents=True, exist_ok=True)
            analysis_path.write_bytes(b"analysis artifact")

        BatchRunner(
            catalog_path=self.discovery_db,
            season=SEASON,
            paths=self.paths,
            downloader=OrderedDownloader(),
            analyzer=analyzer,
        ).run_batch()

        self.assertTrue(analyzed_first_while_second_downloaded.is_set())
        higher_log = (self.paths.logs_dir / "higher.log").read_text(encoding="utf-8")
        self.assertIn("analysis-child marker", higher_log)
        self.assertNotIn("downloader-only marker", higher_log)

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

        self.assertEqual(
            [video_id for video_id, _path in downloader.calls],
            ["missing-higher", "missing-lower"],
        )
        self.assertEqual(
            list(backlog_result.attempted_video_ids),
            ["downloaded-higher", "downloaded-lower", "missing-higher", "missing-lower"],
        )
        self.assertEqual(analyzed, ["downloaded-higher", "downloaded-lower", "missing-higher", "missing-lower"])
        self.assertEqual(runner.run_batch().attempted_count, 0)

    def test_current_files_and_banned_channels_are_editable(self) -> None:
        self.add_discovered_video("banned", 12_900_000, channel_id="blocked-channel")
        self.add_discovered_video("allowed", 12_800_000, channel_id="allowed-channel")
        self.paths.banned_channels_path.write_text("blocked-channel\n", encoding="utf-8")
        self.paths.ensure_directories()
        self.paths.current_download_path.write_text("stale-download\n", encoding="utf-8")
        self.paths.current_analysis_path.write_text("stale-analysis\n", encoding="utf-8")
        observed_current: list[str] = []

        class CheckingDownloader(RecordingDownloader):
            def download(inner_self, video, destination: Path) -> Path:
                observed_current.append(self.paths.current_download_path.read_text().strip())
                return super().download(video, destination)

        def analyzer(candidate, _source: Path, analysis_path: Path) -> None:
            observed_current.append(self.paths.current_analysis_path.read_text().strip())
            analysis_path.parent.mkdir(parents=True, exist_ok=True)
            analysis_path.write_bytes(b"analysis artifact")

        result = BatchRunner(self.discovery_db, season=SEASON, paths=self.paths,
                             downloader=CheckingDownloader(), analyzer=analyzer).run_batch()

        self.assertEqual(result.analyzed_video_ids, ("allowed",))
        self.assertEqual(observed_current, ["allowed", "allowed"])
        self.assertEqual(self.paths.current_download_path.read_text(), "")
        self.assertEqual(self.paths.current_analysis_path.read_text(), "")
        self.assertEqual((self.paths.root / "not-analyzed.txt").read_text(), "banned\n")

    def test_prefetch_waits_after_two_completed_videos(self) -> None:
        for index in range(4):
            self.add_discovered_video(f"video-{index}", 12_900_000 - index)
        first_analysis_started = threading.Event()
        fourth_download_started = threading.Event()

        class BoundedDownloader(RecordingDownloader):
            def download(inner_self, video, destination: Path) -> Path:
                if video.video_id == "video-3":
                    fourth_download_started.set()
                return super().download(video, destination)

        def analyzer(candidate, _source: Path, analysis_path: Path) -> None:
            if candidate.video_id == "video-0":
                first_analysis_started.set()
                self.assertFalse(fourth_download_started.wait(0.3))
            analysis_path.parent.mkdir(parents=True, exist_ok=True)
            analysis_path.write_bytes(b"analysis artifact")

        result = BatchRunner(self.discovery_db, season=SEASON, paths=self.paths,
                             downloader=BoundedDownloader(), analyzer=analyzer,
                             batch_size=4).run_batch()

        self.assertEqual(len(result.analyzed_video_ids), 4)
        self.assertTrue(first_analysis_started.is_set())
        self.assertTrue(fourth_download_started.is_set())

    def test_removing_ban_reenables_an_already_downloaded_video(self) -> None:
        self.add_discovered_video("downloaded-banned", 12_900_000, channel_id="blocked-channel")
        source = self.paths.video_path("downloaded-banned")
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_bytes(b"video")
        self.paths.banned_channels_path.write_text("blocked-channel\n", encoding="utf-8")
        analyzed: list[str] = []

        def analyzer(candidate, _source: Path, analysis_path: Path) -> None:
            analyzed.append(candidate.video_id)
            analysis_path.parent.mkdir(parents=True, exist_ok=True)
            analysis_path.write_bytes(b"analysis")

        runner = BatchRunner(self.discovery_db, season=SEASON, paths=self.paths,
                             downloader=RecordingDownloader(), analyzer=analyzer)
        self.assertEqual(runner.run_batch().attempted_count, 0)
        self.paths.banned_channels_path.write_text("", encoding="utf-8")
        self.assertEqual(runner.run_batch().analyzed_video_ids, ("downloaded-banned",))
        self.assertEqual(analyzed, ["downloaded-banned"])

    def test_all_excluded_candidates_discover_then_use_idle_polling(self) -> None:
        self.add_discovered_video("banned", 12_900_000, channel_id="blocked-channel")
        self.paths.banned_channels_path.write_text("blocked-channel\n", encoding="utf-8")
        discovery_calls: list[str] = []
        runner = BatchRunner(self.discovery_db, season=SEASON, paths=self.paths,
                             downloader=RecordingDownloader(), analyzer=lambda *args: None,
                             discover=lambda: discovery_calls.append("discover"))
        batches = runner.run_forever(idle_seconds=1.0)

        first = next(batches)
        with patch("kronos_analyzer.youtube_batch.time.sleep") as sleep_mock:
            second = next(batches)

        self.assertEqual(first.attempted_count, 0)
        self.assertEqual(second.attempted_count, 0)
        self.assertEqual(discovery_calls, ["discover", "discover"])
        sleep_mock.assert_called_once_with(1.0)
        self.assertEqual((self.paths.root / "not-analyzed.txt").read_text(), "banned\n")

    def test_completed_historical_collection_window_stops_loop_discovery(self) -> None:
        connection = connect_database(self.discovery_db)
        try:
            connection.execute(
                "INSERT INTO raid_seasons VALUES (?, ?, ?, ?, ?, ?, ?)",
                (SEASON, "test raid", "test", "urban", "2026-06-03T02:00:00Z",
                 "2026-06-10T02:00:00Z", "2026-09-10T00:00:00Z"),
            )
            connection.execute(
                """
                INSERT INTO discovery_runs(
                    started_at, finished_at, status, raid_season, raid_label,
                    error_message, discovery_count
                ) VALUES (?, ?, 'success', ?, ?, NULL, 0)
                """,
                ("2026-06-18T00:00:00Z", "2026-06-18T00:00:01Z", SEASON, "test raid"),
            )
            connection.execute(
                "INSERT INTO discovery_runs(started_at, finished_at, status, raid_season, raid_label) VALUES (?, ?, 'failed', ?, ?)",
                ("2026-09-10T00:00:00Z", "2026-09-10T00:00:01Z", SEASON, "test raid"),
            )
            connection.commit()
        finally:
            connection.close()

        discovery_calls: list[str] = []
        runner = BatchRunner(
            self.discovery_db, season=SEASON, paths=self.paths,
            downloader=RecordingDownloader(), analyzer=lambda *args: None,
            discover=lambda: discovery_calls.append("discover"),
        )
        result = runner.run_batch()

        self.assertFalse(result.discovery_ran)
        self.assertEqual(discovery_calls, [])

    def test_partial_discovery_failure_is_backed_off(self) -> None:
        calls: list[str] = []

        def discover() -> int:
            calls.append("discover")
            return 2

        runner = BatchRunner(
            self.discovery_db, season=SEASON, paths=self.paths,
            downloader=RecordingDownloader(), analyzer=lambda *args: None,
            discover=discover,
        )
        with patch("kronos_analyzer.youtube_batch.time.monotonic", return_value=0.0):
            first = runner.run_batch()
            second = runner.run_batch()

        self.assertTrue(first.discovery_ran)
        self.assertFalse(second.discovery_ran)
        self.assertEqual(calls, ["discover"])

        with patch("kronos_analyzer.youtube_batch.time.monotonic", return_value=300.0):
            self.assertTrue(runner.run_batch().discovery_ran)
        with patch("kronos_analyzer.youtube_batch.time.monotonic", return_value=899.0):
            self.assertFalse(runner.run_batch().discovery_ran)
        with patch("kronos_analyzer.youtube_batch.time.monotonic", return_value=900.0):
            self.assertTrue(runner.run_batch().discovery_ran)

    def test_early_success_does_not_stop_active_season_discovery(self) -> None:
        connection = connect_database(self.discovery_db)
        try:
            connection.execute(
                "INSERT INTO raid_seasons VALUES (?, ?, ?, ?, ?, ?, ?)",
                (SEASON, "test raid", "test", "urban", "2026-09-01T00:00:00Z",
                 "2026-09-08T00:00:00Z", "2026-09-10T00:00:00Z"),
            )
            connection.execute(
                "INSERT INTO discovery_runs(started_at, finished_at, status, raid_season, raid_label, discovery_count) VALUES (?, ?, 'success', ?, ?, 0)",
                ("2026-09-02T00:00:00Z", "2026-09-02T00:00:01Z", SEASON, "test raid"),
            )
            connection.commit()
        finally:
            connection.close()
        calls: list[str] = []
        result = BatchRunner(
            self.discovery_db, season=SEASON, paths=self.paths,
            downloader=RecordingDownloader(), analyzer=lambda *args: None,
            discover=lambda: calls.append("discover"),
        ).run_batch()
        self.assertTrue(result.discovery_ran)
        self.assertEqual(calls, ["discover"])

    def test_keyboard_interrupt_with_prefetch_full_joins_worker_and_keeps_pending(self) -> None:
        for index in range(4):
            self.add_discovered_video(f"video-{index}", 12_900_000 - index)
        two_waiting = threading.Event()

        class FastDownloader(RecordingDownloader):
            def download(inner_self, video, destination: Path) -> Path:
                result = super().download(video, destination)
                if video.video_id == "video-2":
                    two_waiting.set()
                return result

        def analyzer(candidate, _source: Path, _analysis_path: Path) -> None:
            if candidate.video_id == "video-0":
                self.assertTrue(two_waiting.wait(2.0))
                raise KeyboardInterrupt()

        runner = BatchRunner(self.discovery_db, season=SEASON, paths=self.paths,
                             downloader=FastDownloader(), analyzer=analyzer, batch_size=4)
        with self.assertRaises(KeyboardInterrupt):
            runner.run_batch()

        self.assertEqual(self.paths.current_download_path.read_text(), "")
        self.assertEqual(self.paths.current_analysis_path.read_text(), "")
        self.assertEqual(
            (self.paths.root / "not-analyzed.txt").read_text().splitlines(),
            ["video-0", "video-1", "video-2", "video-3"],
        )

    def test_keyboard_interrupt_waiting_for_download_joins_active_worker(self) -> None:
        self.add_discovered_video("slow", 12_900_000)
        download_started = threading.Event()
        download_finished = threading.Event()

        class SlowDownloader(RecordingDownloader):
            def download(inner_self, video, destination: Path) -> Path:
                download_started.set()
                threading.Event().wait(0.15)
                result = super().download(video, destination)
                download_finished.set()
                return result

        class InterruptingQueue(queue.Queue):
            def get(inner_self, *args, **kwargs):
                self.assertTrue(download_started.wait(1.0))
                raise KeyboardInterrupt()

        runner = BatchRunner(self.discovery_db, season=SEASON, paths=self.paths,
                             downloader=SlowDownloader(), analyzer=lambda *args: None)
        with patch("kronos_analyzer.youtube_batch.queue.Queue", InterruptingQueue):
            with self.assertRaises(KeyboardInterrupt):
                runner.run_batch()

        self.assertTrue(download_finished.is_set())
        self.assertEqual(self.paths.current_download_path.read_text(), "")
        self.assertEqual(self.paths.current_analysis_path.read_text(), "")
        self.assertEqual((self.paths.root / "not-analyzed.txt").read_text(), "slow\n")

    def test_simultaneous_download_and_analysis_failures_preserve_both_states(self) -> None:
        self.add_discovered_video("analysis-failure", 12_900_000)
        self.add_discovered_video("download-failure", 12_800_000)
        analysis_started = threading.Event()
        download_failed = threading.Event()

        class CoordinatedDownloader(RecordingDownloader):
            def download(inner_self, video, destination: Path) -> Path:
                if video.video_id == "download-failure":
                    self.assertTrue(analysis_started.wait(2.0))
                    download_failed.set()
                    raise RuntimeError("download exploded")
                return super().download(video, destination)

        def analyzer(candidate, _source: Path, _analysis_path: Path) -> None:
            analysis_started.set()
            self.assertTrue(download_failed.wait(2.0))
            raise RuntimeError("analysis exploded")

        result = BatchRunner(self.discovery_db, season=SEASON, paths=self.paths,
                             downloader=CoordinatedDownloader(), analyzer=analyzer).run_batch()

        self.assertEqual({failure.stage for failure in result.failures}, {"download", "analysis"})
        self.assertEqual(
            set((self.paths.root / "failure.txt").read_text().splitlines()),
            {"analysis-failure", "download-failure"},
        )
        self.assertEqual((self.paths.root / "not-analyzed.txt").read_text(), "")

    def test_loop_retries_failure_only_after_manual_queue_move(self) -> None:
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
        self.assertEqual((self.paths.root / "failure.txt").read_text().strip(), "retry-me")
        (self.paths.root / "failure.txt").write_text("")
        (self.paths.root / "not-analyzed.txt").write_text("retry-me\n")
        with patch("kronos_analyzer.youtube_batch.time.sleep") as sleep_mock:
            retried = next(batches)

        self.assertEqual(first.failures[0].stage, "download")
        self.assertEqual(empty.attempted_count, 0)
        sleep_mock.assert_called_once_with(1.0)
        self.assertEqual(retried.analyzed_video_ids, ("retry-me",))
        self.assertEqual((self.paths.root / "analyzed.txt").read_text().strip(), "retry-me")
        log = (self.paths.root / "logs" / "retry-me.log").read_text()
        self.assertIn("temporary network failure", log)
        self.assertIn("analysis completed", log)

    def test_analysis_failure_is_persistent_and_logged(self) -> None:
        self.add_discovered_video("broken", 12_900_000)

        def analyzer(*args):
            raise RuntimeError("analysis exploded")

        def runner():
            return BatchRunner(self.discovery_db, season=SEASON, paths=self.paths,
                               downloader=RecordingDownloader(), analyzer=analyzer)

        result = runner().run_batch()
        self.assertEqual(result.failures[0].stage, "analysis")
        self.assertEqual((self.paths.root / "failure.txt").read_text(), "broken\n")
        self.assertEqual((self.paths.root / "not-analyzed.txt").read_text(), "")
        self.assertEqual(runner().run_batch().attempted_count, 0)
        self.assertIn("analysis exploded", (self.paths.root / "logs" / "broken.log").read_text())

    def test_terminal_queue_wins_after_interrupted_move(self) -> None:
        self.add_discovered_video("done", 12_900_000)
        self.paths.ensure_directories()
        (self.paths.root / "not-analyzed.txt").write_text("done\n")
        (self.paths.root / "analyzed.txt").write_text("done\n")
        result = BatchRunner(self.discovery_db, season=SEASON, paths=self.paths,
                             downloader=RecordingDownloader(), analyzer=lambda *args: None).run_batch()
        self.assertEqual(result.attempted_count, 0)
        self.assertEqual((self.paths.root / "not-analyzed.txt").read_text(), "")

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
        selector = arguments[arguments.index("--format") + 1]
        fallbacks = selector.split("/")
        self.assertEqual(len(fallbacks), 2)
        for fallback in fallbacks:
            self.assertIn('vcodec~="^(vp9|vp09|avc1|h264|av01|av1)"', fallback)
            self.assertIn('[height<=1080]', fallback)
        self.assertEqual(
            arguments[arguments.index("--format-sort") + 1],
            "res:1080,vcodec:vp9.2",
        )
        self.assertEqual(run_mock.call_args.kwargs["stderr"], -2)
        self.assertEqual(arguments[arguments.index("--output") + 1], str(destination))
        self.assertEqual(arguments[-1], "https://www.youtube.com/watch?v=safe_id-1")
        self.assertTrue(run_mock.call_args.kwargs["check"])

    def test_downloader_reports_current_attempt_error_not_command_or_old_error(self) -> None:
        import subprocess
        candidate = BatchCandidate("video-error", "title", "", 12000000)
        self.paths.ensure_directories()
        log = self.paths.logs_dir / "video-error.log"
        log.write_text("ERROR: stale prior attempt\n", encoding="utf-8")

        def fail(command, **kwargs):
            kwargs["stdout"].write("ERROR: Requested format is not available\n")
            raise subprocess.CalledProcessError(1, command)

        with patch("kronos_analyzer.youtube_batch.subprocess.run", side_effect=fail):
            with self.assertRaisesRegex(RuntimeError, "^ERROR: Requested format is not available$"):
                YtDlpDownloader().download(candidate, self.paths.video_path(candidate.video_id))
        with patch("kronos_analyzer.youtube_batch.subprocess.run",
                   side_effect=subprocess.CalledProcessError(1, ["yt-dlp"])):
            with self.assertRaisesRegex(RuntimeError, "^yt-dlp exited with status 1; see"):
                YtDlpDownloader().download(candidate, self.paths.video_path(candidate.video_id))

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
        self.assertEqual(args.video_id, [])
        self.assertFalse(args.no_discovery)
        self.assertEqual(parser.parse_args(required_arguments + ["--video-id", "one", "--video-id", "two"]).video_id,
                         ["one", "two"])
        self.assertFalse(args.cost_gauge_flash_experiment)
        self.assertTrue(parser.parse_args(required_arguments + ["--cost-gauge-flash-experiment"]).cost_gauge_flash_experiment)

        self.assertEqual(args.command, "youtube-batch")
        self.assertEqual(args.raid_season, SEASON)
        self.assertEqual(args.batch_size, 20)
        self.assertEqual(args.cuda_schedule, "blocking")
        self.assertEqual(args.raid_skill_provider, "tensorrt")
        self.assertEqual(args.raid_skill_device_id, 0)
        self.assertEqual(args.battle_cost_provider, "tensorrt")
        self.assertEqual(args.max_results_per_query, DEFAULT_MAX_RESULTS_PER_QUERY)
        self.assertEqual(args.query_slice_hours, DEFAULT_QUERY_SLICE_HOURS)
        self.assertTrue(args.loop)
        self.assertEqual(args.raid_skill_yolo_model, Path("models/raid-skill-yolo.onnx"))
        self.assertEqual(args.raid_skill_model, Path("models/raid-skill.onnx"))
        self.assertEqual(args.raid_skill_cache, Path("models/raid-skill-cache.duckdb"))
        self.assertEqual(args.battle_cost_model, Path("models/battle-cost.onnx"))

        with self.assertRaises(SystemExit):
            parser.parse_args(required_arguments[:-3])


    def test_no_discovery_never_calls_api_when_catalog_is_empty(self) -> None:
        from kronos_analyzer.cli import handle_youtube_batch

        args = build_parser().parse_args([
            "youtube-batch", "--raid-season", SEASON, "--no-discovery",
            "--db-path", str(self.discovery_db), "--output-root", str(self.root),
            "--raid-skill-yolo-model", "yolo.onnx", "--raid-skill-model", "skill.onnx",
            "--raid-skill-cache", "cache.duckdb", "--battle-cost-model", "cost.onnx",
        ])
        with patch("kronos_analyzer.video_discovery.run_discovery_command") as discover, \
             patch("kronos_analyzer.cli._create_video_analysis_runtime") as runtime:
            self.assertEqual(handle_youtube_batch(args), 0)
            discover.assert_not_called()
            runtime.assert_not_called()

    def test_batch_forwards_flash_experiment_to_each_analysis(self) -> None:
        from kronos_analyzer.cli import handle_youtube_batch

        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                arguments = [
                    "youtube-batch", "--raid-season", SEASON,
                    "--raid-skill-yolo-model", "yolo.onnx",
                    "--raid-skill-model", "skill.onnx",
                    "--raid-skill-cache", "cache.duckdb",
                    "--battle-cost-model", "cost.onnx",
                ]
                if enabled:
                    arguments.append("--cost-gauge-flash-experiment")
                    arguments.extend([
                        "--mobile-ocr-batch-size", "1", "--ocr-rec-batch-size", "32",
                        "--ocr-rec-preprocess", "torch_fused", "--video-decoder-device", "cuda",
                        "--raid-skill-yolo-batch-size", "1", "--raid-skill-arcface-batch-size", "4",
                        "--pipeline-profile",
                    ])
                args = build_parser().parse_args(arguments)
                with patch("kronos_analyzer.youtube_batch.BatchRunner") as runner, \
                     patch("kronos_analyzer.analysis_store.recover_completed_analysis", return_value=None), \
                     patch("kronos_analyzer.cli._create_video_analysis_runtime", return_value=(None, None, None)) as runtime, \
                     patch("kronos_analyzer.cli.create_video_source") as source, \
                     patch("kronos_analyzer.cli.analyze_video") as analyze:
                    runner.return_value.run_batch.return_value.failures = ()
                    handle_youtube_batch(args)
                    callback = runner.call_args.kwargs["analyzer"]
                    for video_id in ("first", "second"):
                        callback(BatchCandidate(video_id, "title", "", 12000000),
                                 self.paths.video_path(video_id), self.paths.analysis_path(video_id))
                    self.assertEqual(analyze.call_count, 2)
                    self.assertTrue(all(call.kwargs["cost_gauge_flash_experiment"] is enabled
                                        for call in analyze.call_args_list))
                    self.assertEqual(runtime.call_count, 2)
                    self.assertEqual(runtime.call_args.args[0].ocr_rec_batch_size, 32)
                    self.assertEqual(runtime.call_args.args[0].ocr_rec_preprocess, "torch_fused")
                    for video_id, call in zip(("first", "second"), analyze.call_args_list):
                        self.assertEqual(call.kwargs["mobile_ocr_batch_size"], 1 if enabled else 8)
                        self.assertEqual(call.kwargs["raid_skill_yolo_batch_size"], 1 if enabled else 8)
                        self.assertEqual(call.kwargs["raid_skill_arcface_batch_size"], 4 if enabled else 32)
                        self.assertEqual(call.kwargs["pipeline_profile_path"],
                                         self.paths.analysis_dir / f"{video_id}.pipeline-trace.json.gz" if enabled else None)
                    source.assert_called_with("cuda" if enabled else "auto")


    def test_batch_recreates_consumed_auxiliary_sessions_but_reuses_ocr(self) -> None:
        from types import SimpleNamespace
        from kronos_analyzer.cli import handle_youtube_batch

        args = build_parser().parse_args([
            "youtube-batch", "--raid-season", SEASON,
            "--raid-skill-yolo-model", "yolo.onnx", "--raid-skill-model", "skill.onnx",
            "--raid-skill-cache", "cache.duckdb", "--battle-cost-model", "cost.onnx",
        ])
        for fail_first in (False, True):
            with self.subTest(fail_first=fail_first):
                consumed = []
                def analyze(**kwargs):
                    skill = kwargs["raid_skill_analyzer"]
                    cost = kwargs["battle_cost_classifier"]
                    self.assertIsNotNone(skill.binding)
                    self.assertIsNotNone(cost.binding)
                    consumed.append((skill, cost))
                    skill.binding = cost.binding = None
                    if fail_first and len(consumed) == 1:
                        raise RuntimeError("first video failed after session cleanup")

                with patch("kronos_analyzer.youtube_batch.BatchRunner") as runner, \
                     patch("kronos_analyzer.analysis_store.recover_completed_analysis", return_value=None), \
                     patch("kronos_analyzer.cli.prepare_ocr_tensorrt_caches") as prepare, \
                     patch("kronos_analyzer.cli.create_ocr_engine", return_value=object()) as ocr, \
                     patch("kronos_analyzer.raid_skills.create_raid_skill_analyzer", side_effect=lambda **kw: SimpleNamespace(binding=object())) as skills, \
                     patch("kronos_analyzer.cli.BattleCostModelLayer", side_effect=lambda *a: SimpleNamespace(binding=object())) as costs, \
                     patch("kronos_analyzer.cli._battle_cost_profile", return_value=None), \
                     patch("kronos_analyzer.cli.create_video_source"), \
                     patch("kronos_analyzer.cli.analyze_video", side_effect=analyze):
                    runner.return_value.run_batch.return_value.failures = ()
                    handle_youtube_batch(args)
                    callback = runner.call_args.kwargs["analyzer"]
                    for index, video_id in enumerate(("first", "second")):
                        candidate = BatchCandidate(video_id, "title", "", 12000000)
                        if fail_first and index == 0:
                            with self.assertRaisesRegex(RuntimeError, "first video failed"):
                                callback(candidate, self.paths.video_path(video_id), self.paths.analysis_path(video_id))
                        else:
                            callback(candidate, self.paths.video_path(video_id), self.paths.analysis_path(video_id))
                    prepare.assert_called_once()
                    ocr.assert_called_once()
                    self.assertEqual(skills.call_count, 2)
                    self.assertEqual(costs.call_count, 2)
                    self.assertIsNot(consumed[0][0], consumed[1][0])


if __name__ == "__main__":
    unittest.main()
