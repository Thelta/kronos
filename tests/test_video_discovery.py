from __future__ import annotations

import sqlite3
import sys
import unittest
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kronos_analyzer.video_discovery import (  # noqa: E402
    DiscoveryQuery,
    DiscoveredVideo,
    DEFAULT_MAX_RESULTS_PER_QUERY,
    DEFAULT_QUERY_SLICE_HOURS,
    RaidSeason,
    YouTubeProvider,
    acceptable_video,
    build_time_windows,
    extract_title_points,
    initialize_database,
    run_single_cycle,
)
from kronos_analyzer.cli import build_parser  # noqa: E402


RAID = RaidSeason(
    season="S87",
    label="Decagrammaton: Binah",
    start_at=datetime(2026, 7, 1, tzinfo=UTC),
    end_at=datetime(2026, 7, 8, tzinfo=UTC),
)


class FakeYouTubeProvider:
    def __init__(self, results: list[DiscoveredVideo] | Exception) -> None:
        self._results = results

    def queries(self, raid: RaidSeason):
        return (DiscoveryQuery("test", f"{raid.season} query"),)

    def search(self, query, *, published_after, published_before, max_results):
        if isinstance(self._results, Exception):
            raise self._results
        return self._results[:max_results]


class RecordingYouTubeProvider(FakeYouTubeProvider):
    def __init__(self) -> None:
        super().__init__([])
        self.windows: list[tuple[datetime, datetime]] = []

    def search(self, query, *, published_after, published_before, max_results):
        self.windows.append((published_after, published_before))
        return []


class PartiallyFailingYouTubeProvider(FakeYouTubeProvider):
    def __init__(self) -> None:
        super().__init__([video()])

    def queries(self, raid: RaidSeason):
        return (DiscoveryQuery("jp", "JP query"), DiscoveryQuery("en", "EN query"))

    def search(self, query, *, published_after, published_before, max_results):
        if query.language == "en":
            raise RuntimeError("English search unavailable")
        return super().search(
            query,
            published_after=published_after,
            published_before=published_before,
            max_results=max_results,
        )


def video(video_id: str = "shared") -> DiscoveredVideo:
    return DiscoveredVideo(
        video_id=video_id, title="12,345,678 clear", description="",
        channel_id="channel", channel_title="Channel",
        published_at="2026-07-02T00:00:00Z", thumbnail_url=None,
    )


class VideoDiscoveryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.connection = sqlite3.connect(":memory:")
        self.connection.row_factory = sqlite3.Row
        self.connection.execute("PRAGMA foreign_keys = ON")
        initialize_database(self.connection)

    def tearDown(self) -> None:
        self.connection.close()

    def test_title_filter_rejects_live_and_non_point_videos(self) -> None:
        self.assertEqual(extract_title_points("12,345,678 clear"), "12345678")
        self.assertTrue(acceptable_video("12,345,678 clear", "", "none"))
        self.assertFalse(acceptable_video("12,345,678 live clear", "", "none"))
        self.assertFalse(acceptable_video("12345 clear", "", "none"))

    def test_discovery_cli_is_youtube_only_without_platform_switch(self) -> None:
        args = build_parser().parse_args(["discover-videos", "--youtube-api-key", "key"])
        self.assertFalse(hasattr(args, "platform"))
        self.assertEqual(args.max_results_per_query, DEFAULT_MAX_RESULTS_PER_QUERY)
        self.assertEqual(args.query_slice_hours, DEFAULT_QUERY_SLICE_HOURS)

        unlimited = build_parser().parse_args([
            "discover-videos", "--youtube-api-key", "key",
            "--max-results-per-query", "0",
        ])
        self.assertEqual(unlimited.max_results_per_query, 0)

    def test_time_windows_split_without_overlap(self) -> None:
        windows = build_time_windows(
            published_after=datetime(2026, 7, 1, tzinfo=UTC),
            published_before=datetime(2026, 7, 2, 23, 59, 59, tzinfo=UTC),
            slice_hours=24,
        )

        self.assertEqual(windows, (
            (
                datetime(2026, 7, 1, tzinfo=UTC),
                datetime(2026, 7, 1, 23, 59, 59, tzinfo=UTC),
            ),
            (
                datetime(2026, 7, 2, tzinfo=UTC),
                datetime(2026, 7, 2, 23, 59, 59, tzinfo=UTC),
            ),
        ))

    def test_unlimited_provider_paginates_past_one_hundred_fifty_results(self) -> None:
        call_count = 0

        class Response:
            def __init__(self, payload):
                self._payload = payload

            def raise_for_status(self) -> None:
                return None

            def json(self):
                return self._payload

        def fake_get(_url, *, params, timeout):
            nonlocal call_count
            self.assertEqual(timeout, 60.0)
            self.assertEqual(params["maxResults"], "50")
            page = call_count
            call_count += 1
            start = page * 50
            count = 50 if page < 3 else 25
            payload = {
                "items": [
                    {
                        "id": {"videoId": f"video-{index:03d}"},
                        "snippet": {
                            "title": f"12,345,{index % 1000:03d} clear",
                            "description": "",
                            "publishedAt": "2026-07-02T00:00:00Z",
                            "liveBroadcastContent": "none",
                        },
                    }
                    for index in range(start, start + count)
                ]
            }
            if page < 3:
                payload["nextPageToken"] = f"page-{page + 1}"
            return Response(payload)

        provider = YouTubeProvider("key", query_slice_hours=0)
        with patch("httpx.get", side_effect=fake_get):
            results = provider.search(
                DiscoveryQuery("jp", "query"),
                published_after=datetime(2026, 7, 1, tzinfo=UTC),
                published_before=datetime(2026, 7, 8, tzinfo=UTC),
                max_results=0,
            )

        self.assertEqual(len(results), 175)
        self.assertEqual(call_count, 4)

    def test_sliced_provider_searches_newest_window_first_and_deduplicates(self) -> None:
        observed_after: list[str] = []

        class Response:
            def __init__(self, payload):
                self._payload = payload

            def raise_for_status(self) -> None:
                return None

            def json(self):
                return self._payload

        def fake_get(_url, *, params, timeout):
            observed_after.append(params["publishedAfter"])
            suffix = "newer" if params["publishedAfter"].startswith("2026-07-02") else "older"
            return Response({"items": [
                {
                    "id": {"videoId": "shared"},
                    "snippet": {"title": "12,345,678 clear", "liveBroadcastContent": "none"},
                },
                {
                    "id": {"videoId": suffix},
                    "snippet": {"title": "12,345,679 clear", "liveBroadcastContent": "none"},
                },
            ]})

        provider = YouTubeProvider("key", query_slice_hours=24)
        with patch("httpx.get", side_effect=fake_get):
            results = provider.search(
                DiscoveryQuery("jp", "query"),
                published_after=datetime(2026, 7, 1, tzinfo=UTC),
                published_before=datetime(2026, 7, 2, 23, 59, 59, tzinfo=UTC),
                max_results=0,
            )

        self.assertEqual(observed_after, ["2026-07-02T00:00:00Z", "2026-07-01T00:00:00Z"])
        self.assertEqual([result.video_id for result in results], ["shared", "newer", "older"])

    def test_youtube_video_id_is_the_only_video_identity(self) -> None:
        result = run_single_cycle(
            self.connection, provider=FakeYouTubeProvider([video()]), requested_season="S87",
            max_results_per_query=50, query_overlap_seconds=1800,
            now=datetime(2026, 7, 3, tzinfo=UTC), catalog=[RAID],
        )

        self.assertEqual(result.status, "success")
        self.assertEqual(result.discovery_count, 1)
        self.assertEqual(self.connection.execute("SELECT video_id FROM videos").fetchone()[0], "shared")
        for table in ("videos", "discoveries", "query_cursors"):
            columns = {row[1] for row in self.connection.execute(f"PRAGMA table_info({table})")}
            self.assertNotIn("platform", columns)
        self.assertNotIn("provider_runs", {
            row[0] for row in self.connection.execute("SELECT name FROM sqlite_master WHERE type='table'")
        })

    def test_query_failure_preserves_earlier_youtube_results(self) -> None:
        result = run_single_cycle(
            self.connection, provider=PartiallyFailingYouTubeProvider(), requested_season="S87",
            max_results_per_query=50, query_overlap_seconds=1800,
            now=datetime(2026, 7, 3, tzinfo=UTC), catalog=[RAID],
        )

        self.assertEqual(result.status, "partial_failure")
        self.assertEqual(self.connection.execute("SELECT COUNT(*) FROM videos").fetchone()[0], 1)
        self.assertIn(
            "English search unavailable",
            self.connection.execute("SELECT error_message FROM discovery_runs WHERE id=?", (result.run_id,)).fetchone()[0],
        )

    def test_repeated_runs_upsert_videos_but_keep_run_provenance(self) -> None:
        provider = FakeYouTubeProvider([video("video-1")])
        for now in (datetime(2026, 7, 3, tzinfo=UTC), datetime(2026, 7, 4, tzinfo=UTC)):
            run_single_cycle(
                self.connection, provider=provider, requested_season="S87",
                max_results_per_query=50, query_overlap_seconds=1800, now=now, catalog=[RAID],
            )

        self.assertEqual(self.connection.execute("SELECT COUNT(*) FROM videos").fetchone()[0], 1)
        self.assertEqual(self.connection.execute("SELECT COUNT(*) FROM discoveries").fetchone()[0], 2)

    def test_unknown_explicit_season_is_a_failed_run(self) -> None:
        result = run_single_cycle(
            self.connection, provider=FakeYouTubeProvider([]), requested_season="S999",
            max_results_per_query=50, query_overlap_seconds=1800,
            now=datetime(2026, 7, 3, tzinfo=UTC), catalog=[RAID],
        )

        self.assertEqual(result.status, "failed")

    def test_active_season_reuses_successful_query_cursor_with_overlap(self) -> None:
        provider = RecordingYouTubeProvider()
        first_now = datetime(2026, 7, 3, 12, tzinfo=UTC)
        second_now = datetime(2026, 7, 3, 13, tzinfo=UTC)
        for now in (first_now, second_now):
            run_single_cycle(
                self.connection, provider=provider, requested_season=None,
                max_results_per_query=50, query_overlap_seconds=1800, now=now, catalog=[RAID],
            )

        self.assertEqual(provider.windows[0], (RAID.start_at, first_now))
        self.assertEqual(provider.windows[1], (datetime(2026, 7, 3, 11, 30, tzinfo=UTC), second_now))

    def test_legacy_multi_provider_schema_is_rejected(self) -> None:
        connection = sqlite3.connect(":memory:")
        connection.execute("CREATE TABLE videos (platform TEXT, video_id TEXT)")
        with self.assertRaisesRegex(ValueError, "unsupported multi-provider schema"):
            initialize_database(connection)
        connection.close()


if __name__ == "__main__":
    unittest.main()
