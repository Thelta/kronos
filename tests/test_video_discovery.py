from __future__ import annotations

import sqlite3
import sys
import tempfile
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
    hydrate_discovery_descriptions,
    initialize_database,
    run_single_cycle,
)
from kronos_analyzer.cli import build_parser, main  # noqa: E402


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

    def test_drumbarka_queries_include_japanese_name_and_legacy_alias(self) -> None:
        raid = RaidSeason("S89", "The Library of Lore: Drumbarka", RAID.start_at, RAID.end_at)
        queries = YouTubeProvider("test-key").queries(raid)
        self.assertEqual([(query.language, query.text) for query in queries], [
            ("jp", "総力戦 ドラム缶ガニ"),
            ("jp", "総力戦 ドラムバルカ"),
            ("en", "blue archive Drumbarka"),
        ])

    def test_corrected_japanese_query_discovers_videos_and_logs_filter_counts(self) -> None:
        raid = RaidSeason("S89", "The Library of Lore: Drumbarka", RAID.start_at, RAID.end_at)

        class Response:
            def __init__(self, items):
                self.items = items

            def raise_for_status(self):
                pass

            def json(self):
                return {"items": self.items}

        def fake_get(url, *, params, timeout):
            if url.endswith("/videos"):
                return Response([{"id": "jp-video", "snippet": {"title": "12,345,678 clear"}}])
            if params["q"] != "総力戦 ドラム缶ガニ":
                return Response([])
            return Response([
                {"id": {"videoId": "jp-video"}, "snippet": {"title": "12,345,678 clear"}},
                {"id": {"videoId": "guide"}, "snippet": {"title": "guide"}},
                {"id": {"videoId": "stream"}, "snippet": {"title": "12,345,678 live"}},
            ])

        with patch("httpx.get", side_effect=fake_get), self.assertLogs("kronos_analyzer.video_discovery", level="INFO") as logs:
            result = run_single_cycle(
                self.connection, provider=YouTubeProvider("test-key", query_slice_hours=0),
                requested_season="S89", max_results_per_query=0, query_overlap_seconds=1800,
                now=datetime(2026, 7, 3, tzinfo=UTC), catalog=[raid],
            )
        self.assertEqual(result.discovery_count, 1)
        self.assertTrue(any("raw=3 accepted=1 rejected_live=1 rejected_no_score=1" in line for line in logs.output))
        self.assertFalse(any("test-key" in line for line in logs.output))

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

    def test_hydration_cli_defaults_and_machine_summary(self) -> None:
        args = build_parser().parse_args(["hydrate-youtube-descriptions", "--raid-season", "s087"])
        self.assertEqual(args.db_path, Path("outputs/video-discovery/discovery.sqlite3"))
        self.assertIsNone(args.youtube_api_key)

        class Result:
            def as_dict(self):
                return {"raid_season": "S87", "selected": 3, "updated": 2, "missing": 1}

        with patch("kronos_analyzer.video_discovery.hydrate_discovery_descriptions", return_value=Result()) as hydrate:
            with patch("builtins.print") as print_mock:
                self.assertEqual(main(["hydrate-youtube-descriptions", "--raid-season", "s087", "--db-path", "source.sqlite3", "--youtube-api-key", "key"]), 0)
        hydrate.assert_called_once_with(db_path=Path("source.sqlite3"), raid_season="s087", youtube_api_key="key")
        self.assertEqual(print_mock.call_args.args[0], '{"raid_season":"S87","selected":3,"updated":2,"missing":1}')

    def test_time_windows_split_without_overlap(self) -> None:
        windows = build_time_windows(
            published_after=datetime(2026, 7, 1, tzinfo=UTC),
            published_before=datetime(2026, 7, 2, 23, 59, 59, tzinfo=UTC),
            slice_hours=24,
        )

        self.assertEqual(windows, (
            (
                datetime(2026, 7, 1, tzinfo=UTC),
                datetime(2026, 7, 2, tzinfo=UTC),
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
            if _url.endswith("/videos"):
                ids = params["id"].split(",")
                return Response({"items": [
                    {"id": video_id, "snippet": {
                        "title": f"12,345,{int(video_id.rsplit('-', 1)[1]) % 1000:03d} clear",
                        "description": "full description\\nwith details",
                        "publishedAt": "2026-07-02T00:00:00Z",
                    }}
                    for video_id in ids
                ]})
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

    def test_exact_two_week_window_never_sends_empty_third_request(self) -> None:
        start = datetime(2026, 6, 3, 2, tzinfo=UTC)
        middle = datetime(2026, 6, 10, 2, tzinfo=UTC)
        end = datetime(2026, 6, 17, 2, tzinfo=UTC)
        self.assertEqual(build_time_windows(published_after=start, published_before=end, slice_hours=168),
                         ((start, middle), (middle, end)))
        provider = YouTubeProvider("test-key", query_slice_hours=168)
        with patch.object(provider, "_search_window", return_value=[]) as search:
            provider.search(DiscoveryQuery("en", "blue archive Drumbarka"),
                            published_after=start, published_before=end, max_results=0)
        self.assertEqual(search.call_count, 2)
        for call in search.call_args_list:
            self.assertLess(call.kwargs["published_after"], call.kwargs["published_before"])

    def test_empty_or_reversed_ranges_make_no_search_request(self) -> None:
        start = datetime(2026, 6, 17, 2, tzinfo=UTC)
        for end in (start, datetime(2026, 6, 16, 2, tzinfo=UTC)):
            for slice_hours in (0, 24, 168):
                provider = YouTubeProvider("test-key", query_slice_hours=slice_hours)
                with patch.object(provider, "_search_window") as search:
                    self.assertEqual(provider.search(DiscoveryQuery("en", "query"),
                                     published_after=start, published_before=end, max_results=0), [])
                    search.assert_not_called()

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
            if _url.endswith("/videos"):
                return Response({"items": [
                    {"id": video_id, "snippet": {
                        "title": "12,345,678 clear" if video_id == "shared" else "12,345,679 clear",
                        "description": "full description",
                        "publishedAt": "2026-07-02T00:00:00Z",
                    }}
                    for video_id in params["id"].split(",")
                ]})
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

    def test_provider_hydrates_search_results_before_discovery_upsert(self) -> None:
        class Response:
            def __init__(self, payload):
                self._payload = payload

            def raise_for_status(self) -> None:
                return None

            def json(self):
                return self._payload

        def fake_get(url, *, params, timeout):
            if url.endswith("/videos"):
                self.assertEqual(params["id"], "full-video")
                return Response({"items": [{"id": "full-video", "snippet": {
                    "title": "12,345,678 authoritative",
                    "description": "first full line\nsecond full line",
                    "channelId": "authoritative-channel",
                    "channelTitle": "Authoritative Channel",
                    "publishedAt": "2026-07-02T01:02:03Z",
                }}]})
            return Response({"items": [{"id": {"videoId": "full-video"}, "snippet": {
                "title": "12,345,678 search title", "description": "truncated...",
                "liveBroadcastContent": "none",
            }}]})

        with patch("httpx.get", side_effect=fake_get):
            result = run_single_cycle(
                self.connection, provider=YouTubeProvider("key", query_slice_hours=0), requested_season="S87",
                max_results_per_query=50, query_overlap_seconds=1800,
                now=datetime(2026, 7, 3, tzinfo=UTC), catalog=[RAID],
            )

        self.assertEqual(result.status, "success")
        row = self.connection.execute("SELECT title, description, channel_id, published_at FROM videos WHERE video_id='full-video'").fetchone()
        self.assertEqual(tuple(row), ("12,345,678 authoritative", "first full line\nsecond full line", "authoritative-channel", "2026-07-02T01:02:03Z"))

    def test_hydrate_existing_descriptions_batches_by_fifty_and_scopes_season(self) -> None:
        self.connection.execute("INSERT INTO discovery_runs(started_at, finished_at, status, raid_season, raid_label, error_message) VALUES ('x', 'x', 'success', 'S087', 'Binah', NULL)")
        season_run = int(self.connection.execute("SELECT last_insert_rowid()").fetchone()[0])
        self.connection.execute("INSERT INTO discovery_runs(started_at, finished_at, status, raid_season, raid_label, error_message) VALUES ('x', 'x', 'success', 'S88', 'Other', NULL)")
        other_run = int(self.connection.execute("SELECT last_insert_rowid()").fetchone()[0])
        for index in range(51):
            video_id = f"video-{index:03d}"
            self.connection.execute(
                "INSERT INTO videos VALUES (?, 'search title', 'truncated...', 'search-channel', 'Search', '2026-01-01T00:00:00Z', NULL, 'x', 'x')",
                (video_id,),
            )
            self.connection.execute("INSERT INTO discoveries(run_id, video_id, query_language, query_text, result_position, discovered_at) VALUES (?, ?, 'jp', 'q', ?, 'x')", (season_run, video_id, index))
        self.connection.execute("INSERT INTO videos VALUES ('other-season', 'other', 'keep', 'c', 'C', 'x', NULL, 'x', 'x')")
        self.connection.execute("INSERT INTO discoveries(run_id, video_id, query_language, query_text, result_position, discovered_at) VALUES (?, 'other-season', 'jp', 'q', 1, 'x')", (other_run,))
        self.connection.commit()
        calls: list[list[str]] = []

        class Response:
            def __init__(self, payload):
                self._payload = payload

            def raise_for_status(self) -> None:
                return None

            def json(self):
                return self._payload

        def fake_get(_url, *, params, timeout):
            ids = params["id"].split(",")
            calls.append(ids)
            return Response({"items": [
                {"id": video_id, "snippet": {
                    "title": f"12,345,{int(video_id[-3:]):03d} full",
                    "description": f"full {video_id}\nwith multiline evidence",
                    "channelId": "full-channel", "channelTitle": "Full Channel",
                    "publishedAt": "2026-07-02T00:00:00Z",
                }}
                for video_id in ids if video_id != "video-050"
            ]})

        with patch("httpx.get", side_effect=fake_get):
            # Persist the in-memory test database for the public repair workflow.
            with tempfile.TemporaryDirectory() as temporary_directory:
                db_path = Path(temporary_directory) / "discovery.sqlite3"
                disk = sqlite3.connect(db_path)
                self.connection.backup(disk)
                disk.close()
                result = hydrate_discovery_descriptions(db_path=db_path, raid_season="s087", youtube_api_key="key")
                check = sqlite3.connect(db_path)
                try:
                    self.assertEqual(check.execute("SELECT description FROM videos WHERE video_id='video-000'").fetchone()[0], "full video-000\nwith multiline evidence")
                    self.assertEqual(check.execute("SELECT description FROM videos WHERE video_id='video-050'").fetchone()[0], "truncated...")
                    self.assertEqual(check.execute("SELECT description FROM videos WHERE video_id='other-season'").fetchone()[0], "keep")
                finally:
                    check.close()

        self.assertEqual([len(call) for call in calls], [50, 1])
        self.assertEqual((result.raid_season, result.selected, result.updated, result.missing), ("S87", 51, 50, 1))

    def test_hydration_failure_leaves_existing_description_unchanged(self) -> None:
        self.connection.execute("INSERT INTO discovery_runs(started_at, finished_at, status, raid_season, raid_label, error_message) VALUES ('x', 'x', 'success', 'S87', 'Binah', NULL)")
        run_id = int(self.connection.execute("SELECT last_insert_rowid()").fetchone()[0])
        self.connection.execute("INSERT INTO videos VALUES ('video-1', 'title', 'truncated...', 'c', 'C', 'x', NULL, 'x', 'x')")
        self.connection.execute("INSERT INTO discoveries(run_id, video_id, query_language, query_text, result_position, discovered_at) VALUES (?, 'video-1', 'jp', 'q', 1, 'x')", (run_id,))
        self.connection.commit()
        with tempfile.TemporaryDirectory() as temporary_directory:
            db_path = Path(temporary_directory) / "discovery.sqlite3"
            disk = sqlite3.connect(db_path)
            self.connection.backup(disk)
            disk.close()
            with patch("httpx.get", side_effect=RuntimeError("videos.list unavailable")):
                with self.assertRaisesRegex(RuntimeError, "videos.list unavailable"):
                    hydrate_discovery_descriptions(db_path=db_path, raid_season="S87", youtube_api_key="key")
            check = sqlite3.connect(db_path)
            try:
                self.assertEqual(check.execute("SELECT description FROM videos WHERE video_id='video-1'").fetchone()[0], "truncated...")
            finally:
                check.close()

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

    def test_historical_season_searches_two_weeks_despite_earlier_raid_end(self) -> None:
        provider = RecordingYouTubeProvider()
        result = run_single_cycle(
            self.connection, provider=provider, requested_season="S87",
            max_results_per_query=0, query_overlap_seconds=1800,
            now=datetime(2026, 9, 1, tzinfo=UTC), catalog=[RAID],
        )
        self.assertEqual(result.status, "success")
        self.assertEqual(provider.windows, [(RAID.start_at, datetime(2026, 7, 15, tzinfo=UTC))])

    def test_second_week_upload_is_discovered_and_persisted(self) -> None:
        uploaded_at = datetime(2026, 7, 12, tzinfo=UTC)

        class DateFilteringProvider(FakeYouTubeProvider):
            def search(inner_self, query, *, published_after, published_before, max_results):
                if published_after <= uploaded_at <= published_before:
                    return [DiscoveredVideo("late-upload", "12,345,678 clear", "", "c", "C",
                                            "2026-07-12T00:00:00Z", None)]
                return []

        result = run_single_cycle(
            self.connection, provider=DateFilteringProvider([]), requested_season="S87",
            max_results_per_query=0, query_overlap_seconds=1800,
            now=datetime(2026, 9, 1, tzinfo=UTC), catalog=[RAID],
        )
        self.assertEqual(result.discovery_count, 1)
        self.assertEqual(self.connection.execute("SELECT video_id FROM videos").fetchone()[0], "late-upload")

    def test_post_raid_collection_remains_active_and_caps_window_at_now(self) -> None:
        provider = RecordingYouTubeProvider()
        now = datetime(2026, 7, 10, tzinfo=UTC)
        result = run_single_cycle(
            self.connection, provider=provider, requested_season=None,
            max_results_per_query=0, query_overlap_seconds=1800,
            now=now, catalog=[RAID],
        )
        self.assertEqual(result.status, "success")
        self.assertEqual(provider.windows, [(RAID.start_at, now)])

    def test_legacy_multi_provider_schema_is_rejected(self) -> None:
        connection = sqlite3.connect(":memory:")
        connection.execute("CREATE TABLE videos (platform TEXT, video_id TEXT)")
        with self.assertRaisesRegex(ValueError, "unsupported multi-provider schema"):
            initialize_database(connection)
        connection.close()


if __name__ == "__main__":
    unittest.main()
