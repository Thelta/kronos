from __future__ import annotations

import sqlite3
from tempfile import TemporaryDirectory
from pathlib import Path
import unittest
from unittest.mock import patch

from tools.download_season_thumbnails import (
    Thumbnail,
    download_thumbnail,
    load_thumbnails,
    normalize_season,
)


class _Headers:
    @staticmethod
    def get_content_type() -> str:
        return "image/jpeg"


class _Response:
    headers = _Headers()

    def __enter__(self):
        return self

    def __exit__(self, *_args) -> None:
        return None

    @staticmethod
    def read() -> bytes:
        return b"jpeg bytes"


class DownloadSeasonThumbnailsTests(unittest.TestCase):
    def test_normalizes_season(self) -> None:
        self.assertEqual(normalize_season("s089"), "S89")

    def test_loads_distinct_thumbnails_for_selected_season(self) -> None:
        with TemporaryDirectory() as directory:
            database = Path(directory) / "discovery.sqlite3"
            connection = sqlite3.connect(database)
            connection.executescript(
                """
                CREATE TABLE videos (video_id TEXT, thumbnail_url TEXT);
                CREATE TABLE discoveries (run_id INTEGER, video_id TEXT);
                CREATE TABLE discovery_runs (id INTEGER, raid_season TEXT);
                INSERT INTO videos VALUES ('abcdefghijk', 'https://example.test/a.jpg');
                INSERT INTO discovery_runs VALUES (1, 'S89'), (2, 'S89'), (3, 'S88');
                INSERT INTO discoveries VALUES
                    (1, 'abcdefghijk'), (2, 'abcdefghijk'), (3, 'abcdefghijk');
                """
            )
            connection.commit()
            connection.close()

            self.assertEqual(
                load_thumbnails(database, "S89"),
                [Thumbnail("abcdefghijk", "https://example.test/a.jpg")],
            )

    def test_download_writes_one_final_file_and_then_skips_it(self) -> None:
        with TemporaryDirectory() as directory:
            output = Path(directory)
            thumbnail = Thumbnail("abcdefghijk", "https://example.test/a.jpg")
            with patch("tools.download_season_thumbnails.urlopen", return_value=_Response()):
                self.assertEqual(
                    download_thumbnail(
                        thumbnail, output, timeout=1, retries=0, overwrite=False
                    ),
                    "downloaded",
                )
            self.assertEqual((output / "abcdefghijk.jpg").read_bytes(), b"jpeg bytes")
            self.assertEqual(list(output.glob("*.part")), [])

            with patch("tools.download_season_thumbnails.urlopen") as urlopen:
                self.assertEqual(
                    download_thumbnail(
                        thumbnail, output, timeout=1, retries=0, overwrite=False
                    ),
                    "skipped",
                )
                urlopen.assert_not_called()


if __name__ == "__main__":
    unittest.main()
