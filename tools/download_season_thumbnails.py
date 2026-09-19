"""Download canonical YouTube thumbnails recorded by Kronos discovery.

Unlike ``yt-dlp --write-thumbnail``, this tool does not extract video formats or
probe speculative thumbnail variants.  It downloads the exact best thumbnail
URL returned by the YouTube Data API and stored in the discovery database.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
import re
import sqlite3
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATABASE = ROOT / "outputs/video-discovery/discovery.sqlite3"
VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")


@dataclass(frozen=True)
class Thumbnail:
    video_id: str
    url: str


def normalize_season(value: str) -> str:
    match = re.fullmatch(r"(?i)s0*(\d+)", value.strip())
    if match is None:
        raise argparse.ArgumentTypeError("season must look like S89")
    return f"S{int(match.group(1))}"


def load_thumbnails(database: Path, season: str) -> list[Thumbnail]:
    if not database.is_file():
        raise FileNotFoundError(f"Discovery database does not exist: {database}")

    connection = sqlite3.connect(f"file:{database.resolve().as_posix()}?mode=ro", uri=True)
    try:
        rows = connection.execute(
            """
            SELECT DISTINCT v.video_id, v.thumbnail_url
            FROM videos AS v
            JOIN discoveries AS d ON d.video_id = v.video_id
            JOIN discovery_runs AS r ON r.id = d.run_id
            WHERE upper(r.raid_season) = ?
              AND v.thumbnail_url IS NOT NULL
              AND v.thumbnail_url <> ''
            ORDER BY v.video_id
            """,
            (season,),
        ).fetchall()
    finally:
        connection.close()

    thumbnails: list[Thumbnail] = []
    for video_id, url in rows:
        video_id = str(video_id)
        if not VIDEO_ID_RE.fullmatch(video_id):
            raise ValueError(f"Unsafe YouTube video ID in discovery database: {video_id!r}")
        thumbnails.append(Thumbnail(video_id=video_id, url=str(url)))
    return thumbnails


def download_thumbnail(
    thumbnail: Thumbnail,
    output_dir: Path,
    *,
    timeout: float,
    retries: int,
    overwrite: bool,
) -> str:
    target = output_dir / f"{thumbnail.video_id}.jpg"
    if not overwrite and target.is_file() and target.stat().st_size > 0:
        return "skipped"

    request = Request(
        thumbnail.url,
        headers={"User-Agent": "kronos-thumbnail-downloader/1.0"},
    )
    error: Exception | None = None
    for attempt in range(retries + 1):
        try:
            with urlopen(request, timeout=timeout) as response:
                content_type = response.headers.get_content_type()
                data = response.read()
            if not content_type.startswith("image/"):
                raise ValueError(
                    f"{thumbnail.video_id}: expected an image, got {content_type!r}"
                )
            if not data:
                raise ValueError(f"{thumbnail.video_id}: server returned an empty image")

            temporary = output_dir / f".{thumbnail.video_id}.jpg.part"
            temporary.write_bytes(data)
            temporary.replace(target)
            return "downloaded"
        except (HTTPError, URLError, TimeoutError, ValueError) as exc:
            error = exc
            if attempt < retries:
                time.sleep(min(2**attempt, 4))

    raise RuntimeError(f"{thumbnail.video_id}: {error}") from error


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--season", required=True, type=normalize_season)
    parser.add_argument("--db-path", type=Path, default=DEFAULT_DATABASE)
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Defaults to outputs/youtube/<SEASON>/thumbnails.",
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Report what would be downloaded without making network requests.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.workers < 1:
        raise ValueError("--workers must be at least 1")
    if args.timeout <= 0:
        raise ValueError("--timeout must be positive")
    if args.retries < 0:
        raise ValueError("--retries cannot be negative")

    output_dir = args.output or ROOT / "outputs/youtube" / args.season / "thumbnails"
    thumbnails = load_thumbnails(args.db_path, args.season)
    existing = sum(
        (output_dir / f"{thumbnail.video_id}.jpg").is_file()
        and (output_dir / f"{thumbnail.video_id}.jpg").stat().st_size > 0
        for thumbnail in thumbnails
    )
    pending = len(thumbnails) if args.overwrite else len(thumbnails) - existing
    print(
        f"season={args.season} discovered={len(thumbnails)} existing={existing} "
        f"pending={pending} output={output_dir}"
    )
    if args.dry_run or not thumbnails:
        return 0

    output_dir.mkdir(parents=True, exist_ok=True)
    counts = {"downloaded": 0, "skipped": 0, "failed": 0}
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(
                download_thumbnail,
                thumbnail,
                output_dir,
                timeout=args.timeout,
                retries=args.retries,
                overwrite=args.overwrite,
            ): thumbnail
            for thumbnail in thumbnails
        }
        for future in as_completed(futures):
            thumbnail = futures[future]
            try:
                status = future.result()
            except Exception as exc:  # each failure is reported without cancelling the season
                counts["failed"] += 1
                print(f"FAILED {exc}")
            else:
                counts[status] += 1
                if status == "downloaded":
                    print(f"downloaded {thumbnail.video_id}.jpg")

    print(
        f"complete downloaded={counts['downloaded']} skipped={counts['skipped']} "
        f"failed={counts['failed']}"
    )
    return 1 if counts["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
