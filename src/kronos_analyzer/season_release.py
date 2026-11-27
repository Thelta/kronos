"""Publish reviewed season releases in the layout plana's Homework pages read.

    ROOT/<internal>/<armor>/<REGION>/<DATE>/  one season: season.duckdb (+ .br, that season only)
                                              and its per-video Parquet files
    ROOT/<internal>/<armor>/all/              season.duckdb (+ .br): the union of every season database

A season folder is the season release and the source of truth, so a season
page downloads only its own season. ``all/`` is rebuilt from the season
databases on every publish (``rebuild_all_release`` does it on its own, e.g.
after a season folder was removed); it has no Parquet files. ``seasons.season``
is ``<REGION>/<DATE>`` (``JP/20260902``) and ``videos.season_id`` points at a
video's season row, so its files are ``<seasons.season>/timelines/<source>/<id>.parquet``
and ``<seasons.season>/skill_card_uses/<source>/<id>.parquet`` below the boss
and armor. Team and season ids are assigned once, when a season is published,
after the highest ids of the other seasons (a republished season keeps its
season_id): the union never renumbers, and the Parquet files are valid for the
season database and ``all/`` alike.

``<internal>`` comes from plana's raid calendar (the
``calendar`` of its ``/v2/manifest.json``); the armor comes from plana's
``raid_meta.json`` ``defense_type``, as in plana's ``getHomeworkArmor``.

``--push`` uploads the directory to S3 the way shittim publishes its raid
databases: ``season.duckdb.br`` goes to the ``season.duckdb`` key with
``Content-Encoding: br``, so browsers decompress it transparently.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import time
from typing import Any, Callable, Iterable

from .reviewed_export import (
    REVIEWED_SEASON_SCHEMA_VERSION, SKILL_CARD_USES_DIR, TIMELINES_DIR, create_release_tables, release_video_path,
)
from .season_calendar import (
    HOMEWORK_REGION, PLANA_MANIFEST_URL, CalendarSeason, load_calendar, lookup_season, parse_season_key,
    SEASON_KEY_PATTERN,
)

ALL_RELEASE = "all"
DATABASE_NAME = "season.duckdb"
COMPRESSED_NAME = "season.duckdb.br"
# Same quality shittim uses for its raid databases (lib/generatedb/publisher.py).
BROTLI_QUALITY = 8
# Per-video folders plana reads. validation.json, report.html and
# skill-inference/ stay out of the public tree.
PUBLISHED_FOLDERS = (SKILL_CARD_USES_DIR, TIMELINES_DIR)
DEFAULT_S3_PREFIX = "v2/homework"
PARQUET_CONTENT_TYPE = "application/x-parquet"
DATABASE_CONTENT_TYPE = "application/octet-stream"
_SAFE_PATH_PART = re.compile(r"[A-Za-z0-9_-]+")
_CHUNK = 1024 * 1024


class ReleasePublishError(ValueError):
    pass


@dataclass(frozen=True)
class RaidKey:
    """Where one boss and armor lives in plana's Homework tree."""

    internal: str
    armor: str

    def boss_dir(self, root: Path | str) -> Path:
        return Path(root) / self.internal / self.armor

    def all_dir(self, root: Path | str) -> Path:
        return self.boss_dir(root) / ALL_RELEASE

    def season_dir(self, root: Path | str, season: str) -> Path:
        """``<boss_dir>/<REGION>/<DATE>``: one season's per-video files."""
        region, date = parse_season_key(season)
        return self.boss_dir(root) / region / date


@dataclass(frozen=True)
class PublishedRelease:
    key: RaidKey
    season: CalendarSeason
    all_dir: Path
    season_dir: Path
    all_seasons: tuple[str, ...]


# --------------------------------------------------------------------------
# Raid key lookup


def load_defense_types(raid_meta: Path | str) -> dict[str, str]:
    """``defense_type`` from plana's ``data/raid_meta.json`` (boss key -> armor)."""
    payload = json.loads(Path(raid_meta).read_text(encoding="utf-8"))
    defense = payload.get("defense_type") if isinstance(payload, dict) else None
    if not isinstance(defense, dict):
        raise ReleasePublishError(f"{raid_meta} has no defense_type object")
    return {str(key): str(value) for key, value in defense.items()}


def lookup_raid_key(season: CalendarSeason, defense_types: dict[str, str]) -> RaidKey:
    """The Homework directory of a calendar season: its raid key and armor."""
    armor = defense_types.get(season.internal.split("_")[0])
    if not armor:
        raise ReleasePublishError(f"raid_meta.json has no defense_type for {season.internal.split('_')[0]!r}")
    for name, value in (("raid key", season.internal), ("armor", armor)):
        if _SAFE_PATH_PART.fullmatch(value) is None:
            raise ReleasePublishError(f"{name} {value!r} is unsafe for a release path")
    return RaidKey(internal=season.internal, armor=armor)


# --------------------------------------------------------------------------
# Local release tree


def compress_brotli(source: Path | str, target: Path | str) -> Path:
    """Brotli-compress ``source`` into ``target`` (quality 8, streamed like shittim)."""
    import brotli
    target = Path(target)
    compressor = brotli.Compressor(quality=BROTLI_QUALITY)
    with Path(source).open("rb") as reader, target.open("wb") as writer:
        while chunk := reader.read(_CHUNK):
            writer.write(compressor.process(chunk))
        writer.write(compressor.finish())
    return target


def _release_metadata(database: Path) -> tuple[list[dict[str, Any]], list[tuple[str, str, str]]]:
    """``seasons`` rows and (source, video_id, season) of a schema-v6 database."""
    import duckdb
    with duckdb.connect(str(database), read_only=True) as db:
        tables = {str(row[0]) for row in db.execute("SHOW TABLES").fetchall()}
        if "seasons" not in tables:
            raise ReleasePublishError(
                f"{database} has no seasons table; only reviewed schema-v{REVIEWED_SEASON_SCHEMA_VERSION} "
                "releases are published (migrate-release converts a v5 one)")
        columns = ("season_id", "season", "label", "boss", "schema_version", "battle_timer_max_ms")
        seasons = [dict(zip(columns, row)) for row in db.execute(
            f"SELECT {', '.join(columns)} FROM seasons ORDER BY season").fetchall()]
        for row in seasons:
            if int(row["schema_version"]) != REVIEWED_SEASON_SCHEMA_VERSION:
                raise ReleasePublishError(
                    f"{database} season {row['season']} is schema {row['schema_version']}; only reviewed "
                    f"schema-v{REVIEWED_SEASON_SCHEMA_VERSION} releases are published")
        videos = [(str(source), str(video), str(season)) for video, source, season in db.execute(
            "SELECT v.video_id, CAST(v.source AS VARCHAR), s.season FROM videos v JOIN seasons s USING (season_id) "
            "ORDER BY v.video_id").fetchall()]
    return seasons, videos


def _per_video_files(release_dir: Path, videos: Iterable[tuple[str, str]]) -> dict[str, list[tuple[str, str, Path]]]:
    """Every published folder's ``<source>/<id>.parquet`` for exactly ``videos`` (source, id)."""
    videos = list(videos)
    files: dict[str, list[tuple[str, str, Path]]] = {}
    for folder in PUBLISHED_FOLDERS:
        directory = release_dir / folder
        flat = sorted(directory.glob("*.parquet"))
        if flat:
            raise ReleasePublishError(
                f"{directory} has files from the flat layout ({flat[0].name}, ...); run "
                "migrate_release_sidecars with the release's video sources first")
        expected = {release_video_path(directory, source, video, ".parquet"): (source, video)
                    for source, video in videos}
        present = set(directory.glob("*/*.parquet"))
        problems = [f"missing {path.relative_to(release_dir).as_posix()}"
                    for path in sorted(set(expected) - present)]
        problems += [f"unexpected {path.relative_to(release_dir).as_posix()}"
                     for path in sorted(present - set(expected))]
        if problems:
            raise ReleasePublishError(f"{folder}/ does not match the release's videos: " + ", ".join(problems))
        files[folder] = [(source, video, path) for path, (source, video) in sorted(expected.items())]
    return files


def _swap_in(stage: Path, target: Path) -> None:
    """Replace ``target`` with ``stage``; a failure restores the previous directory."""
    backup = target.with_name(f".{target.name}.backup")
    if backup.exists():
        raise FileExistsError(f"stale release backup {backup} blocks publication")
    moved = False
    try:
        if target.exists():
            os.replace(target, backup)
            moved = True
        os.replace(stage, target)
    except Exception:
        if moved and backup.exists() and not target.exists():
            os.replace(backup, target)
        raise
    if backup.exists():
        shutil.rmtree(backup)


def _rewrite_team_ids(source: Path, destination: Path, mapping: dict[int, int]) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq
    table = pq.read_table(source)
    column = table.schema.get_field_index("team_id")
    try:
        ids = pa.array([mapping[int(value)] for value in table.column(column).to_pylist()], pa.uint32())
    except KeyError as error:
        raise ReleasePublishError(f"{source} names team {error.args[0]}, which its release does not have") from None
    destination.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table.set_column(column, pa.field("team_id", pa.uint32()), ids),
                   destination, compression="zstd")


def _attach(connection: Any, path: Path, alias: str) -> None:
    connection.execute(f"ATTACH '{path.as_posix().replace(chr(39), chr(39) * 2)}' AS {alias} (READ_ONLY)")


# ENUM values cross databases as text, then cast to this database's types.
_COPY_MEMBERS = ("INSERT INTO team_members BY NAME SELECT {id} AS team_id, t.* EXCLUDE (team_id, build), "
                 "CAST(t.build AS VARCHAR) AS build FROM {db}.team_members t")


def season_release_dirs(boss_dir: Path | str) -> list[Path]:
    """``<REGION>/<DATE>/`` season releases (folders with a database) below one boss and armor, in key order."""
    boss_dir = Path(boss_dir)
    if not boss_dir.is_dir():
        return []
    found = [date for region in boss_dir.iterdir()
             if region.is_dir() and region.name != ALL_RELEASE and not region.name.startswith(".")
             for date in region.iterdir()
             if date.is_dir() and not date.name.startswith(".")
             and SEASON_KEY_PATTERN.fullmatch(f"{region.name}/{date.name}") and (date / DATABASE_NAME).is_file()]
    return sorted(found, key=lambda path: (path.parent.name, path.name))


def _copy_release(db: Any, source: Path, mapping: dict[int, int] | None = None,
                  season_id: int | None = None) -> None:
    """Every row of the release database ``source`` into ``db``.

    ``mapping`` renumbers its team ids and ``season_id`` gives its one season
    a new id; without them, ids are copied unchanged.
    """
    _attach(db, source, "src")
    try:
        if mapping is None:
            team_id, join = "t.team_id", ""
        else:
            db.execute("CREATE OR REPLACE TEMP TABLE _team_map (old_id UINTEGER, new_id UINTEGER)")
            db.executemany("INSERT INTO _team_map VALUES (?, ?)", list(mapping.items()))
            team_id, join = "m.new_id", " JOIN _team_map m ON m.old_id = t.team_id"
        new_season = "season_id" if season_id is None else f"{int(season_id)}::USMALLINT"
        db.execute(f"INSERT INTO seasons BY NAME SELECT * REPLACE ({new_season} AS season_id) FROM src.seasons")
        db.execute(f"INSERT INTO videos BY NAME SELECT * REPLACE (CAST(source AS VARCHAR) AS source, "
                   f"{new_season} AS season_id) FROM src.videos")
        db.execute(f"INSERT INTO teams BY NAME SELECT {team_id} AS team_id, t.* EXCLUDE (team_id) "
                   f"FROM src.teams t{join} ORDER BY 1")
        db.execute(_COPY_MEMBERS.format(id=team_id, db="src") + join)
        if mapping is not None:
            db.execute("DROP TABLE _team_map")
    finally:
        db.execute("DETACH src")


def _build_all(boss_dir: Path, stage: Path, releases: list[Path]) -> tuple[str, ...]:
    """``stage/season.duckdb`` (+ ``.br``): the union of the season release databases, ids unchanged."""
    import duckdb
    with duckdb.connect(str(stage / DATABASE_NAME)) as db:
        create_release_tables(db)
        for release in releases:
            try:
                _copy_release(db, release / DATABASE_NAME)
            except duckdb.ConstraintException as error:
                raise ReleasePublishError(f"{release.relative_to(boss_dir).as_posix()} overlaps another season "
                                          f"(season, team or video ids): {error}") from None
        seasons = tuple(str(row[0]) for row in db.execute("SELECT season FROM seasons ORDER BY season").fetchall())
        db.execute("CHECKPOINT")
    compress_brotli(stage / DATABASE_NAME, stage / COMPRESSED_NAME)
    return seasons


def rebuild_all_release(boss_dir: Path | str) -> tuple[Path, tuple[str, ...]]:
    """Rebuild ``boss_dir/all/`` from every ``<REGION>/<DATE>/season.duckdb`` below it.

    Run it after removing a season folder by hand; publishing calls it too.
    """
    boss_dir = Path(boss_dir)
    releases = season_release_dirs(boss_dir)
    if not releases:
        raise ReleasePublishError(f"{boss_dir} has no <REGION>/<DATE>/ season releases to merge")
    stage = Path(tempfile.mkdtemp(prefix=f".{ALL_RELEASE}-", dir=boss_dir))
    try:
        seasons = _build_all(boss_dir, stage, releases)
        _swap_in(stage, boss_dir / ALL_RELEASE)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    return boss_dir / ALL_RELEASE, seasons


def publish_season_release(database: Path | str, root: Path | str, *, raid_meta: Path | str,
                           calendar: Path | str | dict[str, Any] | None = None) -> PublishedRelease:
    """Publish one built season as ``<REGION>/<DATE>/`` and rebuild ``all/`` from every season.

    The season folder is a complete season release: its own database (only
    its rows, so a season page downloads just that season) and its per-video
    files. ``all/`` is the union of every season folder's database. Team ids
    are numbered after the highest id in the other seasons, so the union never
    renumbers and each folder's Parquet files are valid for ``all/`` too.
    Republishing a season replaces its folder; other seasons are untouched.
    """
    import duckdb

    database = Path(database).resolve()
    root = Path(root).resolve()
    seasons, videos = _release_metadata(database)
    if len(seasons) != 1:
        raise ReleasePublishError(f"{database} holds {len(seasons)} seasons; publish one built season at a time")
    built = seasons[0]
    entry = lookup_season(calendar if isinstance(calendar, dict) else load_calendar(calendar), str(built["season"]))
    if entry.label != built["label"]:
        raise ReleasePublishError(f"{database} labels {entry.key} {built['label']!r}; the calendar says {entry.label!r}")
    entry.check_boss(str(built["boss"]))
    key = lookup_raid_key(entry, load_defense_types(raid_meta))
    new_files = _per_video_files(database.parent, [(source, video) for source, video, _ in videos])
    boss_dir = key.boss_dir(root)
    season_dir = key.season_dir(root, entry.key)
    if boss_dir == database.parent or boss_dir in database.parents:
        raise ReleasePublishError("the release root must not contain the source release itself")

    others = [release for release in season_release_dirs(boss_dir) if release != season_dir]
    next_id = 1
    # A republished season keeps its season_id; a new one takes the next free id.
    season_id = None
    if (season_dir / DATABASE_NAME).is_file():
        season_id = next((int(row["season_id"]) for row in _release_metadata(season_dir / DATABASE_NAME)[0]
                          if row["season"] == entry.key), None)
    taken_season_ids: set[int] = set()
    elsewhere: dict[str, str] = {}
    for release in others:
        other_seasons, other_videos = _release_metadata(release / DATABASE_NAME)
        for row in other_seasons:
            if (row["boss"], row["battle_timer_max_ms"]) != (built["boss"], built["battle_timer_max_ms"]):
                raise ReleasePublishError(
                    f"{release} season {row['season']} is {row['boss']!r} with a {row['battle_timer_max_ms']} ms "
                    f"timer; {entry.key} is {built['boss']!r} with {built['battle_timer_max_ms']} ms")
        taken_season_ids.update(int(row["season_id"]) for row in other_seasons)
        elsewhere.update({video: season for _, video, season in other_videos})
        with duckdb.connect(str(release / DATABASE_NAME), read_only=True) as db:
            next_id = max(next_id, int(db.execute("SELECT coalesce(max(team_id), 0) + 1 FROM teams").fetchone()[0]))
    if season_id is None or season_id in taken_season_ids:
        season_id = max(taken_season_ids, default=0) + 1
    clashes = [f"{source}/{video} ({elsewhere[video]})" for source, video, _ in videos if video in elsewhere]
    if clashes:
        raise ReleasePublishError(f"{entry.key} videos are already published in another season: " + ", ".join(clashes))

    season_dir.parent.mkdir(parents=True, exist_ok=True)
    season_stage = Path(tempfile.mkdtemp(prefix=f".{season_dir.name}-", dir=season_dir.parent))
    all_stage = Path(tempfile.mkdtemp(prefix=f".{ALL_RELEASE}-", dir=boss_dir))
    season_backup = season_dir.with_name(f".{season_dir.name}.backup")
    try:
        with duckdb.connect(str(database), read_only=True) as db:
            old_ids = [int(row[0]) for row in db.execute("SELECT team_id FROM teams ORDER BY team_id").fetchall()]
        mapping = {old: next_id + ordinal for ordinal, old in enumerate(old_ids)}
        with duckdb.connect(str(season_stage / DATABASE_NAME)) as db:
            create_release_tables(db)
            _copy_release(db, database, mapping, season_id)
            db.execute("CHECKPOINT")
        compress_brotli(season_stage / DATABASE_NAME, season_stage / COMPRESSED_NAME)
        for folder in PUBLISHED_FOLDERS:
            for source, video, path in new_files[folder]:
                _rewrite_team_ids(path, release_video_path(season_stage / folder, source, video, ".parquet"), mapping)
        all_seasons = _build_all(boss_dir, all_stage, sorted([*others, season_stage],
                                                             key=lambda path: (path.parent.name, path.name)))
        # The season folder goes in first and all/ last; if all/ cannot be
        # swapped in, the previous season folder comes back.
        if season_backup.exists():
            raise FileExistsError(f"stale release backup {season_backup} blocks publication")
        if season_dir.exists():
            os.replace(season_dir, season_backup)
        os.replace(season_stage, season_dir)
        try:
            _swap_in(all_stage, key.all_dir(root))
        except Exception:
            shutil.rmtree(season_dir)
            if season_backup.exists():
                os.replace(season_backup, season_dir)
            raise
        if season_backup.exists():
            shutil.rmtree(season_backup)
    finally:
        for leftover in (season_stage, all_stage):
            if leftover.exists():
                shutil.rmtree(leftover)
    return PublishedRelease(key=key, season=entry, all_dir=key.all_dir(root), season_dir=season_dir,
                            all_seasons=all_seasons)


# --------------------------------------------------------------------------
# Upload


@dataclass(frozen=True)
class PushConfig:
    bucket: str
    prefix: str = DEFAULT_S3_PREFIX
    profile: str | None = None
    region: str | None = None
    cloudfront_distribution_id: str | None = None

    @classmethod
    def from_destination(cls, *, bucket: str | None, prefix: str | None = None, s3_path: str | None = None,
                         profile: str | None = None, region: str | None = None,
                         cloudfront_distribution_id: str | None = None) -> "PushConfig":
        if s3_path and (bucket or prefix is not None):
            raise ReleasePublishError("do not combine --s3-path with --s3-bucket/--s3-prefix")
        if s3_path:
            match = re.fullmatch(r"s3://([^/]+)/?(.*)", s3_path.strip())
            if not match:
                raise ReleasePublishError(f"--s3-path must look like s3://bucket/prefix, not {s3_path!r}")
            bucket, prefix = match.group(1), match.group(2)
        bucket = (bucket or "").strip()
        if not bucket:
            raise ReleasePublishError("--push needs --s3-bucket (or S3_BUCKET) or --s3-path")
        return cls(bucket=bucket, prefix=(DEFAULT_S3_PREFIX if prefix is None else prefix).strip("/"),
                   profile=profile, region=region, cloudfront_distribution_id=cloudfront_distribution_id)

    def key(self, relative: str) -> str:
        return f"{self.prefix}/{relative}" if self.prefix else relative


@dataclass(frozen=True)
class PlannedUpload:
    path: Path
    key: str
    content_type: str
    content_encoding: str | None = None


@dataclass
class PushResult:
    uploads: list[PlannedUpload]
    invalidation_paths: list[str]
    dry_run: bool
    stale_keys: list[str] = field(default_factory=list)
    invalidation_id: str | None = None


def plan_push(release: PublishedRelease, root: Path | str, config: PushConfig) -> tuple[list[PlannedUpload], list[str]]:
    """Uploads for the published season's folder, then the ``all`` database."""
    root = Path(root).resolve()
    season = release.season_dir.resolve().relative_to(root).as_posix()
    all_relative = release.all_dir.resolve().relative_to(root).as_posix()
    uploads: list[PlannedUpload] = []
    for folder in PUBLISHED_FOLDERS:
        for path in sorted((release.season_dir / folder).glob("*/*.parquet")):
            uploads.append(PlannedUpload(path, config.key(f"{season}/{folder}/{path.parent.name}/{path.name}"),
                                         PARQUET_CONTENT_TYPE))
    # Databases are the release markers plana probes for, so they go after the files they name.
    for directory, relative in ((release.season_dir, season), (release.all_dir, all_relative)):
        uploads.append(PlannedUpload(directory / COMPRESSED_NAME, config.key(f"{relative}/{DATABASE_NAME}"),
                                     DATABASE_CONTENT_TYPE, "br"))
    return uploads, ["/" + config.key(f"{season}/*"), "/" + config.key(f"{all_relative}/*")]


def push_release(release: PublishedRelease, root: Path | str, config: PushConfig, *, dry_run: bool = False,
                 session_factory: Callable[..., Any] | None = None) -> PushResult:
    """Upload a published release to S3; never deletes remote objects."""
    uploads, invalidations = plan_push(release, root, config)
    result = PushResult(uploads=uploads, invalidation_paths=invalidations, dry_run=dry_run)
    if dry_run:
        return result
    if session_factory is None:
        import boto3
        session_factory = boto3.Session
    session = session_factory(profile_name=config.profile, region_name=config.region)
    s3 = session.client("s3")
    for upload in uploads:
        extra = {"ContentType": upload.content_type}
        if upload.content_encoding:
            extra["ContentEncoding"] = upload.content_encoding
        s3.upload_file(str(upload.path), config.bucket, upload.key, ExtraArgs=extra)
    # Files the release no longer has (a republished season's dropped videos) are reported, never deleted.
    planned = {upload.key for upload in uploads}
    paginator = s3.get_paginator("list_objects_v2")
    for directory in (release.season_dir, release.all_dir):
        prefix = config.key(directory.resolve().relative_to(Path(root).resolve()).as_posix()) + "/"
        for page in paginator.paginate(Bucket=config.bucket, Prefix=prefix):
            for item in page.get("Contents", ()):
                if item["Key"] not in planned:
                    result.stale_keys.append(item["Key"])
    if config.cloudfront_distribution_id:
        response = session.client("cloudfront").create_invalidation(
            DistributionId=config.cloudfront_distribution_id,
            InvalidationBatch={"Paths": {"Quantity": len(invalidations), "Items": invalidations},
                               "CallerReference": f"kronos-release-{time.time_ns()}"})
        result.invalidation_id = response["Invalidation"]["Id"]
    return result


__all__ = [
    "ALL_RELEASE", "COMPRESSED_NAME", "DATABASE_NAME", "HOMEWORK_REGION", "PLANA_MANIFEST_URL",
    "PublishedRelease", "PushConfig", "PushResult", "RaidKey", "ReleasePublishError",
    "compress_brotli", "load_calendar", "load_defense_types", "lookup_raid_key", "plan_push",
    "publish_season_release", "push_release", "rebuild_all_release", "season_release_dirs",
]
