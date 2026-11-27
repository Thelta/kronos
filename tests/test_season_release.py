"""Season keys and publishing reviewed releases in plana's Homework layout (no network, no AWS)."""
from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path

import brotli
import duckdb
import pyarrow.parquet as pq
import pytest

from kronos_analyzer import cli
from kronos_analyzer.reviewed_export import (
    V5_SEASON_METADATA_DDL, V5_VIDEOS_DDL, STUDENT_BUILD_DDL, TEAM_MEMBERS_DDL, TEAMS_DDL, VIDEO_SOURCE_DDL,
    _write_video_timeline, create_release_tables, write_skill_card_uses,
)
from kronos_analyzer.season_calendar import CalendarSeason, SeasonCalendarError, lookup_season
from kronos_analyzer.season_release import (
    PushConfig, RaidKey, ReleasePublishError, compress_brotli, lookup_raid_key, plan_push,
    publish_season_release, push_release, rebuild_all_release,
)

BOSS = "Communio Sanctorum: Hieronymus"
DEFENSE = {"Hieronymus": "Light", "Binah": "Heavy"}
DATES = {"S90": "20260901", "S91": "20261001"}


def calendar(*raids, ga=()):
    return {"raid": {"JP": list(raids), "EU": []}, "elimination_raid": {"JP": list(ga)}}


def ta(season, label=BOSS, internal="Hieronymus", date=None):
    return {"label": label, "internal": internal, "season": season, "date": date or DATES.get(season, "20260101"),
            "terrain": "Indoor"}


CALENDAR = calendar(ta("S90"), ta("S91"))


def make_release(directory: Path, label: str, videos: dict[str, list[int]], *, boss=BOSS,
                 timer=240_000, flat=False, v5=False) -> Path:
    """A minimal reviewed build (v6, or v5 with ``v5``): team rows, a uses and a timeline file per video."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "season.duckdb"
    key = f"JP/{DATES[label]}"
    now = datetime(2026, 11, 1)
    with duckdb.connect(str(path)) as db:
        if v5:
            for ddl in (V5_SEASON_METADATA_DDL, VIDEO_SOURCE_DDL, V5_VIDEOS_DDL, STUDENT_BUILD_DDL, TEAMS_DDL,
                        TEAM_MEMBERS_DDL):
                db.execute(ddl)
            db.execute("INSERT INTO season_metadata VALUES (?,?,5,?,?,?,1,'p','{}')", [label, boss, now, now, timer])
        else:
            create_release_tables(db)
            db.execute("INSERT INTO seasons VALUES (1,?,?,?,6,?,?,?,1)", [key, label, boss, now, now, timer])
        for video, team_ids in videos.items():
            if v5:
                db.execute("INSERT INTO videos VALUES (?, 'youtube', 'c', 'n', 'd', 1, ?)", [video, f"{label} {video}"])
            else:
                db.execute("INSERT INTO videos VALUES (?, 'youtube', 1, 'c', 'n', 'd', 1, ?)",
                           [video, f"{label} {video}"])
            for start, team_id in enumerate(team_ids):
                db.execute("INSERT INTO teams VALUES (?,?,?,?,NULL,NULL,'main',?,'main','victory',1,1,0,1,1)",
                           [team_id, video, start * 100, start * 100 + 50, start + 1])
                db.execute("INSERT INTO team_members VALUES (?,0,10000,90,'UE40',NULL,NULL)", [team_id])
    for video, team_ids in videos.items():
        folder = "" if flat else "youtube"
        for name in ("skill_card_uses", "timelines"):
            (directory / name / folder).mkdir(parents=True, exist_ok=True)
        write_skill_card_uses(directory / "skill_card_uses" / folder / f"{video}.parquet",
                              [[team_id, 1, 100, 10000, "Card", False, False, None, None, None]
                               for team_id in team_ids])
        _write_video_timeline(directory / "timelines" / folder / f"{video}.parquet",
                              [[team_id, 1, 100, 1000, 5, 3.0, "ok", None, None] for team_id in team_ids])
    return path


def raid_meta(tmp_path: Path) -> Path:
    path = tmp_path / "raid_meta.json"
    path.write_text(json.dumps({"defense_type": DEFENSE}), encoding="utf-8")
    return path


def file_ids(season_dir: Path, folder: str) -> dict[str, list[int]]:
    return {p.stem: pq.read_table(p).column("team_id").to_pylist() for p in (season_dir / folder / "youtube").glob("*.parquet")}


def tree(directory: Path) -> list[str]:
    return sorted(p.relative_to(directory).as_posix() for p in directory.rglob("*") if p.is_file())


# --- calendar lookup


def test_lookup_season_by_label_or_region_and_date():
    s91 = lookup_season(CALENDAR, "S91")
    assert s91 == CalendarSeason(region="JP", date="20261001", label="S91", boss=BOSS, internal="Hieronymus")
    assert s91.key == "JP/20261001"
    assert lookup_season(CALENDAR, "JP/20260901").label == "S90"
    s91.check_boss(BOSS)
    with pytest.raises(SeasonCalendarError, match="boss"):
        s91.check_boss("Decagrammaton: Binah")


@pytest.mark.parametrize("season, raids, ga, message", [
    ("S92", [ta("S91")], [], "no JP Total Assault"),
    ("S90-2", [ta("S90")], [], "no JP Total Assault"),  # revision labels are not guessed
    ("JP/20990101", [ta("S91")], [], "no JP Total Assault"),
    ("JP/2026", [ta("S91")], [], "REGION"),
    ("S91", [ta("S91"), ta("S91")], [], "2 JP calendar entries"),
    ("S28", [], [{**ta("S28"), "internal": "Hieronymus_Street", "armors": ["Light"]}], "Grand Assault"),
])
def test_lookup_refuses_anything_but_one_match(season, raids, ga, message):
    with pytest.raises(SeasonCalendarError, match=message):
        lookup_season(calendar(*raids, ga=ga), season)


def test_raid_key_takes_the_armor_from_raid_meta():
    assert lookup_raid_key(lookup_season(CALENDAR, "S91"), DEFENSE) == RaidKey("Hieronymus", "Light")
    street = lookup_raid_key(lookup_season(calendar(ta("S5", "Decagrammaton: Binah", "Binah_Street")), "S5"), DEFENSE)
    assert (street.internal, street.armor) == ("Binah_Street", "Heavy")
    with pytest.raises(ReleasePublishError, match="defense_type"):
        lookup_raid_key(lookup_season(calendar(ta("S1", internal="Kaitenger")), "S1"), DEFENSE)


# --- local tree


def test_brotli_copy_round_trips(tmp_path):
    source = tmp_path / "data.bin"
    source.write_bytes(b"kronos" * 300_000)
    target = compress_brotli(source, tmp_path / "data.bin.br")
    assert brotli.decompress(target.read_bytes()) == source.read_bytes()
    assert target.stat().st_size < source.stat().st_size // 100


def test_publish_writes_season_releases_and_merges_all(tmp_path):
    root = tmp_path / "root"
    meta = raid_meta(tmp_path)
    publish_season_release(make_release(tmp_path / "build91", "S91", {"vb": [1, 2], "vc": [3]}), root,
                           raid_meta=meta, calendar=CALENDAR)
    published = publish_season_release(make_release(tmp_path / "build90", "S90", {"va": [1, 2]}), root,
                                       raid_meta=meta, calendar=CALENDAR)

    boss = root / "Hieronymus" / "Light"
    all_dir = boss / "all"
    assert published.all_dir == all_dir and published.season_dir == boss / "JP" / "20260901"
    assert published.season.key == "JP/20260901"
    assert published.all_seasons == ("JP/20260901", "JP/20261001")
    # Each <REGION>/<DATE>/ is a season release; all/ holds only the merged database.
    assert tree(boss) == [
        "JP/20260901/season.duckdb", "JP/20260901/season.duckdb.br",
        *(f"JP/20260901/{folder}/youtube/va.parquet" for folder in ("skill_card_uses", "timelines")),
        "JP/20261001/season.duckdb", "JP/20261001/season.duckdb.br",
        *(f"JP/20261001/{folder}/youtube/{video}.parquet"
          for folder in ("skill_card_uses", "timelines") for video in ("vb", "vc")),
        "all/season.duckdb", "all/season.duckdb.br"]
    # A season database holds only its season, with the same team ids as all/.
    with duckdb.connect(str(boss / "JP" / "20260901" / "season.duckdb"), read_only=True) as db:
        # S91 was published first and has season_id 1; S90 takes 2.
        assert db.execute("SELECT season_id, season, label FROM seasons").fetchall() == [(2, "JP/20260901", "S90")]
        assert db.execute("SELECT DISTINCT season_id FROM videos").fetchall() == [(2,)]
        assert db.execute("SELECT team_id, video_id FROM teams ORDER BY team_id").fetchall() == [(4, "va"), (5, "va")]
        assert db.execute("SELECT team_id FROM team_members ORDER BY team_id").fetchall() == [(4,), (5,)]
    for season in ("20260901", "20261001"):
        folder = boss / "JP" / season
        assert brotli.decompress((folder / "season.duckdb.br").read_bytes()) == (folder / "season.duckdb").read_bytes()
    assert not list(root.rglob(".*"))  # no staging or backup leftovers
    assert brotli.decompress((all_dir / "season.duckdb.br").read_bytes()) == (all_dir / "season.duckdb").read_bytes()
    with duckdb.connect(str(all_dir / "season.duckdb"), read_only=True) as db:
        assert db.execute("SELECT season_id, season, label FROM seasons ORDER BY season").fetchall() == [
            (2, "JP/20260901", "S90"), (1, "JP/20261001", "S91")]
        assert db.execute("SELECT video_id, source::VARCHAR, s.season FROM videos JOIN seasons s USING (season_id) "
                          "ORDER BY video_id").fetchall() == [
            ("va", "youtube", "JP/20260901"), ("vb", "youtube", "JP/20261001"), ("vc", "youtube", "JP/20261001")]
        # S91 was published first and keeps 1-3; S90 is appended as 4-5.
        assert db.execute("SELECT team_id, video_id, start_frame FROM teams ORDER BY team_id").fetchall() == [
            (1, "vb", 0), (2, "vb", 100), (3, "vc", 0), (4, "va", 0), (5, "va", 100)]
        assert db.execute("SELECT team_id, build::VARCHAR FROM team_members ORDER BY team_id").fetchall() == [
            (i, "UE40") for i in range(1, 6)]
        assert [r[0] for r in db.execute("SHOW TABLES").fetchall()] == ["seasons", "team_members", "teams", "videos"]
    for folder in ("skill_card_uses", "timelines"):
        assert file_ids(boss / "JP" / "20260901", folder) == {"va": [4, 5]}
        assert file_ids(boss / "JP" / "20261001", folder) == {"vb": [1, 2], "vc": [3]}
        assert str(pq.read_schema(boss / "JP" / "20260901" / folder / "youtube" / "va.parquet").field("team_id").type) == "uint32"


def test_republishing_a_season_replaces_only_that_season(tmp_path):
    root = tmp_path / "root"
    meta = raid_meta(tmp_path)
    publish_season_release(make_release(tmp_path / "a", "S90", {"va": [1, 2]}), root, raid_meta=meta, calendar=CALENDAR)
    publish_season_release(make_release(tmp_path / "b", "S91", {"vb": [1], "vc": [2]}), root,
                           raid_meta=meta, calendar=CALENDAR)
    s90 = root / "Hieronymus" / "Light" / "JP" / "20260901"
    s90_bytes = {name: (s90 / name).read_bytes() for name in tree(s90)}
    published = publish_season_release(make_release(tmp_path / "c", "S91", {"vd": [1]}), root,
                                       raid_meta=meta, calendar=CALENDAR)
    assert published.all_seasons == ("JP/20260901", "JP/20261001")
    with duckdb.connect(str(published.all_dir / "season.duckdb"), read_only=True) as db:
        # The republished S91 keeps season_id 2.
        assert db.execute("SELECT season_id, season FROM seasons ORDER BY season_id").fetchall() == [
            (1, "JP/20260901"), (2, "JP/20261001")]
        assert db.execute("SELECT video_id, s.season FROM videos JOIN seasons s USING (season_id) "
                          "ORDER BY video_id").fetchall() == [
            ("va", "JP/20260901"), ("vd", "JP/20261001")]
        assert db.execute("SELECT team_id, video_id FROM teams ORDER BY team_id").fetchall() == [
            (1, "va"), (2, "va"), (3, "vd")]
        assert db.execute("SELECT count(*) FROM team_members").fetchone() == (3,)
    assert {name: (s90 / name).read_bytes() for name in tree(s90)} == s90_bytes  # untouched
    for folder in ("skill_card_uses", "timelines"):
        assert file_ids(s90, folder) == {"va": [1, 2]}
        assert file_ids(published.season_dir, folder) == {"vd": [3]}
    assert not list(root.rglob(".*"))


def test_all_is_rebuilt_from_the_season_folders(tmp_path):
    root = tmp_path / "root"
    meta = raid_meta(tmp_path)
    publish_season_release(make_release(tmp_path / "a", "S90", {"va": [1]}), root, raid_meta=meta, calendar=CALENDAR)
    publish_season_release(make_release(tmp_path / "b", "S91", {"vb": [1, 2]}), root, raid_meta=meta, calendar=CALENDAR)
    boss = root / "Hieronymus" / "Light"
    import shutil
    shutil.rmtree(boss / "JP" / "20260901")
    all_dir, seasons = rebuild_all_release(boss)
    assert seasons == ("JP/20261001",)
    with duckdb.connect(str(all_dir / "season.duckdb"), read_only=True) as db:
        assert db.execute("SELECT video_id, s.season FROM videos JOIN seasons s USING (season_id)").fetchall() == [
            ("vb", "JP/20261001")]
        # Ids are never renumbered by the union.
        assert db.execute("SELECT team_id FROM teams ORDER BY team_id").fetchall() == [(2,), (3,)]
    assert file_ids(boss / "JP" / "20261001", "timelines") == {"vb": [2, 3]}
    shutil.rmtree(boss / "JP" / "20261001")
    with pytest.raises(ReleasePublishError, match="no <REGION>/<DATE>/ season releases"):
        rebuild_all_release(boss)


def test_publish_refuses_a_flat_release_and_missing_files(tmp_path):
    meta = raid_meta(tmp_path)
    flat = make_release(tmp_path / "flat", "S91", {"va": [1]}, flat=True)
    with pytest.raises(ReleasePublishError, match="flat layout"):
        publish_season_release(flat, tmp_path / "root", raid_meta=meta, calendar=CALENDAR)
    broken = make_release(tmp_path / "broken", "S91", {"va": [1]})
    (broken.parent / "timelines" / "youtube" / "va.parquet").unlink()
    with pytest.raises(ReleasePublishError, match="missing timelines/youtube/va.parquet"):
        publish_season_release(broken, tmp_path / "root", raid_meta=meta, calendar=CALENDAR)
    assert not (tmp_path / "root").exists()


def test_publish_refuses_a_v5_release(tmp_path):
    v5 = make_release(tmp_path / "v5", "S91", {"va": [1]}, v5=True)
    with pytest.raises(ReleasePublishError, match="no seasons table.*migrate-release"):
        publish_season_release(v5, tmp_path / "root", raid_meta=raid_meta(tmp_path), calendar=CALENDAR)


def test_publish_refuses_a_video_in_another_season(tmp_path):
    root = tmp_path / "root"
    meta = raid_meta(tmp_path)
    publish_season_release(make_release(tmp_path / "a", "S90", {"va": [1]}), root, raid_meta=meta, calendar=CALENDAR)
    before = (root / "Hieronymus" / "Light" / "all" / "season.duckdb").read_bytes()
    with pytest.raises(ReleasePublishError, match=r"youtube/va \(JP/20260901\)"):
        publish_season_release(make_release(tmp_path / "b", "S91", {"va": [1]}), root, raid_meta=meta, calendar=CALENDAR)
    assert (root / "Hieronymus" / "Light" / "all" / "season.duckdb").read_bytes() == before


def test_publish_refuses_a_different_timer_and_a_wrong_label(tmp_path):
    root = tmp_path / "root"
    meta = raid_meta(tmp_path)
    publish_season_release(make_release(tmp_path / "a", "S90", {"va": [1]}), root, raid_meta=meta, calendar=CALENDAR)
    with pytest.raises(ReleasePublishError, match="180000 ms"):
        publish_season_release(make_release(tmp_path / "b", "S91", {"vb": [1]}, timer=180_000), root,
                               raid_meta=meta, calendar=CALENDAR)
    relabelled = calendar(ta("S90"), ta("S99", date=DATES["S91"]))
    with pytest.raises(ReleasePublishError, match="'S99'"):
        publish_season_release(make_release(tmp_path / "c", "S91", {"vb": [1]}), root, raid_meta=meta, calendar=relabelled)


# --- upload


class FakePaginator:
    def __init__(self, keys):
        self.keys = keys

    def paginate(self, **kwargs):
        return [{"Contents": [{"Key": key} for key in self.keys if key.startswith(kwargs["Prefix"])]}]


class FakeClient:
    def __init__(self, calls, remote=()):
        self.calls, self.remote = calls, remote

    def upload_file(self, filename, bucket, key, ExtraArgs):
        self.calls.append(("upload", bucket, key, ExtraArgs, Path(filename).name))

    def get_paginator(self, name):
        return FakePaginator(self.remote)

    def create_invalidation(self, DistributionId, InvalidationBatch):
        self.calls.append(("invalidate", DistributionId, InvalidationBatch["Paths"]["Items"]))
        return {"Invalidation": {"Id": "I1"}}


def test_push_uploads_the_all_release_brotli_database_last_and_never_deletes(tmp_path):
    root = tmp_path / "root"
    published = publish_season_release(make_release(tmp_path / "b", "S91", {"va": [1]}), root,
                                       raid_meta=raid_meta(tmp_path), calendar=CALENDAR)
    config = PushConfig.from_destination(bucket="bucket", cloudfront_distribution_id="DIST")
    calls: list = []
    stale = "v2/homework/Hieronymus/Light/JP/20261001/timelines/youtube/gone.parquet"
    sessions = []

    def session(**kwargs):
        sessions.append(kwargs)
        return type("Session", (), {"client": lambda self, name: FakeClient(calls, [stale])})()

    assert push_release(published, root, config, dry_run=True, session_factory=session).uploads
    assert calls == [] and sessions == []  # a dry run builds the plan only

    result = push_release(published, root, config, session_factory=session)
    uploads = [call for call in calls if call[0] == "upload"]
    assert [(key, extra) for _, _, key, extra, _ in uploads] == [
        ("v2/homework/Hieronymus/Light/JP/20261001/skill_card_uses/youtube/va.parquet",
         {"ContentType": "application/x-parquet"}),
        ("v2/homework/Hieronymus/Light/JP/20261001/timelines/youtube/va.parquet", {"ContentType": "application/x-parquet"}),
        ("v2/homework/Hieronymus/Light/JP/20261001/season.duckdb",
         {"ContentType": "application/octet-stream", "ContentEncoding": "br"}),
        ("v2/homework/Hieronymus/Light/all/season.duckdb",
         {"ContentType": "application/octet-stream", "ContentEncoding": "br"}),
    ]
    # The season.duckdb keys carry the Brotli files' bytes.
    assert [name for _, _, key, _, name in uploads if key.endswith("/season.duckdb")] == ["season.duckdb.br"] * 2
    assert all(bucket == "bucket" for _, bucket, *_ in uploads)
    assert calls[-1] == ("invalidate", "DIST", ["/v2/homework/Hieronymus/Light/JP/20261001/*",
                                                "/v2/homework/Hieronymus/Light/all/*"])
    assert result.stale_keys == [stale] and result.invalidation_id == "I1"


def test_push_config_parses_destinations():
    # Without --s3-prefix/--s3-path, keys land where plana's data lives.
    assert PushConfig.from_destination(bucket="b").key("Hieronymus/Light/all/season.duckdb") == (
        "v2/homework/Hieronymus/Light/all/season.duckdb")
    assert PushConfig.from_destination(bucket=None, s3_path="s3://b/site/hw/").key("x") == "site/hw/x"
    assert PushConfig.from_destination(bucket="b", prefix="").key("x") == "x"
    with pytest.raises(ReleasePublishError):
        PushConfig.from_destination(bucket=None)
    with pytest.raises(ReleasePublishError):
        PushConfig.from_destination(bucket="b", s3_path="s3://b/p")


def test_plan_push_lists_the_season_folder_and_the_database(tmp_path):
    root = tmp_path / "root"
    published = publish_season_release(make_release(tmp_path / "b", "S91", {"va": [1]}), root,
                                       raid_meta=raid_meta(tmp_path), calendar=CALENDAR)
    uploads, invalidations = plan_push(published, root, PushConfig("b", prefix="hw"))
    assert len(uploads) == 4 and invalidations == ["/hw/Hieronymus/Light/JP/20261001/*", "/hw/Hieronymus/Light/all/*"]


# --- CLI


def write_calendar(tmp_path: Path, payload=None) -> Path:
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"schema_version": 2, "calendar": payload or CALENDAR}), encoding="utf-8")
    return path


@pytest.mark.parametrize("extra, message", [
    ([], "--release needs --review-store, --discovery-db, --raid-meta"),
    (["--review-store", "r.duckdb", "--discovery-db", "d.sqlite3"], "--release needs --raid-meta"),
])
def test_release_flag_requires_its_inputs(tmp_path, extra, message):
    with pytest.raises(SystemExit, match=message):
        cli.main(["build-season-db", "--season", "S91", "--youtube-analysis", "v", str(tmp_path / "v.duckdb"),
                  "--release", str(tmp_path / "root"), *extra])


def test_reviewed_build_resolves_the_season_before_building(tmp_path):
    with pytest.raises(SeasonCalendarError, match="S99"):
        cli.main(["build-season-db", "--season", "S99", "--youtube-analysis", "v", str(tmp_path / "v.duckdb"),
                  "--review-store", str(tmp_path / "r.duckdb"), "--calendar", str(write_calendar(tmp_path))])


def test_publish_release_rejects_dry_run_without_push(tmp_path):
    with pytest.raises(SystemExit, match="--dry-run only applies with --push"):
        cli.main(["publish-release", "--database", str(tmp_path / "s.duckdb"), "--root", str(tmp_path),
                  "--raid-meta", str(tmp_path / "m.json"), "--dry-run"])


def test_publish_release_cli_dry_run(tmp_path, capsys):
    database = make_release(tmp_path / "build", "S91", {"va": [1]})
    assert cli.main(["publish-release", "--database", str(database), "--root", str(tmp_path / "root"),
                     "--raid-meta", str(raid_meta(tmp_path)), "--calendar", str(write_calendar(tmp_path)),
                     "--push", "--dry-run", "--s3-bucket", "bucket"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert (summary["raid"], summary["armor"], summary["season"], summary["label"]) == (
        "Hieronymus", "Light", "JP/20261001", "S91")
    assert summary["all_seasons"] == ["JP/20261001"]
    assert Path(summary["season_dir"]) == (tmp_path / "root" / "Hieronymus" / "Light" / "JP" / "20261001").resolve()
    assert summary["push"]["dry_run"] is True
    assert [u["key"] for u in summary["push"]["uploads"] if u["content_encoding"] == "br"] == [
        "v2/homework/Hieronymus/Light/JP/20261001/season.duckdb", "v2/homework/Hieronymus/Light/all/season.duckdb"]


def test_migrate_release_cli_converts_a_v5_release(tmp_path, capsys):
    database = make_release(tmp_path / "S91", "S91", {"va": [1]}, v5=True)
    arguments = ["migrate-release", "--database", str(database), "--calendar", str(write_calendar(tmp_path))]
    assert cli.main(arguments) == 0
    assert json.loads(capsys.readouterr().out) == {
        "database": str(database.resolve()), "season": "JP/20261001", "label": "S91", "migrated": True}
    with duckdb.connect(str(database), read_only=True) as db:
        assert db.execute("SELECT season, label, schema_version FROM seasons").fetchall() == [("JP/20261001", "S91", 6)]
        assert db.execute("SELECT video_id, season_id FROM videos").fetchall() == [("va", 1)]
    assert cli.main(arguments) == 0
    assert json.loads(capsys.readouterr().out)["migrated"] is False
    # The migrated build publishes.
    published = publish_season_release(database, tmp_path / "root", raid_meta=raid_meta(tmp_path), calendar=CALENDAR)
    assert published.all_seasons == ("JP/20261001",)
