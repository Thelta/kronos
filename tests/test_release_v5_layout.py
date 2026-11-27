"""Release v5 layout: integer keys, student_build, 0-based slots, unprefixed cards, migration and projection."""
from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import sys
from types import SimpleNamespace
import zipfile

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_season_database import make_artifact, make_three_team_artifact  # noqa: E402

from kronos_analyzer import reviewed_export  # noqa: E402
from kronos_analyzer.analysis_reader import aggregate_video_attempts  # noqa: E402
from kronos_analyzer.reviewed_export import (  # noqa: E402
    STAR_CODE_BUILD, STUDENT_BUILD_DDL, TEAMS_DDL,
    build_for_star, migrate_release_sidecars, migrate_release_to_v5, migrate_release_to_v6, release_video_path,
    strip_portrait_prefix,
    use_sid,
)
from kronos_analyzer.roster_review.join import load_join  # noqa: E402
from kronos_analyzer.roster_review.schema import connect as connect_review  # noqa: E402
from kronos_analyzer.roster_review.slots import SlotAssignment  # noqa: E402
from kronos_analyzer.roster_review.truth import TruthMember, write_truth  # noqa: E402
from kronos_analyzer.season_calendar import CalendarSeason, SeasonCalendarError  # noqa: E402
from kronos_analyzer.season_database import SeasonVideoInput, build_season_database  # noqa: E402
from kronos_analyzer.season_export_bundle import render_report, write_export_bundle  # noqa: E402


@pytest.mark.parametrize("code, build", [
    (11, "one"), (12, "two"), (13, "three"), (14, "four"), (15, "five"),
    (21, "UE30"), (22, "UE40"), (23, "UE50"), (24, "UE60"),
    (None, None), (0, None), (16, None), (25, None), (5, None), ("", None),
])
def test_star_code_maps_to_student_build(code, build):
    assert build_for_star(code) == build


def test_every_star_state_has_a_build_and_the_enum_matches_plana():
    assert sorted(STAR_CODE_BUILD) == [11, 12, 13, 14, 15, 21, 22, 23, 24]
    assert STUDENT_BUILD_DDL == ("CREATE TYPE student_build AS ENUM "
                                 "('one', 'two', 'three', 'four', 'five', 'UE30', 'UE40', 'UE50', 'UE60')")


def test_prefix_strip_is_exact():
    assert strip_portrait_prefix("Skill_Portrait_CH0334_01") == "CH0334_01"
    assert strip_portrait_prefix("Skill_Portrait_Skill_Portrait_X") == "Skill_Portrait_X"
    assert strip_portrait_prefix("skill_portrait_X") == "skill_portrait_X"
    assert strip_portrait_prefix("Airi") == "Airi"
    assert strip_portrait_prefix(None) is None


def test_use_sid_resolves_cards_variants_and_rio_copies():
    join = load_join()
    assert use_sid(join, "Skill_Portrait_Airi", ["23000"]) == 23000
    # Stateful variants and form conversions are in the portrait join.
    for card, sid in [("Skill_Portrait_CH0334", 10134), ("Skill_Portrait_CH0334_01", 10134),
                      ("Skill_Portrait_CH0334_02", 10134), ("Skill_Portrait_CH0187Mod", 10062)]:
        assert use_sid(join, card, []) == sid
    # A Rio copy carries the copied ally's card: the ally owns the use, not the roster's Rio.
    assert use_sid(join, "Skill_Portrait_Akane", ["23000"]) == int(join.sid_for_portrait("Skill_Portrait_Akane").sid) != 23000
    assert use_sid(join, "Skill_Portrait_NoSuchCard", ["23000"]) is None
    assert use_sid(join, None, []) is None


def test_use_sid_falls_back_to_stateful_family_base_card_and_roster(tmp_path):
    path = tmp_path / "join.json"
    path.write_text(json.dumps({
        "students": {"10001": {"jp": "A", "en": "A", "dev": "CH0001", "path": "a", "role": "striker"},
                     "10002": {"jp": "B", "en": "B", "dev": "CH0002", "path": "b", "role": "striker"}},
        "portraits": {"Skill_Portrait_CH0001": {"sid": "10001", "source": "costume"}},
    }), encoding="utf-8")
    join = load_join(portraits_path=path)
    assert use_sid(join, "Skill_Portrait_CH0001_03", []) == 10001          # base card of a variant
    assert use_sid(join, "Skill_Portrait_CH0334_01", []) == 10134          # stateful family, not in this join
    assert use_sid(join, "Skill_Portrait_CH0002Mod", ["10001", "10002"]) == 10002  # unique roster dev name
    assert use_sid(join, "Skill_Portrait_CH0099", ["10001", "10002"]) is None


BINAH_S1 = CalendarSeason(region="JP", date="20000101", label="S1", boss="Decagrammaton: Binah", internal="Binah")


def _team(start=10, end=20):
    return SimpleNamespace(started_at_frame_index=start, ended_at_frame_index=end, result_outcome="victory",
                           result_battle_time_ms=1000, entry_hp=10, exit_hp=0, total_hp=10, damage=10,
                           raid_timeline=[], segment_index=1)


def _use(card, frame, copy=False):
    return SimpleNamespace(attempt_index=1, team_index=1, frame_index=frame, video_time_ms=frame * 100,
                           skill_card_id=card, copy=copy, auto=False, dim_start_video_time_ms=None,
                           dim_end_video_time_ms=None, cost_reduction=None)


def test_insert_team_writes_zero_based_slots_builds_sids_and_diagnostics():
    join = load_join()
    members = tuple((SlotAssignment(sid, slot, "thumbnail"), (sid, slot, 90, star, "thumbnail"))
                    for sid, slot, star in (("10134", 1, 15), ("23000", 5, 24), ("10062", 2, None)))
    with duckdb.connect() as db:
        reviewed_export._create_schema(db, "JP/20000101", "S1", boss="b", timer_max_ms=1, review_schema_version=1)
        diagnostics: list = []
        use_rows: list = []
        reviewed_export._insert_team(
            db, join, "video", "main", "main", 1, {"start_ms": 0, "end_ms": 1}, SimpleNamespace(attempt_index=1),
            _team(), members, (_use("Skill_Portrait_CH0334_01", 1), _use("Skill_Portrait_Airi", 2, copy=True),
                               _use("Skill_Portrait_Akane", 3), _use("Skill_Portrait_Nope", 4)),
            timeline_rows=[], use_rows=use_rows, diagnostics=diagnostics, team_id=7)
        assert db.execute("SELECT team_id, slot, sid, level, build::VARCHAR, assist, mulligan FROM team_members ORDER BY slot").fetchall() == [
            (7, 0, 10134, 90, "five", None, None), (7, 1, 10062, 90, None, None, None), (7, 4, 23000, 90, "UE60", None, None)]
        assert "skill_card_uses" not in {row[0] for row in db.execute("SHOW TABLES").fetchall()}
        assert [(row[3], row[4], row[5]) for row in sorted(use_rows, key=lambda row: row[1])] == [
            (10134, "CH0334_01", False), (23000, "Airi", True),
            (int(join.sid_for_portrait("Skill_Portrait_Akane").sid), "Akane", False), (None, "Nope", False)]
    codes = {row["code"]: row for row in diagnostics}
    assert codes["skill_use_sid_unresolved"]["message"] == "Skill_Portrait_Nope"
    assert "Akane" in codes["skill_use_sid_not_in_team"]["message"] and codes["skill_use_sid_not_in_team"]["team_id"] == 7


def _write_review(tmp_path, videos):
    review_path = tmp_path / "review.duckdb"
    review = connect_review(review_path)
    review.execute("INSERT INTO review_run VALUES (1,now(),'test','hash','corpus','{}')")
    for video_id, artifact in videos.items():
        review.execute("INSERT INTO video VALUES (?, ?, NULL, 'Decagrammaton: Binah', NULL, 1)", [video_id, str(artifact)])
        for team in aggregate_video_attempts(artifact)[0].team_segments:
            review.execute(
                "INSERT INTO segment (video_id,start_frame,end_frame,start_ms,end_ms,first_seen_run,last_seen_run,attempt_seen,team_seen) "
                "VALUES (?,?,?,?,?,1,1,1,1)",
                [video_id, team.started_at_frame_index, team.ended_at_frame_index, 100, 100])
            write_truth(review, video_id=video_id, start_frame=team.started_at_frame_index,
                        end_frame=team.ended_at_frame_index, status="confirmed",
                        members=[TruthMember("10000", 1, 90, 21, "thumbnail")])
    review.close()
    discovery = tmp_path / "discovery.sqlite3"
    with sqlite3.connect(discovery) as connection:
        connection.execute("CREATE TABLE videos(video_id,title,description,channel_id,channel_title)")
        for video_id in videos:
            connection.execute("INSERT INTO videos VALUES (?,?,'d','UC1','Channel')", [video_id, "1"])
    join_path = tmp_path / "join.json"
    join_path.write_text(json.dumps({
        "students": {"10000": {"jp": "Aru", "en": "Aru", "dev": "Aru", "path": "aru", "role": "striker"}},
        "portraits": {}}), encoding="utf-8")
    return review_path, discovery, load_join(portraits_path=join_path)


def test_team_numbering_is_deterministic_and_independent_of_input_order(tmp_path):
    videos = {"vid_b": make_three_team_artifact(str(tmp_path)), "vid_a": make_artifact(str(tmp_path), "one.duckdb", 1)}
    review_path, discovery, join = _write_review(tmp_path, videos)
    results = []
    for index, order in enumerate((("vid_b", "vid_a"), ("vid_a", "vid_b"))):
        output = tmp_path / f"out{index}" / "season.duckdb"
        build_season_database("S1", [SeasonVideoInput(v, videos[v]) for v in order], output_path=output,
                              review_store=review_path, student_join=join, discovery_path=discovery,
                              calendar_season=BINAH_S1)
        with duckdb.connect(str(output), read_only=True) as db:
            assert db.execute("SELECT DISTINCT s.season FROM videos JOIN seasons s USING (season_id)").fetchall() == [
                ("JP/20000101",)]
            results.append(db.execute("SELECT team_id, video_id, start_frame FROM teams ORDER BY team_id").fetchall())
        timelines = {p.stem: set(pq.read_table(p).column("team_id").to_pylist())
                     for p in (output.parent / "timelines" / "youtube").glob("*.parquet")}
        assert sorted(p.name for p in (output.parent / "timelines").iterdir()) == ["youtube"]
        assert timelines["vid_a"] == {1} and timelines["vid_b"] == {2, 3, 4}
        evidence = json.loads((output.parent / "skill-inference" / "youtube" / "vid_b.json").read_text(encoding="utf-8"))
        assert sorted(team["team_id"] for team in evidence["teams"]) == [2, 3, 4]
    assert results[0] == results[1]
    assert [(row[0], row[1]) for row in results[0]] == [(1, "vid_a"), (2, "vid_b"), (3, "vid_b"), (4, "vid_b")]
    assert [row[2] for row in results[0][1:]] == sorted(row[2] for row in results[0][1:])


def _legacy_release(path: Path, *, early_v5: bool) -> None:
    """A v4-shaped release (or the earlier v5 with per-use columns): string team ids, star columns, prefixed cards."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(str(path)) as db:
        db.execute("CREATE TABLE season_metadata AS SELECT 'S9' AS season, ? AS schema_version", [5 if early_v5 else 4])
        db.execute("CREATE TABLE videos (video_id VARCHAR PRIMARY KEY)")
        db.execute("INSERT INTO videos VALUES ('vb'), ('va')")
        db.execute(TEAMS_DDL.replace("team_id UINTEGER", "team_id VARCHAR"))
        db.execute("""CREATE TABLE team_members (team_id VARCHAR NOT NULL, slot INTEGER NOT NULL, student_id VARCHAR NOT NULL,
          canonical_name VARCHAR NOT NULL, display_name VARCHAR NOT NULL, role VARCHAR NOT NULL, level INTEGER,
          star INTEGER, star_color VARCHAR, star_count INTEGER, slot_source VARCHAR NOT NULL, PRIMARY KEY (team_id, slot))""")
        extra = ", rio_copy BOOLEAN, auto BOOLEAN, dim_start_video_time_ms BIGINT, dim_end_video_time_ms BIGINT, cost_reduction DOUBLE" if early_v5 else ""
        db.execute("CREATE TABLE skill_card_uses (team_id VARCHAR NOT NULL, frame_index BIGINT NOT NULL, "
                   f"video_time_ms BIGINT NOT NULL, skill_card_id VARCHAR, character_id VARCHAR{extra})")
        # Hash-style ids sort opposite to (video_id, start_frame) so the renumbering is visible.
        for team_id, video, start in (("team_z", "va", 5), ("team_y", "va", 50), ("team_a", "vb", 1)):
            db.execute("INSERT INTO teams VALUES (?,?,?,?,NULL,NULL,'main',1,'main','victory',1000,10,0,10,10)",
                       [team_id, video, start, start + 10])
            db.execute("INSERT INTO team_members VALUES (?,1,'23000','Airi','Airi','striker',90,?,?,?,'thumbnail'), "
                       "(?,5,'10134','Aris','Aris','special',NULL,NULL,NULL,NULL,'form')",
                       [team_id, 23, "blue", 3, team_id])
        db.execute("INSERT INTO skill_card_uses (team_id, frame_index, video_time_ms, skill_card_id, character_id) VALUES "
                   "('team_a',1,100,'Skill_Portrait_Airi','Skill_Portrait_Airi'),"
                   "('team_z',2,200,'Skill_Portrait_CH0334_01','Skill_Portrait_CH0334_01'),"
                   "('team_z',3,300,NULL,NULL)")
        if early_v5:
            db.execute("UPDATE skill_card_uses SET rio_copy=(frame_index=1), auto=true, dim_start_video_time_ms=5, "
                       "dim_end_video_time_ms=9, cost_reduction=2.5")


@pytest.mark.parametrize("early_v5", [False, True])
def test_migrate_release_to_v5_converts_a_legacy_release(tmp_path, early_v5):
    path = tmp_path / "rel" / "season.duckdb"
    _legacy_release(path, early_v5=early_v5)
    with duckdb.connect(str(path)) as db:
        mapping = migrate_release_to_v5(db)
        assert mapping == {"team_z": 1, "team_y": 2, "team_a": 3}
        assert db.execute("SELECT team_id, video_id, start_frame FROM teams ORDER BY team_id").fetchall() == [
            (1, "va", 5), (2, "va", 50), (3, "vb", 1)]
        assert [(c[0], c[1]) for c in db.execute("DESCRIBE team_members").fetchall()] == [
            ("team_id", "UINTEGER"), ("slot", "UTINYINT"), ("sid", "INTEGER"), ("level", "UTINYINT"),
            ("build", db.execute("SELECT data_type FROM information_schema.columns WHERE table_name='team_members' AND column_name='build'").fetchone()[0]),
            ("assist", "BOOLEAN"), ("mulligan", "UTINYINT")]
        # star 23 is blue 3 -> UE50; the second member has no star.
        assert db.execute("SELECT slot, sid, level, build::VARCHAR, assist, mulligan FROM team_members WHERE team_id=1 ORDER BY slot").fetchall() == [
            (0, 23000, 90, "UE50", None, None), (4, 10134, None, None, None, None)]
        assert db.execute("SELECT video_id, source::VARCHAR FROM videos ORDER BY video_id").fetchall() == [
            ("va", "youtube"), ("vb", "youtube")]
        assert db.execute("SELECT schema_version FROM season_metadata").fetchone() == (5,)
        assert migrate_release_to_v5(db) == {}  # already current
        assert {r[0] for r in db.execute("SHOW TABLES").fetchall()} == {
            "season_metadata", "videos", "teams", "team_members"}
    # One file per video that has teams: va holds team 1's uses, vb holds team 3's.
    assert sorted(p.name for p in (path.parent / "skill_card_uses").iterdir()) == ["youtube"]
    uses_dir = path.parent / "skill_card_uses" / "youtube"
    assert sorted(p.name for p in uses_dir.iterdir()) == ["va.parquet", "vb.parquet"]
    uses = pq.read_table(uses_dir / "va.parquet")
    assert uses.column_names == [
        "team_id", "frame_index", "video_time_ms", "sid", "skill_card", "rio_copy", "auto",
        "dim_start_video_time_ms", "dim_end_video_time_ms", "cost_reduction"]
    rows = [tuple(row.values()) for row in uses.to_pylist()] + [
        tuple(row.values()) for row in pq.read_table(uses_dir / "vb.parquet").to_pylist()]
    expected_extra = [(True, True, 5, 9, 2.5), (False, True, 5, 9, 2.5)] if early_v5 else [(False, False, None, None, None)] * 2
    assert rows[0] == (1, 2, 200, 10134, "CH0334_01", *expected_extra[1])
    assert rows[1] == (1, 3, 300, None, None, *expected_extra[1])
    assert rows[2] == (3, 1, 100, 23000, "Airi", *expected_extra[0])


def test_migrate_moves_an_integer_id_release_with_names_and_a_uses_table(tmp_path):
    """The layout before this change: integer ids, names in team_members, uses inside the database."""
    path = tmp_path / "rel" / "season.duckdb"
    path.parent.mkdir(parents=True)
    with duckdb.connect(str(path)) as db:
        db.execute("CREATE TABLE season_metadata AS SELECT 'S9' AS season, 5 AS schema_version")
        db.execute("CREATE TABLE videos (video_id VARCHAR PRIMARY KEY, title VARCHAR)")
        db.execute("INSERT INTO videos VALUES ('va', 't')")
        db.execute(STUDENT_BUILD_DDL)
        db.execute(TEAMS_DDL)
        db.execute("INSERT INTO teams VALUES (4,'va',5,15,NULL,NULL,'main',1,'main','victory',1000,10,0,10,10)")
        db.execute("""CREATE TABLE team_members (team_id UINTEGER NOT NULL, slot UTINYINT NOT NULL, sid INTEGER NOT NULL,
          canonical_name VARCHAR NOT NULL, display_name VARCHAR NOT NULL, role VARCHAR NOT NULL,
          level UTINYINT, build student_build, slot_source VARCHAR NOT NULL, PRIMARY KEY (team_id, slot))""")
        db.execute("INSERT INTO team_members VALUES (4,0,23000,'Airi','Airi','striker',90,'UE50','thumbnail')")
        db.execute("""CREATE TABLE skill_card_uses (team_id UINTEGER NOT NULL, frame_index BIGINT NOT NULL,
          video_time_ms BIGINT NOT NULL, sid INTEGER, skill_card VARCHAR, rio_copy BOOLEAN NOT NULL, auto BOOLEAN NOT NULL,
          dim_start_video_time_ms BIGINT, dim_end_video_time_ms BIGINT, cost_reduction DOUBLE)""")
        db.execute("INSERT INTO skill_card_uses VALUES (4,2,200,99999,'Airi',true,false,1,2,3.0)")
        assert migrate_release_to_v5(db) == {}  # ids unchanged, so no sidecar rewrite is needed
        assert db.execute("SELECT * EXCLUDE (build), build::VARCHAR FROM team_members").fetchall() == [
            (4, 0, 23000, 90, None, None, "UE50")]
        assert db.execute("SELECT video_id, source::VARCHAR, title FROM videos").fetchall() == [("va", "youtube", "t")]
        assert "skill_card_uses" not in {r[0] for r in db.execute("SHOW TABLES").fetchall()}
    # The stored sid is kept as-is rather than re-resolved from the card.
    assert pq.read_table(path.parent / "skill_card_uses" / "youtube" / "va.parquet").to_pylist() == [{
        "team_id": 4, "frame_index": 2, "video_time_ms": 200, "sid": 99999, "skill_card": "Airi",
        "rio_copy": True, "auto": False, "dim_start_video_time_ms": 1, "dim_end_video_time_ms": 2,
        "cost_reduction": 3.0}]


def test_migrate_refuses_to_overwrite_an_existing_uses_folder(tmp_path):
    path = tmp_path / "rel" / "season.duckdb"
    _legacy_release(path, early_v5=False)
    (path.parent / "skill_card_uses").mkdir()
    (path.parent / "skill_card_uses" / "va.parquet").write_bytes(b"keep")
    with duckdb.connect(str(path)) as db, pytest.raises(FileExistsError):
        migrate_release_to_v5(db)
    assert (path.parent / "skill_card_uses" / "va.parquet").read_bytes() == b"keep"


def test_migrate_release_sidecars_rewrites_team_ids(tmp_path):
    release = tmp_path / "rel"
    (release / "timelines").mkdir(parents=True)
    (release / "skill-inference").mkdir()
    pq.write_table(pa.table({"team_id": ["team_z", "team_z", "team_a"], "frame_index": [1, 2, 3]}),
                   release / "timelines" / "va.parquet")
    (release / "skill-inference" / "va.json").write_text(json.dumps({"teams": [{"team_id": "team_a"}]}), encoding="utf-8")
    migrate_release_sidecars(release, {"team_z": 1, "team_a": 3})
    table = pq.read_table(release / "timelines" / "va.parquet")
    assert table.column("team_id").to_pylist() == [1, 1, 3] and str(table.schema.field("team_id").type) == "uint32"
    assert json.loads((release / "skill-inference" / "va.json").read_text(encoding="utf-8"))["teams"] == [{"team_id": 3}]
    migrate_release_sidecars(release, {})  # idempotent once rewritten


def test_migrate_release_sidecars_moves_flat_files_into_source_folders(tmp_path):
    release = tmp_path / "rel"
    for folder in ("timelines", "skill-inference", "skill_card_uses"):
        (release / folder).mkdir(parents=True)
    pq.write_table(pa.table({"team_id": ["team_z", "team_a"]}), release / "timelines" / "va.parquet")
    (release / "skill-inference" / "va.json").write_text(json.dumps({"teams": [{"team_id": "team_a"}]}), encoding="utf-8")
    (release / "skill_card_uses" / "va.parquet").write_bytes(b"uses")
    migrate_release_sidecars(release, {"team_z": 1, "team_a": 3}, sources={"va": "youtube"})
    for folder, name in (("timelines", "va.parquet"), ("skill-inference", "va.json"), ("skill_card_uses", "va.parquet")):
        assert [p.relative_to(release / folder).as_posix() for p in (release / folder).rglob("*") if p.is_file()] == [
            f"youtube/{name}"]
    assert pq.read_table(release / "timelines" / "youtube" / "va.parquet").column("team_id").to_pylist() == [1, 3]
    assert json.loads((release / "skill-inference" / "youtube" / "va.json").read_text(encoding="utf-8"))["teams"] == [
        {"team_id": 3}]
    assert (release / "skill_card_uses" / "youtube" / "va.parquet").read_bytes() == b"uses"


def test_migrate_release_sidecars_rejects_files_without_a_video(tmp_path):
    release = tmp_path / "rel"
    (release / "timelines").mkdir(parents=True)
    pq.write_table(pa.table({"team_id": [1]}), release / "timelines" / "stray.parquet")
    with pytest.raises(ValueError, match="stray.parquet"):
        migrate_release_sidecars(release, {}, sources={"va": "youtube"})
    assert (release / "timelines" / "stray.parquet").exists()


def test_release_video_path_requires_a_known_source_and_safe_id(tmp_path):
    assert release_video_path(tmp_path, "youtube", "a-B_1", ".parquet") == tmp_path / "youtube" / "a-B_1.parquet"
    with pytest.raises(ValueError, match="source"):
        release_video_path(tmp_path, "bilibili", "a", ".parquet")
    with pytest.raises(ValueError, match="unsafe"):
        release_video_path(tmp_path, "youtube", "../a", ".parquet")


def test_skill_card_uses_source_reads_flat_and_per_source_layouts(tmp_path):
    from kronos_analyzer.reviewed_export import skill_card_uses_source, write_skill_card_uses
    path = tmp_path / "rel" / "season.duckdb"
    (path.parent / "skill_card_uses" / "youtube").mkdir(parents=True)
    write_skill_card_uses(path.parent / "skill_card_uses" / "flat.parquet",
                          [[1, 1, 100, 1, "A", False, False, None, None, None]])
    write_skill_card_uses(path.parent / "skill_card_uses" / "youtube" / "nested.parquet",
                          [[2, 2, 200, 2, "B", False, False, None, None, None]])
    with duckdb.connect(str(path)) as db:
        source = skill_card_uses_source(db, path)
        assert db.execute(f"SELECT team_id, skill_card FROM {source} ORDER BY team_id").fetchall() == [
            (1, "A"), (2, "B")]


def _current_release(path: Path) -> None:
    _legacy_release(path, early_v5=True)
    with duckdb.connect(str(path)) as db:
        migrate_release_to_v5(db)


def test_bundle_ships_season_duckdb_and_skill_uses_per_video(tmp_path):
    path = tmp_path / "S9" / "season.duckdb"
    _current_release(path)
    archive = write_export_bundle(path, tmp_path / "out.zip")
    with zipfile.ZipFile(archive) as bundle:
        names = bundle.namelist()
        bundle.extractall(tmp_path / "unpacked")
        report = bundle.read("S9/report.html").decode()
    assert "S9/season.duckdb" in names
    assert not any(name.startswith("S9/tables/") for name in names)
    # Skill-card uses ship as one Parquet file per video.
    assert sorted(name for name in names if name.startswith("S9/skill_card_uses/")) == [
        "S9/skill_card_uses/youtube/va.parquet", "S9/skill_card_uses/youtube/vb.parquet"]
    unpacked = tmp_path / "unpacked" / "S9"
    assert pq.read_schema(unpacked / "skill_card_uses" / "youtube" / "va.parquet").names == [
        "team_id", "frame_index", "video_time_ms", "sid", "skill_card", "rio_copy", "auto",
        "dim_start_video_time_ms", "dim_end_video_time_ms", "cost_reduction"]
    with duckdb.connect(str(unpacked / "season.duckdb"), read_only=True) as db:
        assert {r[0] for r in db.execute("SHOW TABLES").fetchall()} == {
            "season_metadata", "videos", "teams", "team_members"}
        assert db.execute("SELECT slot, sid, level, build::VARCHAR FROM team_members WHERE team_id=3 ORDER BY slot").fetchall() == [
            (0, 23000, 90, "UE50"), (4, 10134, None, None)]
    assert "UE50" in report and "<th>sid</th>" in report and "23000" in report
    # Names are no longer stored; the report looks them up from the sid.
    assert load_join().students["23000"].name_en in report


def test_bundle_of_an_older_release_ships_its_database(tmp_path):
    path = tmp_path / "S9" / "season.duckdb"
    path.parent.mkdir()
    with duckdb.connect(str(path)) as db:
        db.execute("CREATE TABLE season_metadata AS SELECT 'S9' AS season, 4 AS schema_version")
        db.execute("CREATE TABLE teams (team_id VARCHAR, start_frame BIGINT)")
        db.execute("CREATE TABLE team_members (team_id VARCHAR, slot INTEGER, student_id VARCHAR, star INTEGER)")
    with zipfile.ZipFile(write_export_bundle(path, tmp_path / "out.zip")) as bundle:
        names = bundle.namelist()
    assert "S9/season.duckdb" in names
    assert not any(name.startswith("S9/tables/") for name in names)


def test_report_shows_sid_and_build_zero_based_slot_first():
    html = render_report({
        "season_metadata": [{"season": "S9"}],
        "teams": [{"team_id": 1, "video_id": "v", "sequence_id": "main", "sequence_order": 1}],
        "team_members": [{"team_id": 1, "slot": 4, "sid": 10134, "canonical_name": "Aris", "level": 90,
                          "build": "UE30", "slot_source": "form"},
                         {"team_id": 1, "slot": 0, "sid": 23000, "canonical_name": "Airi", "level": 80,
                          "build": "one", "slot_source": "form"}],
    })
    assert html.index("23000") < html.index("10134") and "UE30" in html


def test_migrate_release_to_v6_keys_seasons_by_region_and_date(tmp_path):
    path = tmp_path / "S9" / "season.duckdb"
    _current_release(path)
    with duckdb.connect(str(path)) as db:
        db.execute("DROP TABLE season_metadata")
        db.execute(reviewed_export.V5_SEASON_METADATA_DDL)
        db.execute("INSERT INTO season_metadata VALUES ('S9','B',5,now(),now(),180000,2,'p','{}')")
        season = CalendarSeason(region="JP", date="20250101", label="S9", boss="B", internal="Boss")
        with pytest.raises(ValueError, match="S8"):
            migrate_release_to_v6(db, CalendarSeason(region="JP", date="20250101", label="S8", boss="B", internal="Boss"))
        with pytest.raises(SeasonCalendarError, match="boss"):
            migrate_release_to_v6(db, CalendarSeason(region="JP", date="20250101", label="S9", boss="C", internal="Boss"))
        assert migrate_release_to_v6(db, season) is True
        tables = {r[0] for r in db.execute("SHOW TABLES").fetchall()}
        assert tables == {"seasons", "videos", "teams", "team_members"}
        assert [r[0] for r in db.execute("DESCRIBE seasons").fetchall()] == [
            "season_id", "season", "label", "boss", "schema_version", "created_at", "exported_at",
            "battle_timer_max_ms", "review_schema_version"]
        assert db.execute("SELECT season, label, boss, schema_version FROM seasons").fetchall() == [
            ("JP/20250101", "S9", "B", 6)]
        assert db.execute("SELECT video_id, season_id FROM videos ORDER BY video_id").fetchall() == [
            ("va", 1), ("vb", 1)]
        # videos.season_id references seasons.season_id.
        with pytest.raises(duckdb.ConstraintException):
            db.execute("INSERT INTO videos (video_id, source, season_id) VALUES ('vc', 'youtube', 2)")
        assert migrate_release_to_v6(db, season) is False
    archive = write_export_bundle(path, tmp_path / "out.zip")
    with zipfile.ZipFile(archive) as bundle:
        names = bundle.namelist()
        report = bundle.read("JP/20250101/report.html").decode()
    assert "JP/20250101/season.duckdb" in names and "JP/20250101/skill_card_uses/youtube/va.parquet" in names
    assert "S9 · JP/20250101" in report
