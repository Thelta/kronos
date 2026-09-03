from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path

import pytest

from kronos_analyzer.description_parser import extract
from kronos_analyzer.description_parser.config import ParserConfig
from kronos_analyzer.description_parser.discovery import read_discovery_videos
from kronos_analyzer.description_parser.runner import BatchSummary, parse_descriptions
from kronos_analyzer.description_parser.students import ensure_student_catalogs, load_student_data
from kronos_analyzer.cli import build_parser


def _discovery_db(path: Path, *, description: str = "team") -> None:
    with sqlite3.connect(path) as connection:
        connection.executescript("""
        CREATE TABLE videos (video_id TEXT PRIMARY KEY, title TEXT NOT NULL, description TEXT NOT NULL, published_at TEXT NOT NULL);
        CREATE TABLE discovery_runs (id INTEGER PRIMARY KEY, raid_season TEXT NOT NULL, raid_label TEXT);
        CREATE TABLE discoveries (run_id INTEGER NOT NULL, video_id TEXT NOT NULL);
        """)
        connection.execute("INSERT INTO discovery_runs VALUES (1, 'S087', 'Binah')")
        connection.execute("INSERT INTO discovery_runs VALUES (2, 'S87', 'Binah')")
        connection.execute("INSERT INTO videos VALUES ('abc', '12,345,678 score', ?, '2026-01-02T00:00:00Z')", (description,))
        connection.executemany("INSERT INTO discoveries VALUES (?, 'abc')", [(1,), (2,)])


def _catalog(cache: Path) -> None:
    cache.mkdir()
    (cache / "students.en.min.json").write_text(json.dumps({"1": {"Name": "Hoshino (Swimsuit)", "SearchTags": ["shoshino"], "PathName": "HoshinoSwimsuit", "DevName": "Hoshino_Swimsuit", "SquadType": "Main"}}), encoding="utf-8")
    (cache / "students.jp.min.json").write_text(json.dumps({"1": {"Name": "ホシノ（水着）", "SearchTags": ["水おじ"], "PathName": "ホシノ水着", "DevName": "HoshinoSwimsuit", "SquadType": "Main"}}), encoding="utf-8")


def _add_video(db: Path, video_id: str, description: str, *, season: str = "S87", title: str = "01,000,000 score") -> None:
    with sqlite3.connect(db) as connection:
        run_id = int(connection.execute("SELECT COALESCE(MAX(id), 0) + 1 FROM discovery_runs").fetchone()[0])
        connection.execute("INSERT INTO discovery_runs VALUES (?, ?, 'Binah')", (run_id, season))
        connection.execute("INSERT INTO videos VALUES (?, ?, ?, '2026-01-03T00:00:00Z')", (video_id, title, description))
        connection.execute("INSERT INTO discoveries VALUES (?, ?)", (run_id, video_id))


def test_discovery_adapter_is_read_only_and_orders_by_score(tmp_path: Path) -> None:
    db = tmp_path / "discovery.sqlite3"
    _discovery_db(db)
    before = hashlib.sha256(db.read_bytes()).hexdigest()
    videos = read_discovery_videos(db, raid_season="s087")
    assert [(video.video_id, video.title_score, video.label) for video in videos] == [("abc", 12345678, "Binah")]
    assert hashlib.sha256(db.read_bytes()).hexdigest() == before


def test_discovery_schema_filtering_and_limit(tmp_path: Path) -> None:
    db = tmp_path / "discovery.sqlite3"
    _discovery_db(db)
    _add_video(db, "other", "other", season="S88", title="99,999,999 score")
    _add_video(db, "lower", "lower", title="01,000,000 score")
    assert [item.video_id for item in read_discovery_videos(db, raid_season="S87", video_ids=("lower", "abc"), limit=1)] == ["abc"]
    invalid = tmp_path / "invalid.sqlite3"
    sqlite3.connect(invalid).close()
    with pytest.raises(ValueError, match="required schema"):
        read_discovery_videos(invalid, raid_season="S87")
    with sqlite3.connect(db) as connection:
        connection.execute("INSERT INTO videos VALUES ('unsafe/id', '99,999,999 score', 'bad', '2026-01-01T00:00:00Z')")
        connection.execute("INSERT INTO discoveries VALUES (2, 'unsafe/id')")
    assert "unsafe/id" not in [item.video_id for item in read_discovery_videos(db, raid_season="S87")]
    with pytest.raises(ValueError, match="ASCII"):
        read_discovery_videos(db, raid_season="S87", video_ids=("unsafe/id",))


def test_bilingual_catalog_joins_by_id_and_refresh_falls_back(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cache = tmp_path / "cache"
    _catalog(cache)
    data = load_student_data(*(ensure_student_catalogs(cache)))
    assert data.alias_index
    assert data.sid_by_name["Hoshino (Swimsuit)"] == "1"
    assert data.jp_name_by_name["Hoshino (Swimsuit)"] == "ホシノ（水着）"
    import httpx
    monkeypatch.setattr(httpx, "get", lambda *args, **kwargs: (_ for _ in ()).throw(httpx.ConnectError("offline")))
    assert ensure_student_catalogs(cache, refresh=True)[0].is_file()


def test_catalog_refresh_replaces_pair_and_cleans_temps(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cache = tmp_path / "cache"
    _catalog(cache)
    import httpx

    class Response:
        def __init__(self, payload: dict[str, object]) -> None:
            self.content = json.dumps(payload).encode()
            self._payload = payload
        def raise_for_status(self) -> None: pass
        def json(self) -> dict[str, object]: return self._payload

    responses = iter((Response({"2": {"Name": "Mika"}}), Response({"2": {"Name": "ミカ"}})))
    monkeypatch.setattr(httpx, "get", lambda *args, **kwargs: next(responses))
    en, jp = ensure_student_catalogs(cache, refresh=True)
    assert json.loads(en.read_text(encoding="utf-8"))["2"]["Name"] == "Mika"
    assert json.loads(jp.read_text(encoding="utf-8"))["2"]["Name"] == "ミカ"
    assert not list(cache.glob("*.tmp*"))


def test_empty_description_persists_without_model_and_resumes(tmp_path: Path) -> None:
    db, cache, output = tmp_path / "source.sqlite3", tmp_path / "cache", tmp_path / "out.sqlite3"
    _discovery_db(db, description="")
    _catalog(cache)
    first = parse_descriptions(raid_season="S87", discovery_db=db, output=output, student_cache=cache, refresh_students=False, config=ParserConfig())
    second = parse_descriptions(raid_season="S87", discovery_db=db, output=output, student_cache=cache, refresh_students=False, config=ParserConfig())
    assert (first.completed, first.failed, second.skipped) == (1, 0, 1)
    with sqlite3.connect(output) as connection:
        assert connection.execute("SELECT parse_status, request_count FROM description_parses").fetchone() == ("not_present", 0)


def test_persists_normalized_result_and_force_reparses(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db, cache, output = tmp_path / "source.sqlite3", tmp_path / "cache", tmp_path / "out.sqlite3"
    _discovery_db(db)
    _catalog(cache)

    def fake_parse(*args, **kwargs):
        member = extract.TeamMember("1", "Hoshino (Swimsuit)", 1, 90, 5, 3, (10, 10, 10), None, None, "MMMM", raw_line="Hoshino")
        return extract.TeamCompositionParseResult("present", [extract.TeamComposition(1, "1 team", [member])]), {"request_count": 1}

    monkeypatch.setattr("kronos_analyzer.description_parser.runner.parse_team_compositions", fake_parse)
    first = parse_descriptions(raid_season="S87", discovery_db=db, output=output, student_cache=cache, refresh_students=False, config=ParserConfig())
    forced = parse_descriptions(raid_season="S87", discovery_db=db, output=output, student_cache=cache, refresh_students=False, config=ParserConfig(), force=True)
    assert (first.completed, forced.completed) == (1, 1)
    with sqlite3.connect(output) as connection:
        assert connection.execute("SELECT COUNT(*) FROM description_parses").fetchone()[0] == 2
        assert connection.execute("SELECT student_id, student_en_name, student_jp_name, equipment_levels_json FROM description_team_members LIMIT 1").fetchone() == ("1", "Hoshino (Swimsuit)", "ホシノ（水着）", "[10,10,10]")


def test_failure_is_isolated_retried_and_marks_partial_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db, cache, output = tmp_path / "source.sqlite3", tmp_path / "cache", tmp_path / "out.sqlite3"
    _discovery_db(db, description="good")
    _add_video(db, "bad", "bad")
    _catalog(cache)
    def parse_once(text, *args, **kwargs):
        if text == "bad":
            raise RuntimeError("model unavailable")
        return extract.TeamCompositionParseResult("not_present", []), {"request_count": 0}
    monkeypatch.setattr("kronos_analyzer.description_parser.runner.parse_team_compositions", parse_once)
    first = parse_descriptions(raid_season="S87", discovery_db=db, output=output, student_cache=cache, refresh_students=False, config=ParserConfig())
    monkeypatch.setattr("kronos_analyzer.description_parser.runner.parse_team_compositions", lambda *args, **kwargs: (extract.TeamCompositionParseResult("not_present", []), {"request_count": 0}))
    second = parse_descriptions(raid_season="S87", discovery_db=db, output=output, student_cache=cache, refresh_students=False, config=ParserConfig())
    assert (first.completed, first.failed, second.completed, second.skipped) == (1, 1, 1, 1)
    with sqlite3.connect(output) as connection:
        assert connection.execute("SELECT status FROM description_parser_runs WHERE id=?", (first.run_id,)).fetchone()[0] == "partial_failure"
        assert connection.execute("SELECT COUNT(*) FROM description_run_items WHERE run_id=?", (first.run_id,)).fetchone()[0] == 2


def test_fingerprint_tracks_description_model_and_catalog(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db, cache, output = tmp_path / "source.sqlite3", tmp_path / "cache", tmp_path / "out.sqlite3"
    _discovery_db(db)
    _catalog(cache)
    monkeypatch.setattr("kronos_analyzer.description_parser.runner.parse_team_compositions", lambda *args, **kwargs: (extract.TeamCompositionParseResult("not_present", []), {"request_count": 0}))
    common = dict(raid_season="S87", discovery_db=db, output=output, student_cache=cache, refresh_students=False)
    parse_descriptions(config=ParserConfig(), **common)
    with sqlite3.connect(db) as connection:
        connection.execute("UPDATE videos SET description='changed'")
    parse_descriptions(config=ParserConfig(), **common)
    parse_descriptions(config=ParserConfig(max_tokens=999), **common)
    en = cache / "students.en.min.json"
    en.write_text(en.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    parse_descriptions(config=ParserConfig(max_tokens=999), **common)
    with sqlite3.connect(output) as connection:
        assert connection.execute("SELECT COUNT(*) FROM description_parses").fetchone()[0] == 4


def test_cli_defaults_keep_reasoning_disabled() -> None:
    args = build_parser().parse_args(["parse-youtube-descriptions", "--raid-season", "s87"])
    assert args.include_thoughts is False
    assert args.output is None


def test_cli_forwards_configuration_and_prints_machine_summary(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    captured: dict[str, object] = {}
    def fake_parse_descriptions(**kwargs):
        captured.update(kwargs)
        return BatchSummary(output=kwargs["output"], run_id=42, selected=3, completed=1, skipped=1, failed=1)
    monkeypatch.setattr("kronos_analyzer.description_parser.runner.parse_descriptions", fake_parse_descriptions)
    from kronos_analyzer.cli import main
    assert main([
        "parse-youtube-descriptions", "--raid-season", "s087", "--db-path", "source.sqlite3",
        "--student-cache", "student-cache", "--limit", "2", "--video-id", "abc_1", "--video-id", "def-2",
        "--force", "--refresh-students", "--model", "test-model", "--base-url", "https://example.test/v1",
        "--seed", "9", "--max-tokens", "123", "--temperature", "0.2", "--top-p", "0.7",
        "--model-retries", "4", "--retry-delay", "0.5", "--request-timeout", "7", "--request-log",
        "--prompt-output-dir", "debug", "--include-thoughts", "--thinking-budget", "55", "--thinking-level", "high",
    ]) == 0
    assert captured["raid_season"] == "S87"
    assert captured["output"] == Path("outputs/youtube-descriptions/S87.sqlite3")
    assert captured["discovery_db"] == Path("source.sqlite3")
    assert captured["student_cache"] == Path("student-cache")
    assert captured["limit"] == 2 and captured["video_ids"] == ("abc_1", "def-2")
    assert captured["force"] is True and captured["refresh_students"] is True
    config = captured["config"]
    assert isinstance(config, ParserConfig)
    assert (config.model_alias, config.model_retries, config.retry_delay_seconds, config.request_timeout_seconds) == ("test-model", 4, 0.5, 7.0)
    assert (config.include_thoughts, config.thinking_budget, config.thinking_level, config.prompt_output_dir) == (True, 55, "high", Path("debug"))
    assert json.loads(capsys.readouterr().out) == {"output": "outputs\\youtube-descriptions\\S87.sqlite3", "run_id": 42, "selected": 3, "completed": 1, "skipped": 1, "failed": 1}
