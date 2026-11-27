from dataclasses import replace
import json
from types import SimpleNamespace

import duckdb
import numpy as np

from kronos_analyzer.roster_review.join import PortraitResolution, StudentJoin
from kronos_analyzer.roster_skill_recognition import reconcile_roster_skills
from test_skill_replacement_cutoffs import observation


def make_join():
    portraits = {card: PortraitResolution(sid, "test")
                 for card, sid in [("A", "1"), ("A_copy", "1"), ("D", "2"), ("Off", "9")]}
    return StudentJoin({}, portraits, {}, {}, {})


def artifact(tmp_path, rows):
    path = tmp_path / "analysis.duckdb"
    with duckdb.connect(str(path)) as db:
        db.execute("CREATE TABLE analysis_run (skill_model_sha256 VARCHAR, canonical_source_sha256 VARCHAR)")
        db.execute("INSERT INTO analysis_run VALUES ('model', 'source')")
        db.execute("CREATE TABLE skill_detections (frame_index INTEGER, detection_index INTEGER, top_matches_json VARCHAR, embedding FLOAT[])")
        for frame, matches, embedding in rows:
            db.execute("INSERT INTO skill_detections VALUES (?, 0, ?, ?)",
                       [frame, json.dumps(matches), embedding])
    return path


def match(card, score):
    return dict(skill_card_id=card, character_id=card, similarity=score)


def only_card(index, card="Off"):
    row = observation(index, 120000, card)
    return replace(row, raid=replace(row.raid, skills=row.raid.skills[:1]))


def test_top_matches_restricted_per_team_and_raw_evidence_unchanged(tmp_path):
    matches = [match("Off", .99), match("A", .8), match("D", .7)]
    path = artifact(tmp_path, [(0, matches, None), (12, matches, None)])
    raw = [only_card(0), only_card(1)]
    result, unresolved = reconcile_roster_skills(path, raw, {(0, 0): ("1",), (12, 12): ("2",)}, make_join())
    assert [row.raid.skills[0].skill_card_id for row in result] == ["A", "D"]
    assert not unresolved
    assert raw[0].raid.skills[0].skill_card_id == "Off"
    with duckdb.connect(str(path), read_only=True) as db:
        assert json.loads(db.execute("SELECT top_matches_json FROM skill_detections LIMIT 1").fetchone()[0])[0]["skill_card_id"] == "Off"


def test_no_supported_roster_match_is_unresolved_not_off_team(tmp_path):
    path = artifact(tmp_path, [(0, [match("Off", .99)], None)])
    result, unresolved = reconcile_roster_skills(path, [only_card(0)], {(0, 0): ("1",)}, make_join())
    assert result[0].raid.skills[0].skill_card_id is None
    assert unresolved == ((0, 0),)


def test_legacy_global_winner_retained_only_when_in_roster(tmp_path):
    path = artifact(tmp_path, [])
    with duckdb.connect(str(path)) as db:
        db.execute("ALTER TABLE skill_detections DROP COLUMN top_matches_json")
        db.execute("ALTER TABLE skill_detections DROP COLUMN embedding")
    result, unresolved = reconcile_roster_skills(path, [only_card(0, "A")], {(0, 0): ("1",)}, make_join())
    assert result[0].raid.skills[0].skill_card_id == "A"
    assert not unresolved


def test_same_student_card_variants_remain_distinct_and_ties_unresolved(tmp_path):
    path = artifact(tmp_path, [(0, [match("A", .8), match("A_copy", .9)], None),
                               (12, [match("A", .9), match("A_copy", .9)], None)])
    result, unresolved = reconcile_roster_skills(path, [only_card(0), only_card(1)], {(0, 12): ("1",)}, make_join())
    assert result[0].raid.skills[0].skill_card_id == "A_copy"
    assert result[1].raid.skills[0].skill_card_id is None
    assert unresolved == ((12, 0),)


def test_full_embedding_rematch_when_roster_absent_from_top_k(tmp_path, monkeypatch):
    from kronos_analyzer import canonical_embedding_cache

    cache = tmp_path / "skill_embeddings.duckdb"
    cache.touch()
    off = dict(match("Off", .99), canonical_shard_path=str(tmp_path / "canonical.tar"))
    path = artifact(tmp_path, [(0, [off], [1., 0.])])
    index = SimpleNamespace(
        metadata=SimpleNamespace(embedding_dim=2, canonical_source_sha256="source"),
        records=[SimpleNamespace(skill_card_id="Off", character_id="Off"),
                 SimpleNamespace(skill_card_id="A", character_id="A"),
                 SimpleNamespace(skill_card_id="A_copy", character_id="A_copy")],
        embeddings=np.array([[1., 0.], [.8, .6], [0., 1.]], dtype=np.float32),
    )
    calls = []
    def load(candidate, **kwargs):
        calls.append((candidate, kwargs))
        return index
    monkeypatch.setattr(canonical_embedding_cache, "load_canonical_embedding_cache", load)
    result, unresolved = reconcile_roster_skills(path, [only_card(0)], {(0, 0): ("1",)}, make_join())
    assert result[0].raid.skills[0].skill_card_id == "A"
    assert not unresolved
    assert calls == [(cache, {"expected_model_sha256": "model", "expected_model_kind": "skill"})]
    index.metadata.canonical_source_sha256 = "different"
    result, unresolved = reconcile_roster_skills(path, [only_card(0)], {(0, 0): ("1",)}, make_join())
    assert result[0].raid.skills[0].skill_card_id is None
    assert unresolved


def test_unreviewed_and_empty_cards_are_unchanged(tmp_path):
    path = artifact(tmp_path, [])
    unreviewed = only_card(1)
    empty = only_card(0)
    empty = replace(empty, raid=replace(empty.raid, skills=[replace(
        empty.raid.skills[0], empty_flag=True, empty_probability=1.,
        native_state="empty", state_probabilities=(0., 0., 0., 0., 1.),
    )]))
    result, unresolved = reconcile_roster_skills(path, [empty, unreviewed], {(0, 0): ("1",)}, make_join())
    assert result == (empty, unreviewed)
    assert not unresolved


def test_roster_reranking_drives_use_identity(tmp_path):
    from kronos_analyzer.skill_card_use_inference import SkillCardUseInferenceConfig, _infer_team

    raw = [observation(i, 120000 - i * 200, "Off", raised=i in (1, 2)) for i in range(4)]
    path = artifact(tmp_path, [(row.frame_index, [match("Off", .99), match("A" if i < 3 else "D", .8)], None)
                               for i, row in enumerate(raw)])
    corrected, _ = reconcile_roster_skills(path, raw, {(0, 36): ("1", "2")}, make_join())
    uses = _infer_team(list(corrected), 1, 1, SkillCardUseInferenceConfig(identity_min_observations=1))
    assert len(uses) == 1
    assert uses[0].skill_card_id == "A"
    assert uses[0].raised_evidence
    assert raw[-1].raid.skills[0].skill_card_id == "Off"
