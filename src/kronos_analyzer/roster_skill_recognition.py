"""Re-rank saved card evidence against reviewed team membership, without models."""

from __future__ import annotations

from dataclasses import replace
import json
import math
from pathlib import Path

from .roster_review.join import StudentJoin


def _roster_match(matches, roster, join: StudentJoin):
    by_card = {}
    for match in matches:
        card = match.get("skill_card_id")
        if not isinstance(card, str):
            continue
        student = join.sid_for_portrait(card)
        score = match.get("similarity")
        if student is None or student.sid not in roster:
            continue
        if not isinstance(score, (int, float)) or not math.isfinite(score):
            continue
        if card not in by_card or score > by_card[card][0]:
            by_card[card] = (score, match)
    ranked = sorted(by_card.values(), key=lambda item: item[0], reverse=True)
    if not ranked or (len(ranked) > 1 and ranked[0][0] == ranked[1][0]):
        return None
    return ranked[0][1]


def _embedding_matches(embedding, index, roster, join):
    import numpy as np

    indices = [i for i, record in enumerate(index.records)
               if record.skill_card_id and (student := join.sid_for_portrait(record.skill_card_id))
               and student.sid in roster]
    query = np.asarray(embedding, dtype=np.float32)
    if (query.shape != (index.metadata.embedding_dim,) or not np.isfinite(query).all()
            or float(np.linalg.norm(query)) <= 0 or not indices):
        return []
    scores = index.embeddings[indices] @ (query / np.linalg.norm(query))
    return [dict(skill_card_id=index.records[i].skill_card_id,
                 character_id=index.records[i].character_id, similarity=float(score))
            for i, score in zip(indices, scores)]


def reconcile_roster_skills(path, observations, reviewed_rosters, join: StudentJoin,
                           *, canonical_cache_path=None):
    """Return copied observations plus diagnostics; never rewrite raw evidence.

    An in-roster winner in saved global top-k is also the roster's best match.
    When top-k misses the roster, use saved embeddings and a compatible cache.
    Legacy evidence without either source can retain only an in-roster label.
    """
    import duckdb

    with duckdb.connect(str(path), read_only=True) as db:
        columns = {row[0] for row in db.execute("DESCRIBE skill_detections").fetchall()}
        top = "top_matches_json" if "top_matches_json" in columns else "NULL"
        emb = "embedding" if "embedding" in columns else "NULL"
        # Read only detections belonging to reviewed segments.
        saved = {}
        cache_paths = set()
        if canonical_cache_path is not None:
            cache_paths.add(Path(canonical_cache_path))
        for start, end in reviewed_rosters:
            for frame, detection, payload, embedding in db.execute(
                f"SELECT frame_index, detection_index, {top}, {emb} FROM skill_detections "
                "WHERE frame_index BETWEEN ? AND ?", [start, end],
            ).fetchall():
                matches = json.loads(payload) if payload else []
                if not isinstance(matches, list):
                    matches = []
                matches = [item for item in matches if isinstance(item, dict)]
                saved[(frame, detection)] = (matches, embedding)
                for match in matches:
                    shard = match.get("canonical_shard_path")
                    if isinstance(shard, str) and shard:
                        cache_paths.add(Path(shard).parent / "skill_embeddings.duckdb")
        metadata = db.execute("SELECT * FROM analysis_run").fetchone()
        names = [item[0] for item in db.description]
        metadata = dict(zip(names, metadata))

    index = None
    attempted_cache = False
    diagnostics = []
    result = []
    for observation in observations:
        bounds = next((bounds for bounds in reviewed_rosters
                       if bounds[0] <= observation.frame_index <= bounds[1]), None)
        if bounds is None or observation.raid is None:
            result.append(observation)
            continue
        roster = set(reviewed_rosters[bounds])
        skills = []
        for skill in observation.raid.skills:
            if skill.empty_flag or skill.x_slot not in (0, 1, 2):
                skills.append(skill)
                continue
            matches, embedding = saved.get((observation.frame_index, skill.detection_index), ([], None))
            # Include the original global winner for legacy artifacts.
            matches = [*matches, dict(skill_card_id=skill.skill_card_id,
                                     character_id=skill.character_id, similarity=skill.similarity)]
            winner = _roster_match(matches, roster, join)
            if winner is None and embedding is not None:
                if not attempted_cache:
                    from .canonical_embedding_cache import load_canonical_embedding_cache
                    attempted_cache = True
                    for candidate in sorted(cache_paths):
                        if not candidate.is_file() or not metadata.get("skill_model_sha256"):
                            continue
                        try:
                            loaded = load_canonical_embedding_cache(
                                candidate, expected_model_sha256=metadata["skill_model_sha256"],
                                expected_model_kind="skill",
                            )
                        except ValueError:
                            continue
                        if loaded.metadata.canonical_source_sha256 != metadata.get("canonical_source_sha256"):
                            continue
                        index = loaded
                        break
                if index is not None:
                    winner = _roster_match(_embedding_matches(embedding, index, roster, join), roster, join)
            if winner is None:
                diagnostics.append((observation.frame_index, skill.detection_index))
                skills.append(replace(skill, skill_card_id=None, character_id=None,
                                      similarity=None, similarity_margin=None))
            else:
                # Global similarity margin is no longer meaningful within the roster.
                skills.append(replace(skill, skill_card_id=winner["skill_card_id"],
                                      character_id=winner.get("character_id"),
                                      similarity=winner["similarity"], similarity_margin=None))
        result.append(replace(observation, raid=replace(observation.raid, skills=skills)))
    return tuple(result), tuple(diagnostics)
