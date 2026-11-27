from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import duckdb

from kronos_analyzer.thumbnail_analysis import (
    THUMBNAIL_ANALYSIS_ARTIFACT_VERSION,
    ThumbnailAnalysisArtifact,
    ThumbnailAnalysisSlot,
    ThumbnailAnalysisTeam,
    read_thumbnail_analysis_artifact,
    validate_thumbnail_analysis_artifact,
    write_thumbnail_analysis_artifact,
)
from kronos_analyzer.thumbnail_analysis_store import (
    attach_thumbnail_analysis,
    load_thumbnail_analysis,
    load_thumbnail_team_assignments,
    refresh_thumbnail_team_assignments,
)


def slot(index: int, state: str = "recognized", member: tuple[str, str] = ("Aru", "10000")) -> ThumbnailAnalysisSlot:
    return ThumbnailAnalysisSlot(
        slot_index=index, state=state, character_id=member[0] if state == "recognized" else None,
        student_id=member[1] if state == "recognized" else None,
        identity_resolution_status="resolved" if state == "recognized" else "not_applicable",
        identity_resolution_method="dev_name" if state == "recognized" else None,
        box=(index, 0, index + 1, 1) if state != "missing" else None,
        detection_index=index if state != "missing" else None, detection_strength="anchor" if state != "missing" else None,
        yolo_confidence=0.9 if state != "missing" else None, empty_probability=0.0 if state != "missing" else None,
        similarity=0.9 if state == "recognized" else None, similarity_margin=0.4 if state == "recognized" else None,
        accepted=state in {"recognized", "empty"}, rejection_reason="no_aligned_detection" if state == "missing" else None,
        star_state=None, star_color=None, star_value=None, star_confidence=None, star_margin=None,
        top_matches=(), star_predictions=(),
    )


# Two disjoint real rosters: (portrait label, SchaleDB id, JP display name).
ROSTERS = (
    (("Aru", "10000", "アル"), ("Mutsuki", "13006", "ムツキ"), ("Kayoko", "13005", "カヨコ"),
     ("Haruka", "16000", "ハルカ"), ("Hina", "10004", "ヒナ"), ("Iori", "10006", "イオリ")),
    (("Shiroko", "10010", "シロコ"), ("Hoshino", "10005", "ホシノ"), ("Nonomi", "13004", "ノノミ"),
     ("Serika", "13008", "セリカ"), ("Ayane", "23005", "アヤネ"), ("Ako", "20008", "アコ")),
)


def artifact(*, team_count: int = 1, partial: bool = False) -> ThumbnailAnalysisArtifact:
    teams = []
    for index in range(team_count):
        slots = tuple(slot(slot_index, "missing" if partial and slot_index == 2 else "recognized",
                           ROSTERS[index][slot_index][:2]) for slot_index in range(6))
        teams.append(ThumbnailAnalysisTeam(index, 0, index, (0.0, 0.0, 6.0, 1.0), "partial" if partial else "complete", slots))
    return ThumbnailAnalysisArtifact(
        THUMBNAIL_ANALYSIS_ARTIFACT_VERSION, "analysis-1", "video", "thumbnail.jpg", "hash", 100, 50,
        "2026-08-26T00:00:00+00:00", "completed", {}, {}, tuple(teams),
    )


def create_l1(database: Path, segments: list[tuple[int, int, int, int]], cards: dict[int, int] | None = None,
              select: dict[int, int] | None = None) -> None:
    """Minimal L1 artifact: segments, plus skill cards / formation screens naming a roster.

    ``cards`` maps a frame index to the roster whose six cards appear on it;
    ``select`` maps a frame index to the roster read off the formation screen.
    """
    connection = duckdb.connect(str(database))
    try:
        connection.execute(
            "CREATE TABLE raid_team_segments (attempt_index INTEGER, team_index INTEGER, started_frame_index BIGINT, "
            "ended_frame_index BIGINT, started_video_time_ms BIGINT, ended_video_time_ms BIGINT, result_outcome VARCHAR, "
            "transition_kind VARCHAR, roster_json VARCHAR)")
        connection.execute("CREATE TABLE frame_events (frame_index BIGINT, video_time_ms BIGINT, scene VARCHAR, scene_payload_json VARCHAR)")
        connection.execute("CREATE TABLE skill_detections (frame_index BIGINT, character_id VARCHAR, empty_flag BOOLEAN, "
                           "similarity DOUBLE, similarity_margin DOUBLE)")
        insert_segments(connection, segments)
        for frame, roster in (cards or {}).items():
            connection.executemany("INSERT INTO skill_detections VALUES (?, ?, false, 0.9, 0.3)",
                                   [[frame, f"Skill_Portrait_{member[0]}"] for member in ROSTERS[roster]])
        for frame, roster in (select or {}).items():
            payload = {"students": [{"slot_index": index + 1, "raw_name": member[2], "name": member[2]}
                                    for index, member in enumerate(ROSTERS[roster])]}
            connection.execute("INSERT INTO frame_events VALUES (?, ?, 'character_select', ?)",
                               [frame, frame * 100, json.dumps(payload, ensure_ascii=False)])
    finally:
        connection.close()


def insert_segments(connection: duckdb.DuckDBPyConnection, segments: list[tuple[int, int, int, int]]) -> None:
    if segments:
        connection.executemany("INSERT INTO raid_team_segments VALUES (?, ?, ?, ?, 0, 0, NULL, NULL, NULL)",
                               [list(segment) for segment in segments])


class ThumbnailAnalysisArtifactTests(unittest.TestCase):
    def test_round_trip_preserves_empty_and_missing_slots(self) -> None:
        values = list(artifact(partial=True).teams[0].slots)
        values[1] = slot(1, "empty")
        value = artifact(partial=True)
        value = ThumbnailAnalysisArtifact(
            value.artifact_version, value.analysis_id, value.video_id, value.source_image_path, value.source_image_sha256,
            value.image_width, value.image_height, value.created_at, value.analysis_status, value.analyzer_config,
            value.model_provenance, (ThumbnailAnalysisTeam(0, 0, 0, (0, 0, 6, 1), "partial", tuple(values)),),
        )
        with TemporaryDirectory() as directory:
            path = write_thumbnail_analysis_artifact(Path(directory) / "artifact.json", value)
            loaded = read_thumbnail_analysis_artifact(path)
        self.assertEqual([item.state for item in loaded.teams[0].slots], ["recognized", "empty", "missing", "recognized", "recognized", "recognized"])
        self.assertIsNone(loaded.teams[0].slots[1].student_id)
        self.assertIsNone(loaded.teams[0].slots[2].box)

    def test_empty_cannot_name_a_student(self) -> None:
        values = list(artifact().teams[0].slots)
        values[0] = replace(slot(0, "empty"), character_id="Aru", student_id="10000")
        bad = artifact()
        bad = ThumbnailAnalysisArtifact(bad.artifact_version, bad.analysis_id, bad.video_id, bad.source_image_path,
                                        bad.source_image_sha256, bad.image_width, bad.image_height, bad.created_at,
                                        bad.analysis_status, bad.analyzer_config, bad.model_provenance,
                                        (ThumbnailAnalysisTeam(0, 0, 0, (0, 0, 6, 1), "complete", tuple(values)),))
        with self.assertRaises(ValueError, msg="empty slots must not name a character or student"):
            validate_thumbnail_analysis_artifact(bad)

    def test_completed_analysis_cannot_claim_zero_teams(self) -> None:
        value = artifact()
        bad = replace(value, teams=())
        with self.assertRaises(ValueError):
            validate_thumbnail_analysis_artifact(bad)

    def test_unresolved_identity_keeps_raw_slot_but_makes_team_partial(self) -> None:
        values = list(artifact().teams[0].slots)
        values[4] = replace(values[4], student_id=None, identity_resolution_status="unresolved", identity_resolution_method=None)
        value = artifact()
        partial = replace(value, teams=(replace(value.teams[0], status="partial", slots=tuple(values)),))
        validate_thumbnail_analysis_artifact(partial)


class ThumbnailAnalysisStoreTests(unittest.TestCase):
    def test_roster_overlap_assignment_ignores_thumbnail_order(self) -> None:
        with TemporaryDirectory() as directory:
            database = Path(directory) / "video.analysis.duckdb"
            # Gameplay fields roster 1 first; the thumbnail lists roster 0 first.
            create_l1(database, [(1, 0, 10, 20), (1, 1, 30, 40)], cards={12: 1, 35: 0})
            result = attach_thumbnail_analysis(database, artifact(team_count=2))
            self.assertEqual(result["status"], "roster_overlap_complete")
            assigned = load_thumbnail_team_assignments(database)
            self.assertEqual({key: team.team_index for key, team in assigned.items()}, {(1, 0): 1, (1, 1): 0})
            summary = load_thumbnail_analysis(database)
            self.assertEqual(summary.association["method"], "roster_overlap")
            self.assertEqual([(segment["overlap"], segment["margin"]) for segment in summary.association["segments"]],
                             [(6, 6), (6, 6)])
            # Listed first, played second: L1 flags the layout for review.
            self.assertTrue(summary.association["order_mismatch"])
            self.assertTrue(result["order_mismatch"])
            connection = duckdb.connect(str(database), read_only=True)
            try:
                self.assertEqual({row[0] for row in connection.execute(
                    "SELECT method FROM thumbnail_team_segment_assignment").fetchall()}, {"roster_overlap"})
            finally:
                connection.close()

    def test_character_select_alone_is_roster_evidence(self) -> None:
        with TemporaryDirectory() as directory:
            database = Path(directory) / "video.analysis.duckdb"
            create_l1(database, [(1, 0, 10, 20), (1, 1, 30, 40)], select={2: 1, 3: 1, 25: 0, 26: 0})
            result = attach_thumbnail_analysis(database, artifact(team_count=2))
            self.assertEqual(result["status"], "roster_overlap_complete")
            self.assertEqual({key: team.team_index for key, team in load_thumbnail_team_assignments(database).items()},
                             {(1, 0): 1, (1, 1): 0})

    def test_count_mismatch_assigns_what_rosters_support(self) -> None:
        with TemporaryDirectory() as directory:
            database = Path(directory) / "video.analysis.duckdb"
            create_l1(database, [(1, 0, 10, 20)], cards={15: 1})
            result = attach_thumbnail_analysis(database, artifact(team_count=2))
            self.assertEqual((result["status"], result["assigned_team_count"]), ("roster_overlap_partial", 1))
            self.assertEqual({key: team.team_index for key, team in load_thumbnail_team_assignments(database).items()},
                             {(1, 0): 1})
            self.assertEqual([team["reason"] for team in load_thumbnail_analysis(database).association["teams"]],
                             ["unmatched", "assigned"])

    def test_restarted_team_covers_both_segments(self) -> None:
        with TemporaryDirectory() as directory:
            database = Path(directory) / "video.analysis.duckdb"
            create_l1(database, [(1, 0, 10, 20), (2, 0, 30, 40), (2, 1, 50, 60)], cards={15: 0, 35: 0, 55: 1})
            result = attach_thumbnail_analysis(database, artifact(team_count=2))
            self.assertEqual((result["status"], result["assigned_segment_count"]), ("roster_overlap_complete", 3))
            self.assertEqual({key: team.team_index for key, team in load_thumbnail_team_assignments(database).items()},
                             {(1, 0): 0, (2, 0): 0, (2, 1): 1})
            self.assertFalse(result["order_mismatch"])

    def test_formation_screen_counts_only_for_the_next_segment(self) -> None:
        with TemporaryDirectory() as directory:
            database = Path(directory) / "video.analysis.duckdb"
            # The second team's formation was never captured. Its segment must
            # not inherit roster 0's formation, or roster 0 would tie it.
            create_l1(database, [(1, 0, 10, 20), (1, 1, 30, 40)], cards={35: 1}, select={2: 0, 3: 0})
            attach_thumbnail_analysis(database, artifact(team_count=2))
            self.assertEqual({key: team.team_index for key, team in load_thumbnail_team_assignments(database).items()},
                             {(1, 0): 0, (1, 1): 1})

    def test_old_team_keyed_assignment_table_is_migrated(self) -> None:
        with TemporaryDirectory() as directory:
            database = Path(directory) / "video.analysis.duckdb"
            create_l1(database, [(1, 0, 10, 20), (2, 0, 30, 40)], cards={15: 0, 35: 0})
            connection = duckdb.connect(str(database))
            connection.execute(
                "CREATE TABLE thumbnail_team_segment_assignment (analysis_id VARCHAR NOT NULL, team_index INTEGER NOT NULL, "
                "attempt_index INTEGER NOT NULL, team_index_in_attempt INTEGER NOT NULL, method VARCHAR NOT NULL, "
                "PRIMARY KEY (analysis_id, team_index))")
            connection.execute("INSERT INTO thumbnail_team_segment_assignment VALUES ('old', 0, 1, 0, 'ordinal_exact_team_count')")
            connection.close()
            attach_thumbnail_analysis(database, artifact())
            connection = duckdb.connect(str(database), read_only=True)
            try:
                self.assertEqual(connection.execute(
                    "SELECT analysis_id, team_index, attempt_index FROM thumbnail_team_segment_assignment "
                    "ORDER BY analysis_id, attempt_index").fetchall(),
                    [("analysis-1", 0, 1), ("analysis-1", 0, 2), ("old", 0, 1)])
            finally:
                connection.close()

    def test_segment_without_roster_evidence_abstains(self) -> None:
        with TemporaryDirectory() as directory:
            database = Path(directory) / "video.analysis.duckdb"
            create_l1(database, [(1, 0, 10, 20)])
            result = attach_thumbnail_analysis(database, artifact())
            self.assertEqual(result["status"], "roster_overlap_none")
            self.assertEqual(load_thumbnail_team_assignments(database), {})
            association = load_thumbnail_analysis(database).association
            self.assertEqual(association["segments"][0]["reason"], "no_roster_evidence")

    def test_no_reconstructable_team_is_recorded_without_inventing_slots(self) -> None:
        with TemporaryDirectory() as directory:
            database = Path(directory) / "video.analysis.duckdb"
            create_l1(database, [])
            original = artifact()
            no_team = ThumbnailAnalysisArtifact(
                original.artifact_version, original.analysis_id, original.video_id, original.source_image_path,
                original.source_image_sha256, original.image_width, original.image_height, original.created_at,
                "no_reconstructable_team", original.analyzer_config, original.model_provenance, (),
            )
            result = attach_thumbnail_analysis(database, no_team)
            self.assertEqual(result["status"], "no_reconstructable_team")
            self.assertEqual(load_thumbnail_team_assignments(database), {})

    def test_second_analysis_keeps_prior_raw_rows_but_becomes_current(self) -> None:
        with TemporaryDirectory() as directory:
            database = Path(directory) / "video.analysis.duckdb"
            create_l1(database, [(1, 0, 10, 20)], cards={15: 0})
            first = artifact()
            second = replace(first, analysis_id="analysis-2", created_at="2026-08-27T00:00:00+00:00")
            attach_thumbnail_analysis(database, first)
            attach_thumbnail_analysis(database, second)
            connection = duckdb.connect(str(database), read_only=True)
            try:
                self.assertEqual(connection.execute("SELECT count(*) FROM thumbnail_analysis").fetchone()[0], 2)
                self.assertEqual(connection.execute("SELECT count(*) FROM thumbnail_teams WHERE analysis_id = 'analysis-1'").fetchone()[0], 1)
                self.assertEqual(connection.execute("SELECT count(*) FROM thumbnail_team_slots WHERE analysis_id = 'analysis-1'").fetchone()[0], 6)
                self.assertEqual(connection.execute("SELECT analysis_id FROM thumbnail_analysis WHERE is_current").fetchone()[0], "analysis-2")
            finally:
                connection.close()

    def test_assignment_refresh_follows_segment_replacement_without_touching_raw_rows(self) -> None:
        with TemporaryDirectory() as directory:
            database = Path(directory) / "video.analysis.duckdb"
            create_l1(database, [(1, 0, 10, 20)], cards={15: 0})
            attach_thumbnail_analysis(database, artifact())
            connection = duckdb.connect(str(database))
            try:
                self.assertEqual(connection.execute("SELECT count(*) FROM thumbnail_team_segment_assignment").fetchone()[0], 1)
                raw_counts = connection.execute("SELECT (SELECT count(*) FROM thumbnail_teams), (SELECT count(*) FROM thumbnail_team_slots)").fetchone()
                # Re-segmentation moved the cards into the second team's span.
                connection.execute("DELETE FROM raid_team_segments")
                insert_segments(connection, [(1, 0, 0, 9), (1, 1, 10, 40)])
                outcome = refresh_thumbnail_team_assignments(connection)
                self.assertEqual(outcome["status"], "roster_overlap_partial")
                self.assertEqual(connection.execute(
                    "SELECT attempt_index, team_index_in_attempt FROM thumbnail_team_segment_assignment").fetchall(), [(1, 1)])
                self.assertEqual(connection.execute("SELECT (SELECT count(*) FROM thumbnail_teams), (SELECT count(*) FROM thumbnail_team_slots)").fetchone(), raw_counts)
                connection.execute("DELETE FROM raid_team_segments")
                insert_segments(connection, [(1, 0, 100, 200)])
                outcome = refresh_thumbnail_team_assignments(connection)
                self.assertEqual(outcome["status"], "roster_overlap_none")
                self.assertEqual(connection.execute("SELECT count(*) FROM thumbnail_team_segment_assignment").fetchone()[0], 0)
            finally:
                connection.close()


if __name__ == "__main__":
    unittest.main()
