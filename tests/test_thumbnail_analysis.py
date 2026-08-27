from __future__ import annotations

from dataclasses import replace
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
    load_thumbnail_team_assignments,
    refresh_thumbnail_team_assignments,
)


def slot(index: int, state: str = "recognized") -> ThumbnailAnalysisSlot:
    return ThumbnailAnalysisSlot(
        slot_index=index, state=state, character_id="Aru" if state == "recognized" else None,
        student_id="10000" if state == "recognized" else None,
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


def artifact(*, team_count: int = 1, partial: bool = False) -> ThumbnailAnalysisArtifact:
    teams = []
    for index in range(team_count):
        slots = tuple(slot(slot_index, "missing" if partial and slot_index == 2 else "recognized") for slot_index in range(6))
        teams.append(ThumbnailAnalysisTeam(index, 0, index, (0.0, 0.0, 6.0, 1.0), "partial" if partial else "complete", slots))
    return ThumbnailAnalysisArtifact(
        THUMBNAIL_ANALYSIS_ARTIFACT_VERSION, "analysis-1", "video", "thumbnail.jpg", "hash", 100, 50,
        "2026-08-26T00:00:00+00:00", "completed", {}, {}, tuple(teams),
    )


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
    def test_exact_count_assignment_and_reader_overlay_data(self) -> None:
        with TemporaryDirectory() as directory:
            database = Path(directory) / "video.analysis.duckdb"
            connection = duckdb.connect(str(database))
            connection.execute("CREATE TABLE raid_team_segments (attempt_index INTEGER, team_index INTEGER, started_frame_index BIGINT, ended_frame_index BIGINT)")
            connection.execute("INSERT INTO raid_team_segments VALUES (1, 0, 10, 20), (1, 1, 30, 40)")
            connection.close()
            result = attach_thumbnail_analysis(database, artifact(team_count=2))
            self.assertEqual(result["status"], "ordinal_exact_team_count")
            assigned = load_thumbnail_team_assignments(database)
            self.assertEqual(sorted(assigned), [(1, 0), (1, 1)])

    def test_count_mismatch_abstains(self) -> None:
        with TemporaryDirectory() as directory:
            database = Path(directory) / "video.analysis.duckdb"
            connection = duckdb.connect(str(database))
            connection.execute("CREATE TABLE raid_team_segments (attempt_index INTEGER, team_index INTEGER, started_frame_index BIGINT, ended_frame_index BIGINT)")
            connection.execute("INSERT INTO raid_team_segments VALUES (1, 0, 10, 20)")
            connection.close()
            result = attach_thumbnail_analysis(database, artifact(team_count=2))
            self.assertEqual(result["status"], "count_mismatch")
            self.assertEqual(load_thumbnail_team_assignments(database), {})

    def test_no_reconstructable_team_is_recorded_without_inventing_slots(self) -> None:
        with TemporaryDirectory() as directory:
            database = Path(directory) / "video.analysis.duckdb"
            connection = duckdb.connect(str(database))
            connection.execute("CREATE TABLE raid_team_segments (attempt_index INTEGER, team_index INTEGER, started_frame_index BIGINT, ended_frame_index BIGINT)")
            connection.close()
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
            connection = duckdb.connect(str(database))
            connection.execute("CREATE TABLE raid_team_segments (attempt_index INTEGER, team_index INTEGER, started_frame_index BIGINT, ended_frame_index BIGINT)")
            connection.execute("INSERT INTO raid_team_segments VALUES (1, 0, 10, 20)")
            connection.close()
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

    def test_assignment_refresh_clears_on_segment_replacement_without_touching_raw_rows(self) -> None:
        with TemporaryDirectory() as directory:
            database = Path(directory) / "video.analysis.duckdb"
            connection = duckdb.connect(str(database))
            connection.execute("CREATE TABLE raid_team_segments (attempt_index INTEGER, team_index INTEGER, started_frame_index BIGINT, ended_frame_index BIGINT)")
            connection.execute("INSERT INTO raid_team_segments VALUES (1, 0, 10, 20)")
            connection.close()
            attach_thumbnail_analysis(database, artifact())
            connection = duckdb.connect(str(database))
            try:
                self.assertEqual(connection.execute("SELECT count(*) FROM thumbnail_team_segment_assignment").fetchone()[0], 1)
                raw_counts = connection.execute("SELECT (SELECT count(*) FROM thumbnail_teams), (SELECT count(*) FROM thumbnail_team_slots)").fetchone()
                connection.execute("DELETE FROM raid_team_segments")
                connection.execute("INSERT INTO raid_team_segments VALUES (1, 0, 10, 20), (1, 1, 30, 40)")
                outcome = refresh_thumbnail_team_assignments(connection)
                self.assertEqual(outcome["status"], "count_mismatch")
                self.assertEqual(connection.execute("SELECT count(*) FROM thumbnail_team_segment_assignment").fetchone()[0], 0)
                self.assertEqual(connection.execute("SELECT (SELECT count(*) FROM thumbnail_teams), (SELECT count(*) FROM thumbnail_team_slots)").fetchone(), raw_counts)
                connection.execute("DELETE FROM raid_team_segments WHERE team_index = 1")
                outcome = refresh_thumbnail_team_assignments(connection)
                self.assertEqual(outcome["status"], "ordinal_exact_team_count")
                self.assertEqual(connection.execute("SELECT count(*) FROM thumbnail_team_segment_assignment").fetchone()[0], 1)
            finally:
                connection.close()


if __name__ == "__main__":
    unittest.main()
