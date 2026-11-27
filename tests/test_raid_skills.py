from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kronos_analyzer.config import RaidSkillConfig  # noqa: E402
from kronos_analyzer.analysis_store import (  # noqa: E402
    VideoAnalysisStore,
    recover_completed_analysis,
)
from kronos_analyzer.inference_layers import Detection  # noqa: E402
from kronos_analyzer.raid import RaidResult, RaidSkillResult  # noqa: E402
from kronos_analyzer.raid_skill_postprocessing import (  # noqa: E402
    select_stable_raid_skill_x_slots,
)
from kronos_analyzer.raid_skill_store import RaidSkillEmbeddingStore  # noqa: E402
from kronos_analyzer.raid_skills import (  # noqa: E402
    RaidSkillAnalyzer,
    RaidSkillArtifactMetadata,
    _apply_nms,
)
from kronos_analyzer.raid_tracker import (  # noqa: E402
    AxisAlignedBox,
    RaidTracker,
    resolve_raid_skill_roi,
)
from kronos_analyzer.schemas import OCRDump, OCRLine  # noqa: E402
from kronos_analyzer.session_aggregator import (  # noqa: E402
    BrightnessPeriodSummary,
    SceneObservation,
    SkillIdentityRunSummary,
)
from kronos_analyzer.skill_viewer import SkillEmbeddingDatabase, VideoAnalysisDatabase  # noqa: E402
from kronos_analyzer.skill_recognition import (  # noqa: E402
    SkillRecognitionMatch,
    SkillRecognitionResult,
)


def _match(rank: int, identity: str, similarity: float) -> SkillRecognitionMatch:
    return SkillRecognitionMatch(
        rank=rank,
        skill_card_id=identity,
        character_id=identity.replace("Skill", "Character"),
        similarity=similarity,
        canonical_ordinal=rank - 1,
        canonical_shard_path="canonical.tar",
        canonical_member_name=f"{identity}.png",
        render_mode="full_color",
        variant_index=0,
    )


class FakeDetector:
    def predict(self, image):
        self.image_shape = image.shape
        self.image = image.copy()
        return [
            Detection(85, 42, 115, 77, 0.8, 0, "portrait"),
            Detection(35, 37, 65, 82, 0.9, 0, "portrait"),
            Detection(0, 0, 5, 5, 0.99, 1, "other"),
        ]


class FakeSkillLayer:
    def __init__(self):
        self.crop_shapes = []

    def predict_batch(self, images):
        self.crop_shapes = [image.shape for image in images]
        return SimpleNamespace(
            embeddings=np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
            empty_probabilities=np.array([0.8, 0.1], dtype=np.float32),
            state_probabilities=np.array([[0.05, 0.05, 0.05, 0.05, 0.8], [0.6, 0.1, 0.1, 0.1, 0.1]], dtype=np.float32),
            native_states=("empty", "normal"), copy_probabilities=np.array([0.9, 0.8], dtype=np.float32),
        )


class FakeRecognizer:
    def __init__(self, layer):
        self.layer = layer

    def recognize_embeddings(self, embeddings):
        np.testing.assert_allclose(embeddings, [[0.0, 1.0]])
        return (
            SkillRecognitionResult(
                skill_card_id="Skill_Right",
                character_id="Character_Right",
                similarity=0.9,
                similarity_margin=0.5,
                top_matches=(_match(1, "Skill_Right", 0.9),),
            ),
        )


def _artifacts() -> RaidSkillArtifactMetadata:
    return RaidSkillArtifactMetadata(
        yolo_model_sha256="yolo-hash",
        skill_model_sha256="skill-hash",
        canonical_source_sha256="source-hash",
        canonical_cache_schema_version=2,
        embedding_dim=2,
        image_size=224,
        input_layout="NCHW",
        input_color="RGB",
        input_mean=(0.485, 0.456, 0.406),
        input_std=(0.229, 0.224, 0.225),
        yolo_active_providers=("CPUExecutionProvider",),
        skill_active_providers=("CPUExecutionProvider",),
    )


class RaidSkillTests(unittest.TestCase):
    def test_package_selects_arrow_system_memory_pool_before_store_use(self) -> None:
        import pyarrow as pa

        self.assertEqual(pa.default_memory_pool().backend_name, "system")

    def test_completed_writer_temp_is_recovered_without_removing_source(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            output_path = root / "video.analysis.duckdb"
            source_path = root / "video.mp4"
            store = VideoAnalysisStore(
                output_path=output_path,
                source_video_path=source_path,
                analysis_fps=5,
                artifacts=_artifacts(),
            )
            store.append_event(
                frame_index=0,
                video_time_ms=0,
                image_name="video.frame_000000.png",
                scene=None,
                scene_detection={"scene": None},
                combined_text="",
                scene_payload=None,
            )
            store._flush_pending_rows()
            connection = store._require_open()
            connection.execute(
                """
                UPDATE analysis_run
                SET sampled_frame_count = 1, resolved_event_count = 0,
                    detection_count = 0
                """
            )
            connection.close()
            store._connection = None
            completed_temp = store.temp_path

            recovered = recover_completed_analysis(
                output_path,
                source_video_path=source_path,
                raid_boss="Decagrammaton: Binah",
            )

            self.assertEqual(recovered, output_path.resolve())
            self.assertTrue(output_path.is_file())
            self.assertTrue(completed_temp.is_file())
            import duckdb

            recovered_db = duckdb.connect(str(output_path), read_only=True)
            try:
                tables = {row[0] for row in recovered_db.execute("SHOW TABLES").fetchall()}
                sampled = recovered_db.execute(
                    "SELECT sampled_frame_count FROM analysis_run"
                ).fetchone()[0]
            finally:
                recovered_db.close()
            self.assertEqual(sampled, 1)
            self.assertIn("raid_timer_resolutions", tables)
            self.assertIn("raid_team_segments", tables)
            lifecycle_path = output_path.parent / f".{output_path.name}.lifecycle.jsonl"
            lifecycle = lifecycle_path.read_text(encoding="utf-8")
            self.assertIn('"phase": "recovery_promoted"', lifecycle)

    def test_unified_arrow_batch_rolls_back_event_when_detection_insert_fails(self) -> None:
        detector = FakeDetector()
        layer = FakeSkillLayer()
        analyzer = RaidSkillAnalyzer(detector, layer, FakeRecognizer(layer))
        detection = analyzer.analyze_frame(
            np.zeros((120, 220, 3), dtype=np.uint8),
            (100, 10, 200, 100),
        )[0]

        with tempfile.TemporaryDirectory() as temp_dir:
            store = VideoAnalysisStore(
                output_path=Path(temp_dir) / "video.analysis.duckdb",
                source_video_path=Path(temp_dir) / "video.mp4",
                analysis_fps=5,
                artifacts=_artifacts(),
                flush_frame_interval=1,
            )
            with self.assertRaises(Exception):
                store.append_event(
                    frame_index=42,
                    video_time_ms=8400,
                    image_name="video.frame_000042.png",
                    scene="raid",
                    scene_detection={"scene": "raid"},
                    combined_text="BATTLE BOSS",
                    scene_payload={"timer": "00:50.000"},
                    detections=(detection, detection),
                )
            event_count = store._require_open().execute(
                "SELECT count(*) FROM frame_events"
            ).fetchone()[0]
            detection_count = store._require_open().execute(
                "SELECT count(*) FROM skill_detections"
            ).fetchone()[0]
            store.abort()

        self.assertEqual(event_count, 0)
        self.assertEqual(detection_count, 0)

    def test_unified_store_persists_events_detections_and_selection(self) -> None:
        detector = FakeDetector()
        layer = FakeSkillLayer()
        analyzer = RaidSkillAnalyzer(detector, layer, FakeRecognizer(layer))
        detections = analyzer.analyze_frame(
            np.zeros((120, 220, 3), dtype=np.uint8),
            (100, 10, 200, 100),
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "video.analysis.duckdb"
            store = VideoAnalysisStore(
                output_path=output_path,
                source_video_path=Path(temp_dir) / "video.mp4",
                analysis_fps=5,
                artifacts=_artifacts(),
            )
            store.append_event(
                frame_index=42,
                video_time_ms=8400,
                image_name="video.frame_000042.png",
                scene="raid",
                scene_detection={"scene": "raid", "failure_reason": None},
                combined_text="BATTLE BOSS",
                scene_payload={"timer": "00:50.000", "cost": 3},
                ocr_lines=[
                    OCRLine(
                        text="BATTLE BOSS",
                        score=0.99,
                        box=[[10.0, 10.0], [80.0, 10.0], [80.0, 30.0], [10.0, 30.0]],
                    )
                ],
                scene_diagnostics={
                    "fields": [
                        {
                            "name": "timer",
                            "value": "00:50.000",
                            "source": "full_frame_ocr",
                            "lines": [],
                        }
                    ],
                    "regions": [],
                },
                detections=detections,
                frame_brightness=80.0,
                brightness_state="dark",
            )
            store.apply_selection(
                SimpleNamespace(
                    records=tuple(
                        SimpleNamespace(
                            frame_index=42,
                            detection_index=index,
                            selected=index == 1,
                            x_slot=0 if index == 1 else None,
                            rejection_reason=None if index == 1 else "empty",
                            raised_flag=False,
                            raised_offset_ratio=None,
                        )
                        for index in range(len(detections))
                    ),
                    selected_detection_count=1,
                    slot_centers=(175.0,),
                )
            )
            store.finalize()

            database = VideoAnalysisDatabase(output_path)
            try:
                events = database.events()
                rows = database.detections(42)
            finally:
                database.close()

            import duckdb
            connection = duckdb.connect(str(output_path), read_only=True)
            metadata = connection.execute(
                "SELECT sampled_frame_count, resolved_event_count, detection_count FROM analysis_run"
            ).fetchone()
            embeddings = connection.execute(
                "SELECT embedding FROM skill_detections ORDER BY detection_index"
            ).fetchall()
            card_lumas = connection.execute(
                "SELECT card_luma FROM skill_detections ORDER BY detection_index"
            ).fetchall()
            connection.close()
            lifecycle = (
                output_path.parent / f".{output_path.name}.lifecycle.jsonl"
            ).read_text(encoding="utf-8")

        self.assertEqual(metadata, (1, 1, 2))
        self.assertEqual(events[0].scene_payload["cost"], 3)
        self.assertEqual(events[0].ocr_lines[0]["text"], "BATTLE BOSS")
        self.assertEqual(events[0].scene_diagnostics["fields"][0]["name"], "timer")
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[1].native_state, "normal")
        self.assertTrue(rows[1].copy_flag)
        self.assertTrue(rows[1].selected)
        np.testing.assert_allclose(embeddings[0][0], [1.0, 0.0])
        self.assertEqual(card_lumas, [(0.0,), (0.0,)])
        self.assertIn('"phase": "connection_close_started"', lifecycle)
        self.assertIn('"phase": "connection_close_completed"', lifecycle)
        self.assertIn('"phase": "artifact_promoted"', lifecycle)

    def test_brightness_hysteresis_ignores_values_between_thresholds(self) -> None:
        tracker = RaidTracker()

        dark = tracker._update_brightness_state(
            np.full((4, 4, 3), 89, dtype=np.uint8)
        )
        middle = tracker._update_brightness_state(
            np.full((4, 4, 3), 100, dtype=np.uint8)
        )
        recovered = tracker._update_brightness_state(
            np.full((4, 4, 3), 105, dtype=np.uint8)
        )

        self.assertTrue(dark.darkened_triggered)
        self.assertEqual(dark.state, "dark")
        self.assertEqual(middle.state, "dark")
        self.assertFalse(middle.recovery_triggered)
        self.assertTrue(recovered.recovery_triggered)
        self.assertEqual(recovered.state, "normal")

    def test_marks_one_raised_card_per_dark_frame_after_x_selection(self) -> None:
        observations = []
        raised_slots = (0, 1, 2)
        for frame_index, raised_slot in enumerate(raised_slots):
            skills = []
            for slot, center_x in enumerate((1361.0, 1511.0, 1660.0)):
                top = 752.0 if slot == raised_slot else 787.0
                skills.append(
                    RaidSkillResult(
                        native_state="normal", state_probabilities=(0.6, 0.1, 0.1, 0.1, 0.1), copy_probability=0.0, copy_flag=False,
                        detection_index=slot,
                        box_xyxy=(center_x - 75.0, top, center_x + 75.0, top + 131.0),
                        yolo_confidence=0.98,
                        class_id=0,
                        class_name="portrait",
                        empty_probability=0.1,
                        empty_flag=False,
                        skill_card_id=f"Skill_{slot}",
                        character_id=None,
                        similarity=0.9,
                        similarity_margin=0.2,
                    )
                )
            observations.append(
                SceneObservation(
                    frame_index=frame_index,
                    video_time_ms=frame_index * 200,
                    scene="raid",
                    raid=RaidResult(
                        None,
                        None,
                        "03:00.000",
                        1,
                        brightness_state="dark",
                        skills=skills,
                    ),
                )
            )

        select_stable_raid_skill_x_slots(observations)

        self.assertEqual(
            [
                next(skill.x_slot for skill in observation.raid.skills if skill.raised_flag)
                for observation in observations
            ],
            list(raised_slots),
        )
        self.assertTrue(
            all(
                next(
                    skill.raised_offset_ratio
                    for skill in observation.raid.skills
                    if skill.raised_flag
                )
                > 0.25
                for observation in observations
            )
        )

    def test_runtime_nms_suppresses_frame_1764_style_duplicate(self) -> None:
        detections = [
            Detection(1285.5754, 751.3256, 1447.0311, 884.4406, 0.8852, 0, "portrait"),
            Detection(1284.5052, 752.4321, 1449.9255, 891.7602, 0.2685, 0, "portrait"),
            Detection(1430.8848, 786.6653, 1591.3116, 917.7617, 0.9880, 0, "portrait"),
            Detection(1577.7518, 786.3175, 1739.7806, 918.7380, 0.9829, 0, "portrait"),
        ]

        kept = _apply_nms(detections, iou_threshold=0.45)

        self.assertEqual(len(kept), 3)
        self.assertNotIn(0.2685, [item.confidence for item in kept])

    def test_postprocessing_keeps_three_popular_x_slots_and_ignores_y(self) -> None:
        observations = []
        detection_index = 0
        for frame_index, y in enumerate((50.0, 180.0, 310.0)):
            skills = []
            for center_x in (100.0, 200.0, 300.0):
                skills.append(
                    RaidSkillResult(
                        native_state="normal", state_probabilities=(0.6, 0.1, 0.1, 0.1, 0.1), copy_probability=0.0, copy_flag=False,
                        detection_index=detection_index,
                        box_xyxy=(center_x - 50.0, y, center_x + 50.0, y + 80.0),
                        yolo_confidence=0.9,
                        class_id=0,
                        class_name="portrait",
                        empty_probability=0.1,
                        empty_flag=False,
                        skill_card_id=f"Skill_{center_x}",
                        character_id=None,
                        similarity=0.8,
                        similarity_margin=0.1,
                    )
                )
                detection_index += 1
            if frame_index == 1:
                skills.append(
                    RaidSkillResult(
                        native_state="normal", state_probabilities=(0.6, 0.1, 0.1, 0.1, 0.1), copy_probability=0.0, copy_flag=False,
                        detection_index=detection_index,
                        box_xyxy=(270.0, 0.0, 370.0, 80.0),
                        yolo_confidence=0.99,
                        class_id=0,
                        class_name="portrait",
                        empty_probability=0.1,
                        empty_flag=False,
                        skill_card_id="Skill_Stray",
                        character_id=None,
                        similarity=0.99,
                        similarity_margin=0.1,
                    )
                )
                detection_index += 1
            observations.append(
                SceneObservation(
                    frame_index=frame_index,
                    video_time_ms=frame_index * 200,
                    scene="raid",
                    raid=RaidResult(None, None, "03:00.000", 1, skills=skills),
                )
            )

        summary = select_stable_raid_skill_x_slots(observations)

        self.assertEqual(summary.slot_centers, (100.0, 200.0, 300.0))
        self.assertEqual(summary.selected_detection_count, 9)
        self.assertEqual(
            [sum(skill.selected for skill in observation.raid.skills) for observation in observations],
            [3, 3, 3],
        )
        stray = observations[1].raid.skills[-1]
        self.assertFalse(stray.selected)
        self.assertEqual(stray.rejection_reason, "duplicate_x_slot")

    def test_tracker_uses_cached_cost_and_auto_anchors(self) -> None:
        class RecordingAnalyzer:
            config = SimpleNamespace(roi_vertical_midpoint_ratio=0.5)

            def __init__(self):
                self.rois = []

            def analyze_frame(self, image, roi_xyxy, **kwargs):
                self.rois.append(roi_xyxy)
                return ()

        def line(text, box):
            return OCRLine(text=text, score=0.99, box=box)

        base_lines = [
            line("50,000/100,000", [[1100, 100], [1400, 100], [1400, 140], [1100, 140]]),
            line("03:00.000", [[2155, 67], [2357, 67], [2357, 116], [2155, 116]]),
            line("COST", [[1552, 1279], [1626, 1279], [1626, 1317], [1552, 1317]]),
            line("3", [[1563, 1314], [1608, 1314], [1608, 1365], [1563, 1365]]),
            line("AUTO", [[2315, 1300], [2466, 1300], [2466, 1363], [2315, 1363]]),
        ]
        analyzer = RecordingAnalyzer()
        tracker = RaidTracker(skill_analyzer=analyzer)
        engine = SimpleNamespace(
            detect_text=lambda *args, **kwargs: [],
            recognize_crops=lambda *args, **kwargs: [],
        )
        image = np.zeros((1440, 2560, 3), dtype=np.uint8)

        tracker.extract(
            OCRDump("first", len(base_lines), "", base_lines),
            image,
            engine,
            frame_index=1,
            video_time_ms=200,
        )
        tracker.extract(
            OCRDump("second", 2, "", base_lines[:2]),
            image,
            engine,
            frame_index=2,
            video_time_ms=400,
        )

        self.assertEqual(analyzer.rois, [(1626, 712, 2315, 1363)] * 2)
        self.assertEqual(tracker.last_frame_detections, ())

    def test_reference_anchor_geometry_is_resolution_independent(self) -> None:
        roi = resolve_raid_skill_roi(
            np.zeros((1440, 2560, 3), dtype=np.uint8),
            cost_box=AxisAlignedBox(1552, 1279, 1626, 1317),
            auto_box=AxisAlignedBox(2315, 1300, 2466, 1363),
            timer_box=AxisAlignedBox(2155, 67, 2357, 116),
            midpoint_ratio=0.5,
        )

        self.assertEqual(roi, (1626, 712, 2315, 1363))
        self.assertIsNone(
            resolve_raid_skill_roi(
                np.zeros((100, 100, 3), dtype=np.uint8),
                cost_box=None,
                auto_box=AxisAlignedBox(80, 80, 95, 95),
                timer_box=AxisAlignedBox(80, 5, 95, 15),
                midpoint_ratio=0.5,
            )
        )

    def test_detects_left_to_right_and_reuses_embeddings_for_recognition(self) -> None:
        detector = FakeDetector()
        layer = FakeSkillLayer()
        analyzer = RaidSkillAnalyzer(
            detector,
            layer,
            FakeRecognizer(layer),
            RaidSkillConfig(copy_probability_threshold=0.5),
        )

        with self.assertLogs("kronos_analyzer.raid_skills", level="INFO") as captured:
            detections = analyzer.analyze_frame(
                np.zeros((120, 220, 3), dtype=np.uint8),
                (100, 10, 200, 100),
                frame_index=12,
                video_time_ms=2400,
            )

        self.assertEqual(detector.image_shape, (135, 150, 3))
        self.assertTrue(np.all(detector.image[22:112, 25:125] == 0))
        self.assertTrue(np.all(detector.image[:22] == 114))
        self.assertEqual([item.result.skill_card_id for item in detections], [None, "Skill_Right"])
        self.assertEqual(detections[0].result.box_xyxy, (110, 25, 140, 70))
        self.assertEqual(detections[1].result.box_xyxy, (160, 30, 190, 65))
        self.assertTrue(detections[0].result.empty_flag)
        self.assertFalse(detections[1].result.empty_flag)
        np.testing.assert_allclose(detections[0].embedding, [1.0, 0.0])
        self.assertEqual(layer.crop_shapes[0][:2], (24, 30))
        timing_log = "\n".join(captured.output)
        self.assertIn("frame=12", timing_log)
        self.assertIn("yolo_ms=", timing_log)
        self.assertIn("embedding_ms=", timing_log)
        self.assertIn("recognition_ms=", timing_log)

    def test_card_luma_is_the_brightness_of_each_detected_card(self) -> None:
        # While a card is held to target, every other card is dimmed: the held
        # card is the bright one. Here the right card is bright, the left dark.
        image = np.zeros((120, 220, 3), dtype=np.uint8)
        image[30:65, 160:190] = 200

        class BatchDetector(FakeDetector):
            def predict_batch(self, images, profile_args=None):
                return [self.predict(item) for item in images]

        class BatchSkillLayer(FakeSkillLayer):
            def predict_batch(self, images, profile_args=None):
                return super().predict_batch(images)

        layer = BatchSkillLayer()
        analyzer = RaidSkillAnalyzer(BatchDetector(), layer, FakeRecognizer(layer))
        single = analyzer.analyze_frame(image, (100, 10, 200, 100))
        prepared = analyzer.prepare_frame(image, (100, 10, 200, 100))
        batched = analyzer.recognize_detected_frames(analyzer.detect_prepared_frames([prepared]))[0]

        for detections in (single, batched):
            self.assertAlmostEqual(detections[0].result.card_luma, 0.0)
            self.assertAlmostEqual(detections[1].result.card_luma, 200.0, places=3)

    def test_sidecar_persists_every_detection_and_metadata(self) -> None:
        detector = FakeDetector()
        layer = FakeSkillLayer()
        analyzer = RaidSkillAnalyzer(detector, layer, FakeRecognizer(layer))
        detections = analyzer.analyze_frame(
            np.zeros((120, 220, 3), dtype=np.uint8),
            (100, 10, 200, 100),
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            output_path = root / "video.skill-embeddings.duckdb"
            store = RaidSkillEmbeddingStore(
                output_path=output_path,
                source_video_path=root / "video.mp4",
                analysis_fps=5,
                artifacts=_artifacts(),
            )
            store.append_frame(frame_index=42, video_time_ms=8400, detections=detections)
            store.apply_selection(
                SimpleNamespace(
                    records=(
                        SimpleNamespace(
                            frame_index=42,
                            detection_index=0,
                            selected=False,
                            x_slot=None,
                            rejection_reason="empty",
                            raised_flag=False,
                            raised_offset_ratio=None,
                        ),
                        SimpleNamespace(
                            frame_index=42,
                            detection_index=1,
                            selected=True,
                            x_slot=0,
                            rejection_reason=None,
                            raised_flag=True,
                            raised_offset_ratio=0.25,
                        ),
                    ),
                    selected_detection_count=1,
                    slot_centers=(175.0,),
                )
            )
            identity_run = SkillIdentityRunSummary(
                x_slot=0,
                skill_card_id="Skill_Right",
                character_id="Character_Right",
                started_at_frame_index=42,
                ended_at_frame_index=42,
                frame_count=1,
                best_similarity=0.9,
                mean_similarity=0.9,
            )
            period = BrightnessPeriodSummary(
                period_index=1,
                started_at_frame_index=42,
                started_at_video_time_ms=8400,
                ended_at_frame_index=42,
                ended_at_video_time_ms=8400,
                dark_started_at_frame_index=42,
                dark_started_at_video_time_ms=8400,
                recovered_at_frame_index=None,
                recovered_at_video_time_ms=None,
                completed=False,
                raised_x_slot=0,
                raised_skill_card_id="Skill_Right",
                identity_runs=[identity_run],
            )
            store.apply_brightness_periods(
                SimpleNamespace(
                    team_segments=[
                        SimpleNamespace(segment_index=1, brightness_periods=[period])
                    ]
                )
            )
            finalized = store.finalize()

            import duckdb

            connection = duckdb.connect(str(finalized), read_only=True)
            metadata = connection.execute(
                """
                SELECT schema_version, embedding_dim, detection_count,
                       raid_skill_config_json, selected_detection_count,
                       selected_x_centers_json, brightness_period_count
                FROM run_metadata
                """
            ).fetchone()
            rows = connection.execute(
                """
                SELECT frame_index, video_time_ms, detection_index, embedding,
                       empty_flag, skill_card_id, top_matches_json,
                       selected, x_slot, rejection_reason, similarity,
                       raised_flag, raised_offset_ratio
                FROM skill_detections ORDER BY detection_index
                """
            ).fetchall()
            connection.close()

            database = SkillEmbeddingDatabase(finalized)
            try:
                viewer_metadata = database.metadata()
                viewer_frames = database.frames()
                viewer_rows = database.detections(42)
            finally:
                database.close()

        self.assertEqual(metadata[:3], (4, 2, 2))
        self.assertEqual(json.loads(metadata[3])["top_k"], 5)
        self.assertEqual(json.loads(metadata[3])["yolo_roi_canvas_scale"], 1.5)
        self.assertEqual(metadata[4], 1)
        self.assertEqual(json.loads(metadata[5]), [175.0])
        self.assertEqual(metadata[6], 1)
        self.assertEqual([(row[0], row[1], row[2]) for row in rows], [(42, 8400, 0), (42, 8400, 1)])
        np.testing.assert_allclose(rows[0][3], [1.0, 0.0])
        self.assertTrue(rows[0][4])
        self.assertIsNone(rows[0][5])
        self.assertEqual(json.loads(rows[0][6]), [])
        self.assertEqual(rows[0][7:10], (False, None, "empty"))
        self.assertIsNone(rows[0][10])
        self.assertEqual(rows[1][5], "Skill_Right")
        self.assertEqual(rows[1][7:10], (True, 0, None))
        self.assertEqual(rows[1][11], True)
        self.assertAlmostEqual(rows[1][12], 0.25)

        self.assertEqual(viewer_metadata.schema_version, 4)
        self.assertEqual(viewer_metadata.selected_detection_count, 1)
        self.assertEqual(viewer_metadata.selected_x_centers, (175.0,))
        self.assertEqual(len(viewer_frames), 1)
        self.assertEqual(viewer_frames[0].brightness_state, "normal")
        self.assertFalse(viewer_rows[0].selected)
        self.assertIsNone(viewer_rows[0].similarity)
        self.assertEqual(viewer_rows[1].x_slot, 0)
        self.assertEqual(viewer_rows[0].native_state, "empty")
        self.assertFalse(viewer_rows[0].copy_flag)
        self.assertEqual(viewer_rows[1].native_state, "normal")
        self.assertTrue(viewer_rows[1].copy_flag)
        self.assertAlmostEqual(viewer_rows[1].copy_probability, .8)
        np.testing.assert_allclose(viewer_rows[1].state_probabilities, [.6,.1,.1,.1,.1])
        self.assertTrue(viewer_rows[1].raised_flag)
        self.assertEqual(viewer_rows[1].top_matches[0].skill_card_id, "Skill_Right")
        self.assertEqual(viewer_rows[1].top_matches[0].character_id, "Character_Right")
        self.assertEqual(viewer_rows[1].top_matches[0].canonical_shard_path, "canonical.tar")

    def test_sidecar_abort_preserves_existing_output(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            output_path = root / "video.skill-embeddings.duckdb"
            output_path.write_bytes(b"existing")
            store = RaidSkillEmbeddingStore(
                output_path=output_path,
                source_video_path=root / "video.mp4",
                analysis_fps=5,
                artifacts=_artifacts(),
            )

            store.abort()

            self.assertEqual(output_path.read_bytes(), b"existing")
            self.assertEqual(list(root.glob(".video.skill-embeddings.duckdb.*.tmp")), [])

    def test_viewer_treats_schema_v1_rows_as_selected(self) -> None:
        import duckdb

        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "legacy.duckdb"
            connection = duckdb.connect(str(path))
            connection.execute(
                """
                CREATE TABLE run_metadata (
                    schema_version INTEGER, source_video_path VARCHAR,
                    analysis_fps INTEGER, embedding_dim INTEGER,
                    image_size INTEGER, detection_count BIGINT, created_at VARCHAR
                );
                INSERT INTO run_metadata VALUES (1, 'video.mp4', 5, 2, 224, 1, 'now');
                CREATE TABLE skill_detections (
                    frame_index BIGINT, video_time_ms BIGINT, detection_index INTEGER,
                    box_x1 FLOAT, box_y1 FLOAT, box_x2 FLOAT, box_y2 FLOAT,
                    roi_left INTEGER, roi_top INTEGER, roi_right INTEGER, roi_bottom INTEGER,
                    yolo_confidence FLOAT, class_name VARCHAR,
                    empty_probability FLOAT, empty_flag BOOLEAN,
                    skill_card_id VARCHAR, character_id VARCHAR,
                    similarity FLOAT, similarity_margin FLOAT, top_matches_json VARCHAR
                );
                INSERT INTO skill_detections VALUES (
                    1, 200, 0, 10, 20, 30, 40, 0, 0, 100, 100,
                    0.9, 'portrait', 0.1, false, 'Skill_A', 'Character_A',
                    0.8, 0.2, '[]'
                );
                """
            )
            connection.close()

            with self.assertRaisesRegex(ValueError, "Regenerate analysis"):
                SkillEmbeddingDatabase(path)



if __name__ == "__main__":
    unittest.main()
