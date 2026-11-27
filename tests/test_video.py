from __future__ import annotations

import argparse
import json
import sys
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kronos_analyzer.character_select import StudentResult  # noqa: E402
from kronos_analyzer.analysis_reader import load_video_analysis  # noqa: E402
from kronos_analyzer.config import RaidSkillConfig  # noqa: E402
from kronos_analyzer.cli import detect_scene_details, format_scene_detection_reason, handle_analyze_video  # noqa: E402
from kronos_analyzer.ocr_engine import OCRFrameTensor, OCRRun  # noqa: E402
from kronos_analyzer.raid import RaidResult, RaidSkillResult  # noqa: E402
from kronos_analyzer.result import ResultSceneResult  # noqa: E402
from kronos_analyzer.schemas import OCRDump, OCRLine  # noqa: E402
from kronos_analyzer.session_aggregator import SceneObservation, SessionSummary, TeamSegmentSummary  # noqa: E402
from kronos_analyzer.skill_viewer import VideoAnalysisDatabase, _diagnostic_regions  # noqa: E402
from kronos_analyzer.video import (  # noqa: E402
    ANALYSIS_FRAME_SIZE,
    ANALYSIS_FRAME_INTERVAL_MS,
    TorchCodecVideoSource,
    VideoAnalysisEvent,
    VideoAnalysisResult,
    VideoFrame,
    analyze_video,
    build_video_analysis_event,
    build_scene_observation,
    _resize_video_frame_tensor,
)


class FakeTorchTensor:
    def __init__(self, array: np.ndarray):
        self._array = array
        self.detach_calls = 0

    def detach(self):
        self.detach_calls += 1
        return self

    def cpu(self):
        return self

    def flip(self, dim):
        return FakeTorchTensor(np.flip(self._array, dim))

    def contiguous(self):
        return FakeTorchTensor(np.ascontiguousarray(self._array))

    def numpy(self):
        return self._array

    @property
    def shape(self):
        return self._array.shape


class FakeTorchCodecBatch:
    def __init__(self, arrays: list[np.ndarray], pts_seconds: list[float]):
        self.data = [FakeTorchTensor(array) for array in arrays]
        self.pts_seconds = pts_seconds

    def __len__(self):
        return len(self.data)


class FakeTorchCodecDecoder:
    def __init__(self, arrays: list[np.ndarray], pts_seconds: list[float]):
        self._arrays = arrays
        self._pts_seconds = pts_seconds
        self.ranges: list[tuple[int, int]] = []

    def __len__(self):
        return len(self._arrays)

    def get_frames_in_range(self, start: int, stop: int):
        self.ranges.append((start, stop))
        return FakeTorchCodecBatch(self._arrays[start:stop], self._pts_seconds[start:stop])


class FakeEngine:
    def __init__(self, dumps: list[OCRDump] | None = None):
        self._dumps = dumps or []
        self.calls: list[tuple[str, object]] = []

    def run(self, image_array, image_name: str, *, model_preset=None) -> OCRRun:
        self.calls.append(("run", image_name))
        dump = self._dumps.pop(0)
        return OCRRun(dump=dump, _write_visualization=lambda output_path: None)

    def detect_text(self, image_array, *, model_preset=None):
        self.calls.append(("detect_text", None))
        return []

    def recognize_crops(self, crops, profile: str = "default", *, model_preset=None) -> list[OCRLine]:
        self.calls.append(("recognize_crops", profile))
        return [OCRLine(text="5", score=0.95, box=[])]


class FailingEngine(FakeEngine):
    def run(self, image_array, image_name: str, *, model_preset=None) -> OCRRun:
        raise ValueError("boom")


class FakeVideoSource:
    def __init__(self, frames: list[VideoFrame]):
        self._frames = frames

    def iter_frames(self, video_path: Path):
        yield from self._frames


class FakeRaidSkillAnalyzer:
    config = RaidSkillConfig()

    def artifact_metadata(self):
        return SimpleNamespace(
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

    def analyze_frame(self, image, roi_xyxy, **kwargs):
        return ()


class FakeBattleCostClassifier:
    def artifact_metadata(self):
        return {
            "model_sha256": "battle-cost-hash",
            "active_providers": ["CUDAExecutionProvider", "CPUExecutionProvider"],
            "acceptance_policy": {"min_value": -5, "max_value": 11},
        }


def make_dump(text: str) -> OCRDump:
    return OCRDump(
        image="frame.png",
        line_count=1,
        combined_text=text,
        lines=[OCRLine(text=text, score=0.9, box=[[1.0, 2.0], [3.0, 4.0]])],
    )


class VideoPipelineTests(unittest.TestCase):
    def test_viewer_exposes_classifier_cost_roi(self) -> None:
        regions = _diagnostic_regions({
            "fields": [{
                "name": "cost",
                "selected_source": "classifier",
                "region_xyxy": [1168, 891, 1266, 973],
            }],
        })
        self.assertEqual(
            regions,
            [{"name": "cost classifier", "xyxy": [1168, 891, 1266, 973]}],
        )

    def test_viewer_exposes_cost_localizer_search_and_projected_badge(self) -> None:
        regions = _diagnostic_regions({
            "fields": [{
                "name": "cost",
                "localizer": {
                    "search_region_xyxy": [1114, 829, 1316, 1026],
                    "badge_box": [1174, 892, 1251, 972],
                },
            }],
        })
        self.assertEqual(
            regions,
            [
                {"name": "cost local search", "xyxy": [1114, 829, 1316, 1026]},
                {"name": "cost localized badge", "xyxy": [1174, 892, 1251, 972]},
            ],
        )

    def test_torchcodec_iter_frames_preserves_pts_and_lazily_converts_rgb_to_bgr(self) -> None:
        arrays = [
            np.array([[[10, 20, 30]]], dtype=np.uint8),
            np.array([[[40, 50, 60]]], dtype=np.uint8),
        ]
        decoder = FakeTorchCodecDecoder(arrays, [0.0, 0.04])
        calls: list[tuple[object, dict[str, object]]] = []

        def decoder_factory(source, **kwargs):
            calls.append((source, kwargs))
            return decoder

        source = TorchCodecVideoSource(
            decoder_factory,
            decode_batch_size=1,
            target_size=(1, 1),
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            video_path = Path(temp_dir) / "sample.mp4"
            video_path.write_bytes(b"video")
            decoded = list(source.iter_frames(video_path))

        self.assertEqual([frame.frame_index for frame in decoded], [0, 1])
        self.assertEqual([frame.video_time_ms for frame in decoded], [0, 40])
        self.assertEqual(decoded[0].image_name, "sample.frame_000000.png")
        self.assertEqual(decoder.ranges, [(0, 1), (1, 2)])
        self.assertEqual(calls, [
            (video_path, {
                "dimension_order": "NHWC",
                "device": "cpu",
                "num_ffmpeg_threads": 0,
                "seek_mode": "exact",
            }),
        ])
        np.testing.assert_array_equal(
            decoded[0].materialize_image(),
            np.array([[[30, 20, 10]]], dtype=np.uint8),
        )

    def test_video_frame_detector_input_does_not_materialize_tensor_frame(self) -> None:
        rgb_tensor = object()
        materialized: list[bool] = []
        frame = VideoFrame(
            frame_index=0,
            video_time_ms=0,
            image_name="sample.frame_000000.png",
            rgb_tensor=rgb_tensor,
            _image_loader=lambda: materialized.append(True),
        )

        detector_input = frame.detector_input()

        self.assertEqual(
            detector_input,
            OCRFrameTensor(rgb_tensor, channel_order="rgb"),
        )
        self.assertEqual(materialized, [])

    def test_video_frame_resize_preserves_hwc_uint8_on_cpu(self) -> None:
        import torch

        source = torch.arange(2 * 4 * 3, dtype=torch.uint8).reshape(2, 4, 3)
        resized = _resize_video_frame_tensor(source, (4, 8))

        self.assertEqual(tuple(resized.shape), (4, 8, 3))
        self.assertEqual(resized.dtype, torch.uint8)
        self.assertEqual(resized.device.type, "cpu")

    def test_torchcodec_iter_frames_rejects_invalid_configuration(self) -> None:
        with self.assertRaisesRegex(ValueError, "decode_batch_size"):
            TorchCodecVideoSource(decode_batch_size=0)
        with self.assertRaisesRegex(ValueError, "num_ffmpeg_threads"):
            TorchCodecVideoSource(num_ffmpeg_threads=-1)
        with self.assertRaisesRegex(ValueError, "target_size"):
            TorchCodecVideoSource(target_size=(1080, 0))

    def test_torchcodec_cuda_uses_ffmpeg_backend(self) -> None:
        calls: list[tuple[str, object]] = []
        decoder = object()

        class BackendContext:
            def __enter__(self):
                calls.append(("enter", None))

            def __exit__(self, exc_type, exc, traceback):
                calls.append(("exit", None))

        def set_cuda_backend(name):
            calls.append(("backend", name))
            return BackendContext()

        def video_decoder(path, **options):
            calls.append(("decoder", (path, options)))
            return decoder

        fake_decoders = SimpleNamespace(
            VideoDecoder=video_decoder,
            set_cuda_backend=set_cuda_backend,
        )
        resize_calls: list[tuple[int, int]] = []

        class Resize:
            def __init__(self, size):
                resize_calls.append(tuple(size))

        fake_transforms = SimpleNamespace(Resize=Resize)
        fake_torchcodec = SimpleNamespace(decoders=fake_decoders)
        with patch.dict(
            sys.modules,
            {
                "torchcodec": fake_torchcodec,
                "torchcodec.decoders": fake_decoders,
                "torchcodec.transforms": fake_transforms,
            },
        ):
            created = TorchCodecVideoSource(device="cuda")._create_decoder(
                Path("video.webm")
            )

        self.assertIs(created, decoder)
        self.assertEqual(
            calls,
            [
                ("backend", "ffmpeg"),
                ("enter", None),
                (
                    "decoder",
                    (
                        Path("video.webm"),
                        {
                            "dimension_order": "NHWC",
                            "device": "cuda",
                            "num_ffmpeg_threads": 0,
                            "seek_mode": "exact",
                        },
                    ),
                ),
                ("exit", None),
            ],
        )
        self.assertEqual(resize_calls, [])

    def test_torchcodec_cpu_preserves_geometry_until_aspect_fit(self) -> None:
        calls: list[dict[str, object]] = []

        def video_decoder(_path, **options):
            calls.append(options)
            return object()

        class Resize:
            def __init__(self, size):
                self.size = tuple(size)

        fake_decoders = SimpleNamespace(
            VideoDecoder=video_decoder,
            set_cuda_backend=None,
        )
        fake_transforms = SimpleNamespace(Resize=Resize)
        with patch.dict(
            sys.modules,
            {
                "torchcodec.decoders": fake_decoders,
                "torchcodec.transforms": fake_transforms,
            },
        ):
            TorchCodecVideoSource(device="cpu")._create_decoder(Path("video.webm"))

        self.assertNotIn("transforms", calls[0])

    def test_frame_resize_letterboxes_ultrawide_and_portrait(self) -> None:
        import torch
        for shape, content in [((2, 8, 3), (slice(2, 4), slice(0, 8))),
                               ((8, 2, 3), (slice(0, 6), slice(3, 5)))]:
            with self.subTest(shape=shape):
                source = torch.full(shape, 200, dtype=torch.uint8)
                result = _resize_video_frame_tensor(source, (6, 8))
                expected = torch.zeros((6, 8, 3), dtype=torch.uint8)
                expected[content[0], content[1], :] = 200
                self.assertTrue(torch.equal(result, expected))

    def test_cuda_decoder_initialization_failure_falls_back_to_cpu(self) -> None:
        from contextlib import nullcontext
        calls = []
        decoder = object()
        def create(path, **kwargs):
            calls.append(kwargs["device"])
            if kwargs["device"] == "cuda":
                raise RuntimeError("AV1 hardware decode unavailable")
            return decoder
        fake = SimpleNamespace(VideoDecoder=create, set_cuda_backend=lambda _: nullcontext())
        with patch.dict(sys.modules, {"torchcodec.decoders": fake}):
            self.assertIs(TorchCodecVideoSource(device="cuda")._create_decoder(Path("video.mp4")), decoder)
        self.assertEqual(calls, ["cuda", "cpu"])

    def test_build_scene_observation_for_supported_scenes(self) -> None:
        image = np.zeros((40, 40, 3), dtype=np.uint8)
        engine = FakeEngine()

        with patch(
            "kronos_analyzer.video.extract_students",
            return_value=([StudentResult(slot_index=1, name="Hoshino", level="90", star_yellow="5", star_blue=None)], []),
        ):
            character_dump = make_dump("総力戦編成 striker special 開始スキル 部隊情報")
            character_observation = build_scene_observation(
                frame_index=0,
                video_time_ms=0,
                dump=character_dump,
                image_array=image,
                engine=engine,
                image_stem="character",
                detected_scene="character_select",
            )
            self.assertEqual(character_observation.scene, "character_select")
            self.assertEqual(character_observation.students[0].name, "Hoshino")

        raid_dump = OCRDump(
            image="frame.png",
            line_count=4,
            combined_text="03:24.867\n68,633,666/70,000,000\nCOST\n-11",
            lines=[
                OCRLine(text="03:24.867", score=0.99, box=[[2154.0, 66.0], [2357.0, 66.0], [2357.0, 115.0], [2154.0, 115.0]]),
                OCRLine(text="68,633,666/70,000,000", score=0.99, box=[[1161.0, 106.0], [1469.0, 106.0], [1469.0, 141.0], [1161.0, 141.0]]),
                OCRLine(text="COST", score=0.99, box=[[1552.0, 1279.0], [1625.0, 1279.0], [1625.0, 1316.0], [1552.0, 1316.0]]),
                OCRLine(text="-11", score=0.99, box=[[1555.0, 1314.0], [1620.0, 1314.0], [1620.0, 1365.0], [1555.0, 1365.0]]),
            ],
        )
        raid_observation = build_scene_observation(
            frame_index=1,
            video_time_ms=1000,
            dump=raid_dump,
            image_array=image,
            engine=engine,
            image_stem="raid",
            detected_scene="raid",
        )
        self.assertEqual(raid_observation.scene, "raid")
        self.assertIsNotNone(raid_observation.raid)
        self.assertEqual(raid_observation.raid.cost, -11)
        self.assertFalse(raid_observation.raid.brightness_recovery_triggered)

        result_dump = make_dump("battle complete rankingpoint 戦闘時間 00:10.000")
        result_observation = build_scene_observation(
            frame_index=2,
            video_time_ms=2000,
            dump=result_dump,
            image_array=image,
            engine=engine,
            image_stem="result",
            detected_scene="result",
        )
        self.assertEqual(result_observation.scene, "result")
        self.assertIsNotNone(result_observation.result)

    def test_build_scene_observation_returns_none_for_unresolved_frame(self) -> None:
        observation = build_scene_observation(
            frame_index=1,
            video_time_ms=1000,
            dump=make_dump("unrelated text"),
            image_array=np.zeros((20, 20, 3), dtype=np.uint8),
            engine=FakeEngine(),
            image_stem="none",
        )

        self.assertIsNone(observation)

    def test_detect_scene_details_reports_matched_keywords(self) -> None:
        detection = detect_scene_details(make_dump("battle boss total damage pause"))

        self.assertEqual(detection.scene, "raid_pause")
        self.assertIsNone(detection.failure_reason)
        self.assertIn("raid", detection.matched_keywords)
        self.assertIn("raid_pause", detection.matched_keywords)
        self.assertIn("selected=raid_pause", format_scene_detection_reason(detection))

    def test_character_select_confirmation_dialog_keeps_scene(self) -> None:
        detection = detect_scene_details(make_dump("総力戦編成 OK キャンセル"))

        self.assertEqual(detection.scene, "character_select")
        self.assertIsNone(detection.failure_reason)
        self.assertEqual(detection.overlay, "generic_dialog")

    def test_detect_scene_details_detects_victory_and_defeat_results(self) -> None:
        victory = detect_scene_details(make_dump("Battle Complete"))
        defeat = detect_scene_details(make_dump("DEFEAT"))

        self.assertEqual(victory.scene, "result")
        self.assertEqual(defeat.scene, "result")

    def test_pause_without_another_raid_cue_is_not_a_raid(self) -> None:
        detection = detect_scene_details(make_dump("PAUSE"))

        self.assertIsNone(detection.scene)

    def test_notification_is_authoritative_without_another_raid_cue(self) -> None:
        detection = detect_scene_details(make_dump("通知"))

        self.assertEqual(detection.scene, "raid_notification")
        self.assertEqual(
            detection.matched_keywords["raid_notification"][0]["keyword"],
            "通知",
        )
        self.assertIn(
            "selected=raid_notification",
            format_scene_detection_reason(detection),
        )

    def test_notification_takes_priority_over_raid_and_result_cues(self) -> None:
        detection = detect_scene_details(
            make_dump("通知 BATTLE BOSS Battle Complete")
        )

        self.assertEqual(detection.scene, "raid_notification")

    def test_pause_observation_skips_raid_tracker(self) -> None:
        tracker = SimpleNamespace(
            extract=lambda *args, **kwargs: self.fail("pause invoked raid tracker")
        )
        observation = build_scene_observation(
            frame_index=12,
            video_time_ms=2400,
            dump=make_dump("BATTLE BOSS PAUSE"),
            image_array=np.zeros((8, 8, 3), dtype=np.uint8),
            engine=FakeEngine(),
            image_stem="pause",
            detected_scene="raid_pause",
            raid_tracker=tracker,
        )

        self.assertEqual(observation.scene, "raid_pause")
        self.assertIsNone(observation.raid)
        event = build_video_analysis_event(observation=observation, combined_text="PAUSE")
        self.assertEqual(event.scene_payload, {"paused": True})

    def test_notification_observation_skips_raid_tracker(self) -> None:
        tracker = SimpleNamespace(
            extract=lambda *args, **kwargs: self.fail(
                "notification invoked raid tracker"
            )
        )
        observation = build_scene_observation(
            frame_index=2688,
            video_time_ms=44_800,
            dump=make_dump("通知"),
            image_array=np.zeros((8, 8, 3), dtype=np.uint8),
            engine=FakeEngine(),
            image_stem="notification",
            detected_scene="raid_notification",
            raid_tracker=tracker,
        )

        self.assertEqual(observation.scene, "raid_notification")
        self.assertIsNone(observation.raid)
        event = build_video_analysis_event(
            observation=observation,
            combined_text="通知",
        )
        self.assertEqual(event.scene_payload, {"notification": True})

    def test_analyze_video_logs_scene_change_reason(self) -> None:
        frames = [
            VideoFrame(
                frame_index=0,
                video_time_ms=0,
                image_name="raid.frame_000000.png",
                image_array=np.zeros((4, 4, 3), dtype=np.uint8),
            ),
            VideoFrame(
                frame_index=1,
                video_time_ms=ANALYSIS_FRAME_INTERVAL_MS,
                image_name="raid.frame_000001.png",
                image_array=np.zeros((4, 4, 3), dtype=np.uint8),
            ),
        ]
        engine = FakeEngine(
            dumps=[
                make_dump("battle boss total damage"),
                make_dump("unrelated text"),
            ]
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            video_path = Path(temp_dir) / "raid.webm"
            video_path.write_bytes(b"video")
            with self.assertLogs("kronos_analyzer.video", level="DEBUG") as captured:
                with patch(
                    "kronos_analyzer.cli.detect_scene_details",
                    side_effect=[
                        SimpleNamespace(scene="raid", matched_keywords={}, matched_scenes=["raid"], failure_reason=None),
                        SimpleNamespace(scene=None, matched_keywords={}, matched_scenes=[], failure_reason="disabled"),
                        SimpleNamespace(scene=None, matched_keywords={}, matched_scenes=[], failure_reason="disabled"),
                    ],
                ):
                    result = analyze_video(
                        video_path=video_path,
                        engine=engine,
                        raid_skill_analyzer=FakeRaidSkillAnalyzer(),
                        analysis_path=Path(temp_dir) / "analysis.duckdb",
                        video_source=FakeVideoSource(frames),
                    )
            database = VideoAnalysisDatabase(result.analysis_path)
            try:
                stored_events = database.events()
            finally:
                database.close()
            self.assertEqual([event.scene for event in stored_events], ["raid", None])
            self.assertEqual(stored_events[1].scene_detection["failure_reason"], "disabled")

        joined = "\n".join(captured.output)
        self.assertIn("Scene changed at frame=0", joined)
        self.assertIn("from=none to=raid", joined)
        self.assertIn("from=raid to=none", joined)
        self.assertIn("reason=disabled", joined)
        self.assertIn("text_excerpt=", joined)
        self.assertIn("Frame timing frame=0", joined)
        self.assertIn("ocr_ms=", joined)
        self.assertIn("scene_detection_ms=", joined)
        self.assertIn("scene_processing_ms=", joined)
        self.assertIn("total_ms=", joined)

    def test_analyze_video_wraps_frame_context_on_processing_failure(self) -> None:
        frames = [
            VideoFrame(
                frame_index=419,
                video_time_ms=16760,
                image_name="raid.frame_000419.png",
                image_array=np.zeros((4, 4, 3), dtype=np.uint8),
            )
        ]

        with tempfile.TemporaryDirectory() as temp_dir:
            video_path = Path(temp_dir) / "raid.webm"
            video_path.write_bytes(b"video")
            analysis_path = Path(temp_dir) / "analysis.duckdb"
            analysis_path.write_bytes(b"existing")

            with self.assertRaisesRegex(RuntimeError, r"frame=419.*raid\.frame_000419\.png"):
                analyze_video(
                    video_path=video_path,
                    engine=FailingEngine(),
                    raid_skill_analyzer=FakeRaidSkillAnalyzer(),
                    analysis_path=analysis_path,
                    video_source=FakeVideoSource(frames),
                )
            self.assertEqual(analysis_path.read_bytes(), b"existing")
            self.assertEqual(list(Path(temp_dir).glob(".analysis.duckdb.*.tmp")), [])

    def test_analyze_video_samples_at_five_fps_before_ocr(self) -> None:
        materialized_frames: list[int] = []

        def load_frame(frame_index: int):
            materialized_frames.append(frame_index)
            return np.zeros((4, 4, 3), dtype=np.uint8)

        frames = [
            VideoFrame(
                frame_index=0,
                video_time_ms=0,
                image_name="raid.frame_000000.png",
                _image_loader=lambda: load_frame(0),
            ),
            VideoFrame(
                frame_index=1,
                video_time_ms=100,
                image_name="raid.frame_000001.png",
                _image_loader=lambda: load_frame(1),
            ),
            VideoFrame(
                frame_index=2,
                video_time_ms=ANALYSIS_FRAME_INTERVAL_MS,
                image_name="raid.frame_000002.png",
                _image_loader=lambda: load_frame(2),
            ),
        ]
        engine = FakeEngine(
            dumps=[
                make_dump("battle boss total damage"),
                make_dump("battle complete rankingpoint 戦闘時間 00:10.000"),
            ]
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            video_path = Path(temp_dir) / "raid.webm"
            video_path.write_bytes(b"video")
            with patch(
                "kronos_analyzer.cli.detect_scene_details",
                side_effect=[
                    SimpleNamespace(scene="raid", matched_keywords={}, matched_scenes=["raid"], failure_reason=None),
                    SimpleNamespace(scene="result", matched_keywords={}, matched_scenes=["result"], failure_reason=None),
                ],
            ):
                result = analyze_video(
                    video_path=video_path,
                    engine=engine,
                    raid_skill_analyzer=FakeRaidSkillAnalyzer(),
                    battle_cost_classifier=FakeBattleCostClassifier(),
                    analysis_path=Path(temp_dir) / "analysis.duckdb",
                    video_source=FakeVideoSource(frames),
                )
            self.assertEqual(result.analysis_path, str(Path(temp_dir) / "analysis.duckdb"))
            self.assertTrue(Path(result.analysis_path).is_file())

            import duckdb

            connection = duckdb.connect(result.analysis_path, read_only=True)
            detection_count = connection.execute(
                "SELECT detection_count FROM analysis_run"
            ).fetchone()[0]
            schema_version = connection.execute(
                "SELECT schema_version FROM analysis_run"
            ).fetchone()[0]
            battle_cost_artifact = json.loads(connection.execute(
                "SELECT battle_cost_artifact_json FROM analysis_run"
            ).fetchone()[0])
            event_frames = connection.execute(
                "SELECT frame_index FROM frame_events ORDER BY frame_index"
            ).fetchall()
            connection.close()
            self.assertEqual(detection_count, 0)
            self.assertEqual(schema_version, 12)
            self.assertEqual(battle_cost_artifact["model_sha256"], "battle-cost-hash")
            self.assertEqual(event_frames, [(0,), (2,)])
            database = VideoAnalysisDatabase(result.analysis_path)
            try:
                stored_events = database.events()
                viewer_frames = database.frames()
                viewer_metadata = database.metadata()
            finally:
                database.close()
            self.assertEqual([event.frame_index for event in stored_events], [0, 2])
            self.assertEqual([frame.frame_index for frame in viewer_frames], [0, 2])
            self.assertEqual(
                viewer_metadata.battle_cost_artifact["model_sha256"], "battle-cost-hash"
            )
            self.assertEqual([frame.scene for frame in viewer_frames], ["raid", "result"])
            self.assertEqual(stored_events[0].scene, "raid")
            self.assertTrue(stored_events[0].ocr_lines)
            self.assertEqual(
                stored_events[0].scene_diagnostics["fields"][0]["name"],
                "boss_hp",
            )
            cost_diagnostics = next(
                field
                for field in stored_events[0].scene_diagnostics["fields"]
                if field["name"] == "cost"
            )
            self.assertEqual(
                cost_diagnostics["color_evidence"]["state"], "unknown"
            )
            self.assertIsNone(cost_diagnostics["local_detection_candidates"])
            self.assertEqual(cost_diagnostics["selected_source"], "missing")
            self.assertEqual(stored_events[1].scene, "result")
            self.assertEqual(
                stored_events[1].scene_payload,
                {
                    "outcome": "victory",
                    "ranking_point": None,
                    "battle_time_ms": 10_000,
                },
            )
            loaded = load_video_analysis(result.analysis_path)
            raid_observation = next(
                item for item in loaded.observations if item.scene == "raid"
            )
            self.assertIsNotNone(raid_observation.raid_field_evidence)
            assert raid_observation.raid_field_evidence is not None
            self.assertEqual(
                raid_observation.raid_field_evidence["boss_hp"].selected_source,
                "missing",
            )

        self.assertEqual(
            engine.calls,
            [
                ("run", "raid.frame_000000.png"),
                ("run", "raid.frame_000002.png"),
            ],
        )
        self.assertEqual(result.sampled_frame_count, 2)
        # Mobile OCR, model preparation, and ordered reduction share one
        # bounded in-flight frame; skipped sampled frames are never materialized.
        self.assertEqual(materialized_frames, [0, 2])
        self.assertNotIn(1, materialized_frames)

    def test_analyze_video_persists_defeat_result_payload(self) -> None:
        frames = [
            VideoFrame(
                frame_index=0,
                video_time_ms=0,
                image_name="raid.frame_000000.png",
                image_array=np.zeros((4, 4, 3), dtype=np.uint8),
            ),
        ]
        engine = FakeEngine(dumps=[make_dump("DEFEAT 戦闘時間 01:23.456")])

        with tempfile.TemporaryDirectory() as temp_dir:
            video_path = Path(temp_dir) / "raid.webm"
            video_path.write_bytes(b"video")
            with patch(
                "kronos_analyzer.cli.detect_scene_details",
                return_value=SimpleNamespace(
                    scene="result",
                    matched_keywords={},
                    matched_scenes=["result"],
                    failure_reason=None,
                ),
            ):
                result = analyze_video(
                    video_path=video_path,
                    engine=engine,
                    raid_skill_analyzer=FakeRaidSkillAnalyzer(),
                    analysis_path=Path(temp_dir) / "analysis.duckdb",
                    video_source=FakeVideoSource(frames),
                )
            database = VideoAnalysisDatabase(result.analysis_path)
            try:
                stored_events = database.events()
            finally:
                database.close()

        self.assertEqual(
            stored_events[0].scene_payload,
            {
                "outcome": "defeat",
                "ranking_point": None,
                "battle_time_ms": 83_456,
            },
        )

    def test_handle_analyze_video_writes_session_and_events_without_per_frame_artifacts(self) -> None:
        session = SessionSummary(
            started_at_frame_index=0,
            started_at_video_time_ms=0,
            ended_at_frame_index=1,
            ended_at_video_time_ms=1000,
            resolved_phases=["raid", "result"],
            team_segments=[
                TeamSegmentSummary(
                    segment_index=1,
                    segment_label="team_1",
                    identity=None,
                    identity_source=None,
                    started_at_frame_index=0,
                    started_at_video_time_ms=0,
                    ended_at_frame_index=1,
                    ended_at_video_time_ms=1000,
                    raid_start_timer_text="00:50.000",
                    raid_end_timer_text="00:48.000",
                    raid_timeline=[],
                    best_segment_damage=100,
                    final_segment_damage=100,
                    transition_from_previous="initial",
                )
            ],
            session_best_damage=100,
            session_final_damage=100,
            ranking_point=12345,
            result_battle_time_ms=10_000,
            result_video_time_ms=1000,
            warnings=[],
        )
        events = [
            VideoAnalysisEvent(
                frame_index=0,
                video_time_ms=0,
                scene="raid",
                scene_payload={"boss_remaining_hp": 1000, "boss_total_hp": 1000, "timer": "00:50.000", "cost": 3},
                combined_text="battle boss",
            )
        ]

        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            input_path = temp_path / "raid.mp4"
            input_path.write_bytes(b"video")
            output_dir = temp_path / "out"
            args = argparse.Namespace(
                input=str(input_path),
                output=str(output_dir),
                raid_skill_yolo_model=temp_path / "yolo.onnx",
                raid_skill_model=temp_path / "skill.onnx",
                raid_skill_cache=temp_path / "canonical.duckdb",
                battle_cost_model=temp_path / "battle-cost.onnx",
                battle_cost_provider="cpu",
                battle_cost_device_id=0,
                mobile_ocr_batch_size=8,
                battle_cost_known_threshold=0.95,
                battle_cost_unknown_threshold=0.95,
                battle_cost_min_value=-5,
                battle_cost_max_value=11,
            )

            initialization_order: list[str] = []
            with (
                patch(
                    "kronos_analyzer.cli.prepare_ocr_tensorrt_caches",
                    side_effect=lambda config: initialization_order.append("prepare_ocr"),
                ),
                patch(
                    "kronos_analyzer.cli.create_ocr_engine",
                    side_effect=lambda config: initialization_order.append("create_ocr")
                    or FakeEngine(),
                ),
                patch(
                    "kronos_analyzer.raid_skills.create_raid_skill_analyzer",
                    side_effect=lambda **kwargs: initialization_order.append("create_raid")
                    or FakeRaidSkillAnalyzer(),
                ) as create_raid_mock,
                patch(
                    "kronos_analyzer.cli.BattleCostModelLayer",
                    side_effect=lambda config: initialization_order.append("create_cost")
                    or MagicMock(),
                ),
                patch(
                    "kronos_analyzer.cli.analyze_video",
                    return_value=VideoAnalysisResult(
                        analysis_path=str(output_dir / "raid.analysis.duckdb"),
                        decoded_frame_count=1,
                        sampled_frame_count=1,
                        resolved_event_count=1,
                        skill_detection_count=0,
                    ),
                ) as analyze_video_mock,
                patch(
                    "kronos_analyzer.cli.time.perf_counter",
                    side_effect=[10.0, 13.4567],
                ),
                patch("kronos_analyzer.cli.logger.info") as log_info,
            ):
                exit_code = handle_analyze_video(args)

            self.assertEqual(exit_code, 0)
            self.assertEqual(
                initialization_order,
                ["prepare_ocr", "create_ocr", "create_raid", "create_cost"],
            )
            raid_runtime = create_raid_mock.call_args.kwargs["runtime"]
            self.assertEqual(raid_runtime.preferred_provider, "tensorrt")
            self.assertEqual(raid_runtime.cuda_device_id, 0)
            self.assertEqual(
                analyze_video_mock.call_args.kwargs["mobile_ocr_batch_size"], 8
            )
            self.assertNotIn(
                "battle_cost_source",
                analyze_video_mock.call_args.kwargs,
            )
            self.assertFalse((output_dir / "raid.session.json").exists())
            self.assertFalse((output_dir / "raid.events.json").exists())
            self.assertFalse((output_dir / "raid_01.json").exists())
            completion_log = next(
                call
                for call in log_info.call_args_list
                if "total_elapsed_seconds=%.3f" in call.args[0]
            )
            self.assertAlmostEqual(completion_log.args[-1], 3.4567)

    def test_build_video_analysis_event_includes_raid_cost(self) -> None:
        observation = SceneObservation(
            frame_index=1,
            video_time_ms=1000,
            scene="raid",
            raid=RaidResult(
                boss_remaining_hp=1000,
                boss_total_hp=2000,
                timer="00:50.000",
                cost=11,
                brightness_recovery_triggered=True,
                skills=[
                    RaidSkillResult(
                        detection_index=0,
                        box_xyxy=(100.0, 200.0, 300.0, 400.0),
                        yolo_confidence=0.9,
                        class_id=0,
                        class_name="portrait",
                        empty_probability=0.1,
                        empty_flag=False,
                        native_state="normal", state_probabilities=(0.9, 0., 0., 0., 0.1),
                        copy_probability=0., copy_flag=False,
                        skill_card_id="Skill_A",
                        character_id="Character_A",
                        similarity=0.8,
                        similarity_margin=0.3,
                    )
                ],
            ),
        )

        event = build_video_analysis_event(
            observation=observation,
            combined_text="battle boss",
        )

        self.assertEqual(event.scene_payload["cost"], 11)
        self.assertTrue(event.scene_payload["brightness_recovery_triggered"])
        self.assertEqual(event.scene_payload["skills"][0]["skill_card_id"], "Skill_A")
        self.assertNotIn("embedding", event.scene_payload["skills"][0])

    def test_video_pipeline_emits_brightness_recovery_trigger_on_first_bright_raid_frame(self) -> None:
        frames = [
            VideoFrame(
                frame_index=0,
                video_time_ms=0,
                image_name="raid.frame_000000.png",
                image_array=np.full((8, 8, 3), 60, dtype=np.uint8),
            ),
            VideoFrame(
                frame_index=1,
                video_time_ms=ANALYSIS_FRAME_INTERVAL_MS,
                image_name="raid.frame_000001.png",
                image_array=np.full((8, 8, 3), 120, dtype=np.uint8),
            ),
            VideoFrame(
                frame_index=2,
                video_time_ms=ANALYSIS_FRAME_INTERVAL_MS * 2,
                image_name="raid.frame_000002.png",
                image_array=np.full((8, 8, 3), 130, dtype=np.uint8),
            ),
        ]
        source = SimpleNamespace(iter_frames=lambda video_path: iter(frames))
        engine = FakeEngine(
            dumps=[
                make_dump("battle boss total damage 00:50.000"),
                make_dump("battle boss total damage 00:48.000"),
                make_dump("battle boss total damage 00:46.000"),
            ]
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            video_path = Path(temp_dir) / "raid.mp4"
            video_path.write_bytes(b"video")
            with patch(
                "kronos_analyzer.cli.detect_scene_details",
                side_effect=[
                    SimpleNamespace(scene="raid", matched_keywords={}, matched_scenes=["raid"], failure_reason=None),
                    SimpleNamespace(scene="raid", matched_keywords={}, matched_scenes=["raid"], failure_reason=None),
                    SimpleNamespace(scene="raid", matched_keywords={}, matched_scenes=["raid"], failure_reason=None),
                ],
            ):
                result = analyze_video(
                    video_path=video_path,
                    engine=engine,
                    raid_skill_analyzer=FakeRaidSkillAnalyzer(),
                    analysis_path=Path(temp_dir) / "analysis.duckdb",
                    video_source=source,
                )
            import duckdb
            connection = duckdb.connect(result.analysis_path, read_only=True)
            triggers = connection.execute(
                "SELECT brightness_recovery_triggered FROM frame_events ORDER BY frame_index"
            ).fetchall()
            connection.close()
        self.assertEqual(triggers, [(False,), (True,), (False,)])

    def test_video_pipeline_with_fake_source_feeds_session_aggregator(self) -> None:
        frames = [
            VideoFrame(frame_index=0, video_time_ms=0, image_name="raid.frame_000000.png", image_array=np.zeros((8, 8, 3), dtype=np.uint8)),
            VideoFrame(frame_index=1, video_time_ms=1000, image_name="raid.frame_000001.png", image_array=np.zeros((8, 8, 3), dtype=np.uint8)),
            VideoFrame(frame_index=2, video_time_ms=2000, image_name="raid.frame_000002.png", image_array=np.zeros((8, 8, 3), dtype=np.uint8)),
        ]
        source = SimpleNamespace(iter_frames=lambda video_path: iter(frames))
        engine = FakeEngine(
            dumps=[
                make_dump("battle boss total damage 00:50.000"),
                make_dump("battle boss total damage 00:48.000"),
                make_dump("battle complete rankingpoint 戦闘時間 00:10.000"),
            ]
        )

        from kronos_analyzer.video import analyze_video

        with tempfile.TemporaryDirectory() as temp_dir:
            video_path = Path(temp_dir) / "raid.mp4"
            video_path.write_bytes(b"video")
            with patch(
                "kronos_analyzer.cli.detect_scene_details",
                side_effect=[
                    SimpleNamespace(scene="raid", matched_keywords={}, matched_scenes=["raid"], failure_reason=None),
                    SimpleNamespace(scene="raid", matched_keywords={}, matched_scenes=["raid"], failure_reason=None),
                    SimpleNamespace(scene="result", matched_keywords={}, matched_scenes=["result"], failure_reason=None),
                ],
            ):
                result = analyze_video(
                    video_path=video_path,
                    engine=engine,
                    raid_skill_analyzer=FakeRaidSkillAnalyzer(),
                    analysis_path=Path(temp_dir) / "analysis.duckdb",
                    video_source=source,
                )

        self.assertEqual(result.resolved_event_count, 3)
        self.assertEqual(result.sampled_frame_count, 3)
        self.assertEqual(engine.calls[0], ("run", "raid.frame_000000.png"))


def test_torchcodec_tensor_to_bgr_reverses_channels_contiguously() -> None:
    import numpy as np
    import torch

    from kronos_analyzer.video import _torchcodec_tensor_to_bgr

    rgb = torch.arange(4 * 5 * 3, dtype=torch.uint8).reshape(4, 5, 3)
    bgr = _torchcodec_tensor_to_bgr(rgb)
    assert bgr.flags["C_CONTIGUOUS"]
    assert np.array_equal(bgr, rgb.numpy()[..., ::-1])


if __name__ == "__main__":
    unittest.main()
