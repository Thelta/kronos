from dataclasses import asdict, replace
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np

from kronos_analyzer.cost_bar_recognition import detect_cost_bar, geometry_from_detection, read_cost_bar_geometry
from kronos_analyzer.cost_gauge_tracker import CostGaugeTracker
from kronos_analyzer.analysis_store import ANALYSIS_STORE_SCHEMA_VERSION
from kronos_analyzer.config import CostGaugeTrackingConfig
from kronos_analyzer.raid import RaidResult
from kronos_analyzer.raid_tracker import RaidTracker
from kronos_analyzer.schemas import OCRDump, OCRLine
from test_cost_bar_recognition import _render_crop


def test_cached_fill_does_not_search_and_preserves_raw_precision():
    image = _render_crop(padding=(20,12,20,12), capacity=10, cost=3.73)
    acquired = detect_cost_bar(image)
    geometry = geometry_from_detection(acquired)
    next_frame = _render_crop(padding=(20,12,20,12), capacity=10, cost=6.27)
    with patch("kronos_analyzer.cost_bar_recognition._fit_geometry", side_effect=AssertionError("searched")):
        result = read_cost_bar_geometry(next_frame, geometry)
    assert result.accepted
    assert abs(result.raw_value-6.27) < .2
    assert result.raw_value != result.value


def test_flash_experiment_flag_parser_and_reduce_clone():
    from kronos_analyzer.cli import build_parser
    from kronos_analyzer.offline_analyzer import _fresh_tracker
    parser = build_parser()
    args = ["analyze-video", "--input", "test.mp4", "--raid-boss", "Binah",
            "--raid-skill-yolo-model", "yolo.onnx", "--raid-skill-model", "skill.onnx",
            "--raid-skill-cache", "cache", "--battle-cost-model", "cost.onnx"]
    assert not parser.parse_args(args).cost_gauge_flash_experiment
    assert parser.parse_args(args + ["--cost-gauge-flash-experiment"]).cost_gauge_flash_experiment
    source = RaidTracker(cost_gauge_tracker=CostGaugeTracker(flash_experiment=True))
    assert _fresh_tracker(source).cost_gauge_tracker.flash_experiment
    assert _fresh_tracker(source, profile_category="raid_extract.prepare").cost_gauge_tracker is None


def test_flash_experiment_applies_to_acquisition_and_cached_reads():
    image = _render_crop(padding=(20,12,20,12), capacity=10, cost=3.73)
    h,w = image.shape[:2]
    dump = OCRDump("test",1,"AUTO",[OCRLine("AUTO",1,[[w-20,0],[w,0],[w,10],[w-20,10]])])
    baseline = detect_cost_bar(image)
    corrected = replace(baseline, raw_value=3.123456789)
    match = {"accepted":True,"proposal":{"crop_xyxy":[0,0,w,h]}}
    tracker = CostGaugeTracker(flash_experiment=True)
    with patch("kronos_analyzer.auto_gauge_matching.match_auto_local", return_value=match), \
         patch("kronos_analyzer.cost_gauge_flash_experiment.read_cost_bar_flash_experiment",
               return_value=(corrected, {"baseline_raw_value": baseline.raw_value, "selected": "positive"})) as reader, \
         patch.object(tracker, "_geometry_support", return_value=(1.0,1.0)):
        tracker.read(image,dump,video_time_ms=0,timer_ms=180000)
        for ms in (200,400):
            raw,evidence = tracker.read(image,dump,video_time_ms=ms,timer_ms=180000-ms)
            assert raw == 3.123456789
            assert evidence["flash_experiment_enabled"] is True
            assert evidence["flash_experiment"]["baseline_raw_value"] == baseline.raw_value
        assert reader.call_count == 2


def test_team_cache_missing_hud_and_reacquisition():
    image = _render_crop(padding=(20,12,20,12), capacity=10, cost=3.73)
    h,w = image.shape[:2]
    dump = OCRDump("test",1,"AUTO",[OCRLine("AUTO",1,[[w-20,0],[w,0],[w,10],[w-20,10]])])
    tracker = CostGaugeTracker(config=CostGaugeTrackingConfig(reacquire_after_misses=2))
    match = {"accepted":True,"proposal":{"crop_xyxy":[0,0,w,h]}}
    with patch("kronos_analyzer.auto_gauge_matching.match_auto_local", return_value=match) as matcher:
        assert tracker.read(image,dump,video_time_ms=-200,timer_ms=180000)[0] is None
        first,evidence = tracker.read(image,dump,video_time_ms=0,timer_ms=179800)
        assert first == evidence["raw_value"]
        assert first != evidence["value"]
        for ms in (100,200):
            value,evidence = tracker.read(image,dump,video_time_ms=ms)
            assert value == first
            assert evidence["method"] == "cached_geometry"
        assert matcher.call_count == 1
        blank = np.zeros_like(image)
        assert tracker.read(blank,dump,video_time_ms=300)[0] is None
        assert tracker.read(blank,dump,video_time_ms=400)[0] is None
        assert tracker.read(image,dump,video_time_ms=500)[1]["issue"] == "acquisition_cooldown"
        assert tracker.read(image,dump,video_time_ms=1100)[0] is not None
        assert matcher.call_count == 2
        raid = RaidTracker(cost_gauge_tracker=tracker)
        raid.reset_scene_epoch()
        assert tracker.read(image,dump,video_time_ms=1200,timer_ms=180000)[0] is None
        assert tracker.read(image,dump,video_time_ms=1400,timer_ms=179800)[0] is not None
        assert matcher.call_count == 3


def test_first_acquisition_waits_for_countdown_not_auto():
    image = np.zeros((40,400,3),dtype=np.uint8)
    dump = OCRDump("test",1,"AUTO",[OCRLine("AUTO",1,[[350,0],[390,0],[390,10],[350,10]])])
    tracker = CostGaugeTracker()
    with patch("kronos_analyzer.auto_gauge_matching.match_auto_local",
               return_value={"accepted":False}) as matcher:
        for index,timer in enumerate((None,180000,180000,None,180000)):
            _, evidence = tracker.read(image,dump,video_time_ms=index*200,timer_ms=timer)
            assert evidence["issue"] == "timer_not_advancing"
        matcher.assert_not_called()
        tracker.read(image,dump,video_time_ms=1000,timer_ms=179800)
        assert matcher.call_count == 1


def test_endpoint_failure_is_diagnostic_only():
    image = _render_crop(padding=(20,12,20,12), capacity=10, cost=3.73)
    tracker = CostGaugeTracker()
    tracker._shape = image.shape[:2]
    tracker._crop = (0,0,image.shape[1],image.shape[0])
    tracker._geometry = geometry_from_detection(detect_cost_bar(image))
    tracker._timer_started = True
    dump = OCRDump("test",0,"",[])
    with patch.object(tracker,"_geometry_support",return_value=(1.0,0.0)):
        for index in range(20):
            raw,evidence = tracker.read(image,dump,video_time_ms=index*200)
            assert raw is not None
            assert evidence["endpoint_support"] == 0.0
            assert evidence["endpoint_check_enabled"] is False
    assert tracker._misses == 0


def test_gauge_runs_only_in_reduce_and_is_reset_with_raid_epoch():
    from kronos_analyzer.offline_analyzer import _fresh_tracker
    source = RaidTracker(cost_gauge_tracker=CostGaugeTracker())
    assert _fresh_tracker(source,profile_category="raid_extract.prepare").cost_gauge_tracker is None
    reduce = _fresh_tracker(source,profile_category="raid_extract.reduce")
    assert reduce.cost_gauge_tracker is not None
    assert reduce.cost_gauge_tracker is not source.cost_gauge_tracker
    dump = OCRDump("test",0,"",[])
    with patch.object(reduce, "_extract_classifier_cost", return_value=RaidResult(None,None,"",cost=3)), \
         patch.object(reduce.cost_gauge_tracker,"read",return_value=(3.123456789012345,{"accepted":True})):
        result = reduce.extract(dump,np.zeros((10,10,3),dtype=np.uint8),None)
    assert result.cost == 3
    assert result.cost_gauge_raw == 3.123456789012345


def test_database_preserves_raw_double_through_normalization_and_reload():
    import duckdb
    from kronos_analyzer.analysis_store import VideoAnalysisStore
    from kronos_analyzer.analysis_reader import load_video_analysis
    from test_raid_skills import _artifacts
    raw = 3.123456789012345
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory)/"video.duckdb"
        store = VideoAnalysisStore(output_path=path,source_video_path="test.mp4",analysis_fps=10,
                                   artifacts=_artifacts())
        store.append_event(frame_index=0,video_time_ms=0,image_name="test",scene="raid",
                           scene_detection={},combined_text="",scene_payload=asdict(
                               RaidResult(100,100,"03:00.000",cost=3,cost_gauge_raw=raw)))
        store.finalize()
        with duckdb.connect(str(path),read_only=True) as db:
            assert db.execute("select cost_gauge_raw, typeof(cost_gauge_raw) from frame_events").fetchone() == (raw,"DOUBLE")
            assert db.execute("select schema_version from analysis_run").fetchone()[0] == ANALYSIS_STORE_SCHEMA_VERSION
        loaded = load_video_analysis(path,use_normalized=False)
        assert loaded.observations[0].raid.cost_gauge_raw == raw


def _cached_tracker(image, **config):
    tracker = CostGaugeTracker(config=CostGaugeTrackingConfig(**config))
    tracker._shape = image.shape[:2]
    tracker._crop = (0,0,image.shape[1],image.shape[0])
    tracker._geometry = geometry_from_detection(detect_cost_bar(image))
    tracker._timer_started = True
    return tracker


def test_weak_separator_support_is_advisory_only_when_a_badge_is_present():
    image = _render_crop(padding=(20,12,20,12), capacity=10, cost=3.73)
    dump = OCRDump("test",0,"",[])
    tracker = _cached_tracker(image)
    with patch.object(tracker,"_geometry_support",return_value=(1.0,1.0)):
        raw,evidence = tracker.read(image,dump,video_time_ms=0,badge_present=True)
        assert raw is not None and evidence["separator_gate"] == "passed"
    with patch.object(tracker,"_geometry_support",return_value=(0.0,0.0)):
        for index in range(30):
            raw,evidence = tracker.read(image,dump,video_time_ms=index*200,badge_present=True)
            assert raw is not None
            assert evidence["separator_support"] == 0.0
            assert evidence["separator_gate"] == "advisory"
        assert tracker._misses == 0 and tracker._geometry is not None
        for badge in (False, None):
            raw,evidence = tracker.read(image,dump,video_time_ms=0,badge_present=badge)
            assert raw is None
            assert evidence["issue"] == "cached_geometry_unverified"
            assert evidence["separator_gate"] == "rejected"
        assert tracker._misses == 2


def test_a_lattice_never_seen_at_full_support_stays_gated_even_with_a_badge():
    image = _render_crop(padding=(20,12,20,12), capacity=10, cost=3.73)
    tracker = _cached_tracker(image, reacquire_after_misses=3)
    with patch.object(tracker,"_geometry_support",return_value=(0.0,0.0)):
        for index in range(3):
            raw,evidence = tracker.read(image,OCRDump("test",0,"",[]),video_time_ms=index*200,badge_present=True)
            assert raw is None and evidence["separator_gate"] == "rejected"
    assert tracker._geometry is None and not tracker._verified


def test_missing_badge_keeps_dropping_unverified_geometry():
    image = _render_crop(padding=(20,12,20,12), capacity=10, cost=3.73)
    dump = OCRDump("test",0,"",[])
    tracker = _cached_tracker(image, reacquire_after_misses=3)
    with patch.object(tracker,"_geometry_support",return_value=(0.0,0.0)):
        for index in range(3):
            tracker.read(image,dump,video_time_ms=index*200,badge_present=False)
    assert tracker._geometry is None


def test_advisory_separator_support_can_be_disabled():
    image = _render_crop(padding=(20,12,20,12), capacity=10, cost=3.73)
    tracker = _cached_tracker(image, separator_support_advisory_with_badge=False)
    tracker._verified = True
    with patch.object(tracker,"_geometry_support",return_value=(0.0,0.0)):
        raw,evidence = tracker.read(image,OCRDump("test",0,"",[]),video_time_ms=0,badge_present=True)
    assert raw is None and evidence["separator_gate"] == "rejected"


def test_raid_tracker_reports_badge_presence_to_the_gauge():
    from kronos_analyzer.offline_analyzer import _fresh_tracker
    source = RaidTracker(cost_gauge_tracker=CostGaugeTracker())
    reduce = _fresh_tracker(source,profile_category="raid_extract.reduce")
    dump = OCRDump("test",0,"",[])
    for cost, expected in ((3, True), (None, False)):
        with patch.object(reduce, "_extract_classifier_cost", return_value=RaidResult(None,None,"",cost=cost)), \
             patch.object(reduce.cost_gauge_tracker,"read",return_value=(1.0,{"accepted":True})) as read:
            reduce.extract(dump,np.zeros((10,10,3),dtype=np.uint8),None)
        assert read.call_args.kwargs["badge_present"] is expected


def _shift_case(shift_px, **config):
    """A cached tracker plus a frame whose bar sits ``shift_px`` to the right of it."""
    base = _render_crop(padding=(20,12,20,12), capacity=10, cost=8.5)
    tracker = _cached_tracker(base, **config)
    moved = _render_crop(padding=(20+shift_px,12,20-shift_px,12), capacity=10, cost=8.5)
    return tracker, moved


def test_cached_lattice_follows_a_small_shift_of_the_bar():
    tracker, moved = _shift_case(3, geometry_shift_interval_ms=1000)
    before = tracker._geometry
    dump = OCRDump("test",0,"",[])
    with patch.object(tracker,"_geometry_support",return_value=(1.0,1.0)):
        _, first = tracker.read(moved,dump,video_time_ms=0,badge_present=True)
        assert "geometry_shift_px" not in first  # the interval starts at the first cached frame
        _, due = tracker.read(moved,dump,video_time_ms=1000,badge_present=True)
    assert abs(due["geometry_shift_px"] - 3.0) < 1.0
    after = tracker._geometry
    assert abs((after.left - before.left) - due["geometry_shift_px"]) < 1e-9
    assert abs((after.right - before.right) - due["geometry_shift_px"]) < 1e-9
    assert (after.pitch, after.capacity) == (before.pitch, before.capacity)


def test_a_shift_beyond_the_limit_or_without_visible_separators_changes_nothing():
    # 3 px is more than 0.05 of a 38 px segment
    tracker, moved = _shift_case(3, geometry_shift_interval_ms=1000, geometry_shift_limit=0.05)
    before = tracker._geometry
    assert tracker._shift_geometry(moved) == 0.0 and tracker._geometry is before
    assert tracker._shift_geometry(np.zeros_like(moved)) == 0.0 and tracker._geometry is before


def test_shift_waits_for_matching_separators_and_can_be_disabled():
    dump = OCRDump("test",0,"",[])
    for support, interval in ((0.0, 1000), (1.0, 0)):
        tracker, moved = _shift_case(3, geometry_shift_interval_ms=interval)
        tracker._verified = True
        with patch.object(tracker,"_geometry_support",return_value=(support,1.0)), \
             patch.object(tracker,"_shift_geometry",side_effect=AssertionError("shifted")):
            tracker.read(moved,dump,video_time_ms=0,badge_present=True)
            tracker.read(moved,dump,video_time_ms=60000,badge_present=True)
