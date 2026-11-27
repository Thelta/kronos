import tempfile
from pathlib import Path


def test_frame_luma_rows_round_trip_through_finalize():
    import duckdb
    from kronos_analyzer.analysis_store import VideoAnalysisStore
    from test_raid_skills import _artifacts

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "video.duckdb"
        store = VideoAnalysisStore(
            output_path=path, source_video_path="test.mp4", analysis_fps=10,
            artifacts=_artifacts(),
        )
        store.record_frame_luma(2, 33, 80.5)
        store.record_frame_luma(0, 0, 100.0)
        store.record_frame_luma(1, 16, 99.25)
        store.finalize()
        with duckdb.connect(str(path), read_only=True) as db:
            rows = db.execute(
                "select frame_index, video_time_ms, luma from frame_luma order by 1"
            ).fetchall()
        assert rows == [(0, 0, 100.0), (1, 16, 99.25), (2, 33, 80.5)]


def test_frame_luma_auto_goldness_round_trips_and_defaults_to_null():
    import duckdb
    from kronos_analyzer.analysis_store import VideoAnalysisStore
    from test_raid_skills import _artifacts

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "video.duckdb"
        store = VideoAnalysisStore(
            output_path=path, source_video_path="test.mp4", analysis_fps=10,
            artifacts=_artifacts(),
        )
        store.record_frame_luma(0, 0, 100.0, auto_goldness=150.5)
        store.record_frame_luma(1, 16, 99.0, auto_goldness=-3.25)
        store.record_frame_luma(2, 33, 80.5)
        store.finalize()
        with duckdb.connect(str(path), read_only=True) as db:
            rows = db.execute(
                "select frame_index, auto_goldness from frame_luma order by 1"
            ).fetchall()
        assert rows == [(0, 150.5), (1, -3.25), (2, None)]
