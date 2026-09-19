"""Read local discovery metadata and publish only observed score evidence."""
from pathlib import Path
import logging
import sqlite3

logger = logging.getLogger(__name__)
DEFAULT_DISCOVERY_PATH = Path(__file__).resolve().parents[2] / "outputs/video-discovery/discovery.sqlite3"


def load_discovery_metadata(path=None):
    source = Path(path) if path is not None else DEFAULT_DISCOVERY_PATH
    if not source.is_file():
        return {}
    with sqlite3.connect(source.resolve().as_uri() + "?mode=ro", uri=True) as connection:
        return {str(video): (str(title or ""), str(description or ""), str(channel_id or ""), str(channel_name or ""))
                for video, title, description, channel_id, channel_name in connection.execute(
                    "SELECT video_id,title,description,channel_id,channel_title FROM videos")}


def add_video_metadata(db, video_id, metadata, loaded, groups):
    from .video_discovery import extract_title_points
    def warn(field, message):
        db.execute("INSERT INTO export_warnings VALUES (?,?,?)", [video_id, field, message])
        logger.warning("Export %s: %s", video_id, message)
    title, description, channel_id, channel_name = metadata.get(video_id, ("", "", "", ""))
    if not channel_id.strip():
        warn("channel_id", "Channel ID missing from discovery metadata")
    if not channel_name.strip():
        warn("channel_name", "Channel name missing from discovery metadata")
    if channel_id.strip() and channel_name.strip():
        db.execute("INSERT INTO video_channels VALUES (?,?,?)", [video_id, channel_id, channel_name])
    if description.strip():
        db.execute("INSERT INTO video_descriptions VALUES (?,?)", [video_id, description])
    else:
        warn("description", "Description missing from discovery metadata")
    title_text = extract_title_points(title)
    title_score = int(title_text) if title_text is not None else None
    if title_score is not None:
        db.execute("INSERT INTO title_scores VALUES (?,?)", [video_id, title_score])
    else:
        warn("title_score", "No full numeric score found in the title; exact comparison unavailable")
    main_scores = []
    for sequence_id, group in groups.items():
        if len({row[0]["resolved_sequence_kind"] for row in group}) != 1:
            continue
        frames = {row[2].result_frame_index for row in group if row[2].result_frame_index is not None}
        found = []
        for observation in loaded.observations:
            result = observation.result
            if observation.frame_index not in frames or result is None or result.ranking_point is None:
                continue
            score = int(result.ranking_point)
            db.execute("INSERT INTO observed_scores VALUES (?,?,?,?,?)", [
                video_id, sequence_id, observation.frame_index, observation.video_time_ms, score])
            found.append(score)
        if group[0][0]["resolved_sequence_kind"] == "main":
            main_scores.extend(found)
            if not found:
                warn("observed_score", f"No observed result score for main sequence {sequence_id}")
    if title_score is not None and main_scores and title_score not in main_scores:
        warn("score_mismatch", f"Title score {title_score:,} differs from observed main scores: "
             + ", ".join(f"{score:,}" for score in sorted(set(main_scores))))
