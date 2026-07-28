from __future__ import annotations

from pathlib import Path

from kronos_analyzer.thumbnail_roster_report import write_thumbnail_roster_report


def test_writes_local_report_with_relative_artifact_paths(tmp_path: Path) -> None:
    output = tmp_path / "debug" / "index.html"
    image_path = tmp_path / "samples" / "video.jpg"
    crop_path = tmp_path / "debug" / "video" / "crops" / "slot.png"
    summary = {
        "input_size": 1280,
        "provider": "cpu",
        "images": [
            {
                "image": str(image_path),
                "image_width": 1280,
                "image_height": 720,
                "overlay_path": str(tmp_path / "debug/video/overlay.jpg"),
                "candidates_overlay_path": str(
                    tmp_path / "debug/video/candidates.jpg"
                ),
                "teams": [
                    {
                        "row_index": 0,
                        "column_index": 0,
                        "slots": [
                            {
                                "slot_index": 0,
                                "state": "recognized",
                                "detection_strength": "anchor",
                                "character_id": "CH0001",
                                "crop_path": str(crop_path),
                                "reference_path": None,
                                "comparison_path": None,
                                "student": {
                                    "student_id": "10001",
                                    "display_name": "Test Student",
                                },
                                "star_state": "yellow_3",
                                "star_color": "yellow",
                                "star_value": 3,
                                "star_confidence": 0.8,
                                "star_margin": 0.6,
                                "star_predictions": [
                                    {
                                        "rank": 1,
                                        "state": "yellow_3",
                                        "probability": 0.8,
                                    }
                                ],
                            }
                        ],
                    }
                ],
            }
        ],
    }

    result = write_thumbnail_roster_report(summary, output)

    html = result.read_text(encoding="utf-8")
    assert result == output
    assert "Thumbnail roster debug" in html
    assert "../samples/video.jpg" in html
    assert "video/crops/slot.png" in html
    assert "Test Student" in html
    assert "star_confidence" in html
    assert "Star probabilities" in html
    assert "https://" not in html


def test_escapes_script_closing_sequence_in_payload(tmp_path: Path) -> None:
    output = tmp_path / "index.html"
    write_thumbnail_roster_report(
        {
            "provider": "</script><script>alert(1)</script>",
            "images": [],
        },
        output,
    )

    html = output.read_text(encoding="utf-8")
    assert "</script><script>alert(1)</script>" not in html
    assert "<\\/script>" in html
