import importlib.util
import sys
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "star_debug_report", Path(__file__).resolve().parents[1] / "tools" / "star_debug_report.py")
report = importlib.util.module_from_spec(_spec)
sys.modules["star_debug_report"] = report
_spec.loader.exec_module(report)


def test_yellow_five_matches_blue_truth_only():
    assert report.star_matches("blue_3", "yellow_5")
    assert report.star_matches("blue_3", "blue_3")
    assert not report.star_matches("yellow_4", "yellow_5")
    assert not report.star_matches("blue_3", "unknown")


def test_decide_uses_cutoff_for_unknown_and_best_readable_state_otherwise():
    probabilities = [0.0] * 11
    probabilities[7], probabilities[10] = 0.35, 0.6
    assert report.decide(probabilities, 0.5) == "unknown"
    assert report.decide(probabilities, 0.7) == "blue_3"
    assert report.decide([0.1] * 9 + [0.2], 0.5) == "blue_5"  # 10-state readers have no unknown slot


def test_box_geometry():
    box = (0.5, 0.5, 0.2, 0.2)
    assert abs(report.box_iou(box, box) - 1.0) < 1e-9
    assert report.box_iou(box, (0.9, 0.9, 0.1, 0.1)) == 0.0
    assert abs(report.box_iou(box, (0.6, 0.5, 0.2, 0.2)) - (0.1 * 0.2) / (0.08 - 0.02)) < 1e-9
    assert abs(report.centre_offset((0.53, 0.54, 0.2, 0.2), (0.5, 0.5, 0.1, 0.1)) - 0.5) < 1e-9


def test_dominance_bands_and_path_remap():
    assert report.dominance_band(0.55) == (0.5, 0.6)
    assert report.dominance_band(1.0) == (0.9, 1.01)
    assert report.remap(r"D:\projects\kronos\samples\a.jpg", [(r"D:\projects\kronos", r"F:\projects\kronos")]) == \
        r"F:\projects\kronos\samples\a.jpg"
    assert report.remap("C:/x.jpg", [(r"D:\projects\kronos", "F:")]) == "C:/x.jpg"
