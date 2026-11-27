from __future__ import annotations

import json
from pathlib import Path

from kronos_analyzer.inference_layers import Detection
from kronos_analyzer.ui_frame_routing import RoutingPolicy, route_ui_frame


def _policy() -> RoutingPolicy:
    return RoutingPolicy.load(Path(__file__).parents[1] / "config/ui_frame_routing.sample.json")


def _detect(name, box=(0.0, 0.0, 1.0, 1.0)):
    return Detection(*box, 1.0, 0, name)


def test_start_skill_cards_go_only_to_popup_reader_and_occluded_panes_are_skipped():
    rows = json.loads((Path(__file__).parent / "fixtures/ui_frame_routing_s91.json").read_text())
    detections = [_detect(name, box) for name, *box in rows["E4JiwNlcVoY_666.png"]]
    detections.append(_detect("formation_pane", (0.18, 0.48, 0.25, 0.55)))
    visible_pane = _detect("formation_pane", (0.81, 0.48, 0.92, 0.55))
    detections.append(visible_pane)
    result = route_ui_frame(list(reversed(detections)), _policy())
    assert result.scene == "character_select"
    assert [job.detection for job in result.scene_inputs] == [visible_pane]
    assert len(result.panels) == 1
    assert [job.reader for job in result.panels[0].inputs] == ["start_skill_card"] * 5
    assert [job.detection.x1 for job in result.panels[0].inputs] == [0.231, 0.29, 0.348, 0.403, 0.461]

    without_strip = [detection for detection in detections if detection.class_name != "start_skill_selection"]
    assert route_ui_frame(without_strip, _policy()).panels[0].inputs == ()


def test_confirmation_does_not_take_over_underlying_scene_or_feed_hidden_panel_reader():
    detections = [
        _detect("confirmation_panel", (0.35, 0.25, 0.7, 0.75)),
        _detect("pause_panel", (0.15, 0.1, 0.85, 0.9)),
        _detect("raid_clock", (0.9, 0.0, 1.0, 0.1)),
    ]
    result = route_ui_frame(detections, _policy())
    assert result.scene == "raid"
    assert result.scene_suspended
    assert result.scene_inputs == ()
    assert [panel.detection.class_name for panel in result.panels] == ["pause_panel", "confirmation_panel"]

    detections[1] = _detect("squad_info_panel", (0.15, 0.1, 0.85, 0.9))
    detections.extend([
        _detect("raid_student_portrait", (0.4, 0.3, 0.5, 0.4)),
        _detect("raid_student_portrait", (0.73, 0.3, 0.8, 0.4)),
    ])
    result = route_ui_frame(detections, _policy())
    assert [job.detection for job in result.panels[0].inputs] == [detections[-1]]


def test_loading_blocker_wins_even_with_raid_ui_in_tip():
    result = route_ui_frame([
        _detect("loading_tip_panel"), _detect("boss_hud"), _detect("raid_clock"),
    ], _policy())
    assert result.scene is None
    assert result.blocker == "loading_tip_panel"
    assert result.scene_inputs == ()


def test_overlapping_panels_at_same_layer_do_not_read_their_shared_area():
    result = route_ui_frame([
        _detect("squad_info_panel", (0.15, 0.1, 0.85, 0.9)),
        _detect("other_modal", (0.35, 0.25, 0.7, 0.75)),
        _detect("raid_student_portrait", (0.4, 0.3, 0.5, 0.4)),
    ], _policy())
    assert result.scene == "character_select"
    assert len(result.panels) == 2
    assert all(panel.inputs == () for panel in result.panels)
