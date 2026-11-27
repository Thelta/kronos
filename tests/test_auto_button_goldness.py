import numpy as np

from kronos_analyzer.burst_sampling import (
    auto_button_goldness,
    frame_auto_goldness,
    load_auto_button_config,
)


def _frame(width, height, bgr, *, patch_bgr=None):
    """Frame filled with ``bgr``; the AUTO region is painted ``patch_bgr`` if given."""
    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[:] = bgr
    if patch_bgr is not None:
        cfg = load_auto_button_config()
        image[
            round(cfg.y_min * height) : round(cfg.y_max * height),
            round(cfg.x_min * width) : round(cfg.x_max * width),
        ] = patch_bgr
    return image


def test_config_loaded_from_data_file():
    cfg = load_auto_button_config()
    assert (cfg.x_min, cfg.x_max, cfg.y_min, cfg.y_max) == (0.901, 0.969, 0.931, 0.972)
    assert cfg.threshold == 40.0


def test_yellow_patch_scores_high():
    # BGR gold: R=240, G=200, B=60 -> (240+200)/2 - 60 = 160
    image = _frame(1920, 1080, (30, 30, 30), patch_bgr=(60, 200, 240))
    assert abs(auto_button_goldness(image) - 160.0) < 1e-3
    assert auto_button_goldness(image) > load_auto_button_config().threshold


def test_grey_patch_scores_near_zero():
    image = _frame(1920, 1080, (30, 30, 30), patch_bgr=(180, 180, 180))
    assert abs(auto_button_goldness(image)) < 1e-3


def test_only_the_region_is_measured_and_scales_to_other_resolutions():
    for width, height in [(1920, 1080), (1280, 720), (2560, 1440)]:
        # Yellow everywhere except the AUTO region, which is grey -> ~0.
        image = _frame(width, height, (0, 200, 240), patch_bgr=(150, 150, 150))
        assert abs(auto_button_goldness(image)) < 1e-3, (width, height)
        # Gold only inside the region on a dark frame -> high.
        image = _frame(width, height, (0, 0, 0), patch_bgr=(60, 200, 240))
        assert abs(auto_button_goldness(image) - 160.0) < 1e-3, (width, height)


def test_frame_helper_uses_image_array_and_handles_missing_pixels():
    class Frame:
        image_array = _frame(1280, 720, (0, 0, 0), patch_bgr=(60, 200, 240))

    class Empty:
        image_array = None
        rgb_tensor = None

    assert abs(frame_auto_goldness(Frame()) - 160.0) < 1e-3
    assert frame_auto_goldness(Empty()) is None


def test_frame_helper_rgb_tensor_matches_bgr_array():
    import torch

    bgr = _frame(1280, 720, (10, 20, 30), patch_bgr=(60, 200, 240))
    rgb = torch.from_numpy(np.ascontiguousarray(bgr[..., ::-1]))

    class Frame:
        image_array = None
        rgb_tensor = rgb

    assert abs(frame_auto_goldness(Frame()) - auto_button_goldness(bgr)) < 1e-3


def test_degenerate_tiny_frame_returns_none():
    assert auto_button_goldness(np.zeros((1, 1, 3), dtype=np.uint8)) is None
