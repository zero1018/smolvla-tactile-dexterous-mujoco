import numpy as np

from dexvla_mujoco.targeting import ColorTargetSelector, TargetSelection


def test_target_selection_clips_bbox():
    selection = TargetSelection("x", (-5, -4, 30, 40)).clipped(20, 10)
    assert selection.bbox_xyxy == (0, 0, 20, 10)


def test_color_selector_finds_red_pixels():
    image = np.zeros((10, 12, 3), dtype=np.uint8)
    image[3:7, 4:9, 0] = 200
    result = ColorTargetSelector().select(image, "pick it")
    assert result.bbox_xyxy == (4, 3, 9, 7)
