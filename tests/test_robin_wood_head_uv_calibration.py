import numpy as np

from slskin_core.photo2skin.landmark_detector import FacialLandmarks
from slskin_core.photo2skin.photo_alignment import _build_sl_head_tps_correspondences
from slskin_core.photo2skin.uv_projection import robin_wood_front_face_mask


def _landmarks():
    return FacialLandmarks(
        left_eye=(0.38, 0.38),
        right_eye=(0.62, 0.38),
        nose_tip=(0.50, 0.55),
        mouth_left=(0.43, 0.69),
        mouth_right=(0.57, 0.69),
        chin=(0.50, 0.88),
    )


def test_robin_wood_head_uv_anchors_follow_full_face_layout():
    _, uv = _build_sl_head_tps_correspondences(_landmarks())
    # Control point order: brow pair, eye contours, nose bridge/tip/wings,
    # mouth corners/lips, chin, then four outer-face extents.
    assert np.allclose(uv[9], (0.500, 0.326))  # nose tip
    assert np.allclose(uv[12], (0.426, 0.407))  # left mouth corner
    assert np.allclose(uv[16], (0.500, 0.515))  # chin
    assert np.allclose(uv[17], (0.035, 0.055))  # upper-left face island
    assert np.allclose(uv[25], (0.005, 0.200))  # temple contour anchor


def test_robin_wood_front_face_mask_covers_face_but_not_detached_ears_or_neck():
    mask = robin_wood_front_face_mask(512)
    assert mask.shape == (512, 512)
    assert mask[160, 256] > 0.95  # forehead
    assert mask[280, 256] > 0.95  # nose/mid-face
    assert mask[205, 80] > 0.5  # cheek/temple region
    assert mask[390, 256] == 0.0  # detached lower UV islands
    assert mask[460, 80] == 0.0  # ear island
    assert np.isfinite(mask).all()
