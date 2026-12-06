import numpy as np

from slskin_core.photo2skin.landmark_detector import FacialLandmarks
from slskin_core.photo2skin.photo_alignment import _build_sl_head_tps_correspondences
from slskin_core.photo2skin.uv_projection import (
    rasterize_front_uv_island_mask,
    robin_wood_front_face_mask,
)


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
    assert np.allclose(uv[9], (0.500, 0.326))  # nose tip
    assert np.allclose(uv[12], (0.426, 0.407))  # left mouth corner
    assert np.allclose(uv[16], (0.500, 0.515))  # chin
    assert np.allclose(uv[17], (0.035, 0.055))  # upper-left face island
    assert np.allclose(uv[23], (0.005, 0.200))  # temple contour anchor


def test_front_uv_mask_is_rasterized_from_mesh_triangles_and_normals():
    uvs = np.array(
        [
            [0.20, 0.20], [0.80, 0.20], [0.50, 0.80],
            [0.05, 0.05], [0.25, 0.05], [0.15, 0.25],
        ],
        dtype=np.float32,
    )
    normals = np.array(
        [[0, 0, 1], [0, 0, 1], [0, 0, 1], [0, 0, -1], [0, 0, -1], [0, 0, -1]],
        dtype=np.float32,
    )
    faces = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int32)

    mask = rasterize_front_uv_island_mask(uvs, faces, normals, target_size=128)

    assert mask.shape == (128, 128)
    assert mask[64, 64] > 0.95
    assert mask[110, 19] == 0.0  # back-facing triangle is excluded
    assert np.isfinite(mask).all()


def test_native_sl_head_front_uv_mask_is_loaded_from_real_mesh():
    mask = robin_wood_front_face_mask(256)
    assert mask.shape == (256, 256)
    assert np.isfinite(mask).all()
    assert float(mask.max()) > 0.95
    assert 0.05 < float(np.mean(mask)) < 0.75
