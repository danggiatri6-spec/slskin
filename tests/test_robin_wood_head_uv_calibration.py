import numpy as np

from slskin_core.photo2skin.landmark_detector import FacialLandmarks
from slskin_core.photo2skin.photo_alignment import (
    MESH_ALIGNMENT_ANCHOR_NAMES,
    MeshUVCalibrationProfile,
    _build_sl_head_tps_correspondences,
    build_mesh_alignment_pairs,
    build_photo_alignment_points,
    locate_uv_triangle_barycentric,
    mesh_uv_fingerprint,
)
from slskin_core.photo2skin.uv_projection import (
    mesh_front_face_uv_mask,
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



def test_imported_head_mesh_uses_its_own_uv_buffers():
    class ImportedMesh:
        uvs = np.array([[0.2, 0.2], [0.8, 0.2], [0.5, 0.8]], dtype=np.float32)
        faces = np.array([[0, 1, 2]], dtype=np.int32)
        normals = np.array([[0, 0, 1], [0, 0, 1], [0, 0, 1]], dtype=np.float32)

    mask = mesh_front_face_uv_mask(ImportedMesh(), target_size=96)

    assert mask.shape == (96, 96)
    assert mask[48, 48] > 0.95


def test_imported_head_mesh_does_not_silently_reuse_classic_sl_anchors():
    import pytest
    from PIL import Image

    from slskin_core.photo2skin.photo2skin_pipeline import Photo2SkinPipeline

    pipeline = Photo2SkinPipeline(head_mesh=object())
    with pytest.raises(ValueError, match="mesh-specific"):
        pipeline.run([], Image.new("RGBA", (64, 64)), target_size=64)


def test_mesh_alignment_anchors_resolve_uv_by_barycentric_coordinates():
    class ImportedMesh:
        faces = np.array([[0, 1, 2]], dtype=np.int32)
        uvs = np.array([[0.2, 0.2], [0.8, 0.2], [0.5, 0.8]], dtype=np.float32)

    photo_points = {
        "eye_center_left": (0.3, 0.4),
        "eye_center_right": (0.7, 0.4),
        "nose_tip": (0.5, 0.55),
        "mouth_corner_left": (0.4, 0.7),
        "mouth_corner_right": (0.6, 0.7),
        "chin": (0.5, 0.9),
        "temple_left": (0.1, 0.4),
    }
    anchors = {
        name: (0, (1.0, 0.0, 0.0))
        for name in photo_points
    }
    anchors["eye_center_right"] = (0, (0.0, 1.0, 0.0))

    pairs = build_mesh_alignment_pairs(ImportedMesh(), photo_points, anchors)

    assert np.allclose(pairs[0].uv, (0.2, 0.2), atol=1e-7)
    assert np.allclose(pairs[1].uv, (0.8, 0.2), atol=1e-7)
    assert len(pairs) == 7


def test_mesh_alignment_rejects_invalid_barycentric_weights():
    import pytest

    class ImportedMesh:
        faces = np.array([[0, 1, 2]], dtype=np.int32)
        uvs = np.array([[0.2, 0.2], [0.8, 0.2], [0.5, 0.8]], dtype=np.float32)

    with pytest.raises(ValueError, match="sum to 1"):
        build_mesh_alignment_pairs(
            ImportedMesh(),
            {
                "eye_center_left": (0.3, 0.4),
                "eye_center_right": (0.7, 0.4),
                "nose_tip": (0.5, 0.5),
                "mouth_corner_left": (0.4, 0.7),
                "mouth_corner_right": (0.6, 0.7),
                "chin": (0.5, 0.9),
            },
            {
                "eye_center_left": (0, (1.0, 0.0, 0.0)),
                "eye_center_right": (0, (0.0, 1.0, 0.0)),
                "nose_tip": (0, (0.5, 0.5, 0.5)),
                "mouth_corner_left": (0, (1.0, 0.0, 0.0)),
                "mouth_corner_right": (0, (1.0, 0.0, 0.0)),
                "chin": (0, (1.0, 0.0, 0.0)),
            },
        )


def test_mesh_calibration_profile_is_bound_to_exact_mesh_uv_topology():
    import pytest

    from slskin_core.photo2skin.photo2skin_pipeline import Photo2SkinPipeline

    class ImportedMesh:
        positions = np.array([[0, 0, 0], [1, 0, 0], [0.5, 1, 0]], dtype=np.float32)
        uvs = np.array([[0.2, 0.2], [0.8, 0.2], [0.5, 0.8]], dtype=np.float32)
        faces = np.array([[0, 1, 2]], dtype=np.int32)
        normals = np.array([[0, 0, 1], [0, 0, 1], [0, 0, 1]], dtype=np.float32)

    mesh = ImportedMesh()
    anchors = {
        name: (0, (1.0, 0.0, 0.0))
        for name in (
            "eye_center_left",
            "eye_center_right",
            "nose_tip",
            "mouth_corner_left",
            "mouth_corner_right",
            "chin",
            "temple_left",
            "temple_right",
            "cheek_left",
            "cheek_right",
            "jaw_left",
            "jaw_right",
        )
    }
    profile = MeshUVCalibrationProfile(
        mesh_fingerprint=mesh_uv_fingerprint(mesh),
        anchor_faces=anchors,
    )

    Photo2SkinPipeline(head_mesh=mesh, mesh_calibration=profile)

    changed_mesh = ImportedMesh()
    changed_mesh.uvs = changed_mesh.uvs.copy()
    changed_mesh.uvs[0, 0] = 0.25
    with pytest.raises(ValueError, match="does not match"):
        Photo2SkinPipeline(head_mesh=changed_mesh, mesh_calibration=profile)



def test_photo_alignment_points_include_full_face_contour_controls():
    from slskin_core.photo2skin.photo_alignment import MESH_ALIGNMENT_ANCHOR_NAMES

    points = build_photo_alignment_points(_landmarks())

    assert tuple(points) == MESH_ALIGNMENT_ANCHOR_NAMES
    assert len(points) == 29
    assert "temple_left" in points
    assert "jaw_right" in points



def test_uv_click_resolves_to_mesh_face_and_barycentric_coordinates():
    class ImportedMesh:
        faces = np.array([[0, 1, 2], [1, 3, 2]], dtype=np.int32)
        uvs = np.array(
            [[0.1, 0.1], [0.9, 0.1], [0.1, 0.9], [0.9, 0.9]],
            dtype=np.float32,
        )

    face_index, weights = locate_uv_triangle_barycentric(
        ImportedMesh(), (0.3, 0.3)
    )

    assert face_index == 0
    assert np.allclose(weights, (0.5, 0.25, 0.25), atol=1e-6)


def test_uv_click_prefers_interior_triangle_on_shared_edge():
    class ImportedMesh:
        faces = np.array([[0, 1, 2], [1, 3, 2]], dtype=np.int32)
        uvs = np.array(
            [[0.1, 0.1], [0.9, 0.1], [0.1, 0.9], [0.9, 0.9]],
            dtype=np.float32,
        )

    face_index, weights = locate_uv_triangle_barycentric(
        ImportedMesh(), (0.5, 0.5)
    )

    assert face_index in (0, 1)
    assert np.isclose(sum(weights), 1.0)
    assert min(weights) >= 0.0


def test_uv_click_rejects_points_outside_mesh_uv_islands():
    import pytest

    class ImportedMesh:
        faces = np.array([[0, 1, 2]], dtype=np.int32)
        uvs = np.array(
            [[0.1, 0.1], [0.4, 0.1], [0.1, 0.4]],
            dtype=np.float32,
        )

    with pytest.raises(ValueError, match="No mesh UV triangle"):
        locate_uv_triangle_barycentric(ImportedMesh(), (0.8, 0.8))
