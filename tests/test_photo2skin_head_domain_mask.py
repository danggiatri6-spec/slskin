from types import SimpleNamespace

import numpy as np

from slskin_core.photo2skin.uv_projection import mesh_front_face_uv_mask


def test_combined_native_avatar_mask_uses_head_faces_only():
    uvs = np.array(
        [
            [0.10, 0.10], [0.30, 0.10], [0.20, 0.30],
            [0.65, 0.65], [0.85, 0.65], [0.75, 0.85],
        ],
        dtype=np.float32,
    )
    faces = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int32)
    normals = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (6, 1))
    mesh = SimpleNamespace(
        uvs=uvs,
        faces=faces,
        normals=normals,
        domain_face_ranges={"head": (0, 1), "upper_body": (1, 2)},
        profile=SimpleNamespace(name="sl_native_female"),
    )

    mask = mesh_front_face_uv_mask(mesh, target_size=128)

    assert mask[round((1 - 0.18) * 127), round(0.20 * 127)] > 0.9
    assert mask[round((1 - 0.73) * 127), round(0.75 * 127)] < 0.05


def test_combined_native_avatar_requires_head_face_range():
    mesh = SimpleNamespace(
        uvs=np.array([[0.1, 0.1], [0.3, 0.1], [0.2, 0.3]], dtype=np.float32),
        faces=np.array([[0, 1, 2]], dtype=np.int32),
        normals=np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (3, 1)),
        domain_face_ranges={"upper_body": (0, 1)},
        profile=SimpleNamespace(name="sl_native_female"),
    )

    try:
        mesh_front_face_uv_mask(mesh, target_size=64)
    except ValueError as exc:
        assert "Head face range" in str(exc)
    else:
        raise AssertionError("Combined native avatar without Head range must be rejected")
