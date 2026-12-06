from __future__ import annotations

import numpy as np
import pytest

from slskin_core.mesh.mesh_importer import import_obj_mesh


def _write_obj(tmp_path, source: str):
    path = tmp_path / "sample.obj"
    path.write_text(source, encoding="utf-8")
    return path


def test_obj_resolves_negative_vertex_uv_and_normal_indices(tmp_path):
    path = _write_obj(
        tmp_path,
        """
v 0 0 0
v 1 0 0
v 1 1 0
vt 0.1 0.2
vt 0.8 0.2
vt 0.8 0.9
vn 0 0 1
f -3/-3/-1 -2/-2/-1 -1/-1/-1
""".strip(),
    )

    mesh = import_obj_mesh(path)

    np.testing.assert_allclose(
        mesh.positions,
        [[0, 0, 0], [1, 0, 0], [1, 1, 0]],
    )
    np.testing.assert_allclose(
        mesh.uvs,
        [[0.1, 0.2], [0.8, 0.2], [0.8, 0.9]],
    )
    np.testing.assert_array_equal(mesh.faces, [[0, 1, 2]])
    np.testing.assert_allclose(mesh.normals, [[0, 0, 1]] * 3)


def test_obj_accepts_vertex_only_face_tokens(tmp_path):
    path = _write_obj(
        tmp_path,
        """
v 0 0 0
v 1 0 0
v 0 1 0
f 1 2 3
""".strip(),
    )

    mesh = import_obj_mesh(path)

    assert mesh.positions.shape == (3, 3)
    assert mesh.uvs.shape == (0, 2)
    assert mesh.faces.tolist() == [[0, 1, 2]]


def test_obj_rejects_zero_and_out_of_range_optional_indices(tmp_path):
    zero_index = _write_obj(
        tmp_path,
        "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 0 2 3",
    )
    with pytest.raises(ValueError, match="cannot be zero"):
        import_obj_mesh(zero_index)

    invalid_uv = _write_obj(
        tmp_path,
        "v 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nf 1/2 2/1 3/1",
    )
    with pytest.raises(ValueError, match="texture index"):
        import_obj_mesh(invalid_uv)


def test_obj_concave_polygon_ear_clipping_preserves_area(tmp_path):
    path = _write_obj(
        tmp_path,
        """
v 0 0 0
v 2 0 0
v 2 2 0
v 1 1 0
v 0 2 0
f -5 -4 -3 -2 -1
""".strip(),
    )

    mesh = import_obj_mesh(path)

    assert mesh.faces.shape == (3, 3)
    triangle_area = 0.0
    for tri in mesh.faces:
        a, b, c = mesh.positions[tri]
        triangle_area += 0.5 * abs(np.cross(b - a, c - a)[2])
    assert triangle_area == pytest.approx(3.0)
