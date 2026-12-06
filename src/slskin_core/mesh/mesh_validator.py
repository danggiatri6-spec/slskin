"""Geometry, normal, UV, duplicate vertex, and non-manifold topology validator."""

from __future__ import annotations

from collections import Counter

import numpy as np

from slskin_core.mesh.mesh_profile import MeshValidationReport


def validate_mesh_topology(
    positions: np.ndarray,
    normals: np.ndarray,
    uvs: np.ndarray,
    faces: np.ndarray,
    material_groups: list[str],
) -> MeshValidationReport:
    """Validate SL mesh geometry, normals, UVs, and manifold edges."""
    if len(positions) == 0 or len(faces) == 0:
        raise ValueError("Mesh contains no vertices or triangle faces.")

    v_count = len(positions)
    invalid_tris = 0
    edge_counts: Counter[tuple[int, int]] = Counter()

    for tri in faces:
        i0, i1, i2 = int(tri[0]), int(tri[1]), int(tri[2])
        if min(i0, i1, i2) < 0 or max(i0, i1, i2) >= v_count or len({i0, i1, i2}) < 3:
            invalid_tris += 1
            continue
        p0, p1, p2 = positions[i0], positions[i1], positions[i2]
        area = 0.5 * float(np.linalg.norm(np.cross(p1 - p0, p2 - p0)))
        if area <= 1e-12:
            invalid_tris += 1
        for a, b in ((i0, i1), (i1, i2), (i2, i0)):
            edge_counts[(min(a, b), max(a, b))] += 1

    non_manifold_edges = sum(1 for c in edge_counts.values() if c > 2)

    has_normals = len(normals) == v_count and v_count > 0
    abnormal_normals = 0
    if has_normals:
        lengths = np.linalg.norm(normals, axis=1)
        abnormal_normals = int(np.sum((lengths < 0.5) | (lengths > 1.5) | np.isnan(lengths)))

    has_uvs = len(uvs) == v_count and v_count > 0
    oob_uvs = 0
    if has_uvs:
        oob_mask = (uvs[:, 0] < 0.0) | (uvs[:, 0] > 1.0) | (uvs[:, 1] < 0.0) | (uvs[:, 1] > 1.0)
        oob_uvs = int(np.sum(oob_mask))

    unique_pos = np.unique(np.round(positions, 6), axis=0)
    dup_verts = int(v_count - len(unique_pos))

    warnings: list[str] = []
    if invalid_tris > 0:
        warnings.append(f"Detected {invalid_tris} invalid/degenerate triangle(s).")
    if abnormal_normals > 0:
        warnings.append(f"Detected {abnormal_normals} abnormal/zero-length normal(s).")
    if oob_uvs > 0:
        warnings.append(f"Detected {oob_uvs} out-of-bounds UV coordinate(s).")
    if non_manifold_edges > 0:
        warnings.append(f"Detected {non_manifold_edges} non-manifold edge(s).")
    if not has_uvs:
        warnings.append("Mesh has no UV coordinates.")

    return MeshValidationReport(
        vertex_count=v_count,
        face_count=int(len(faces)),
        has_uvs=has_uvs,
        has_normals=has_normals,
        invalid_triangle_count=invalid_tris,
        abnormal_normal_count=abnormal_normals,
        out_of_bounds_uv_count=oob_uvs,
        duplicate_vertex_count=dup_verts,
        non_manifold_edge_count=non_manifold_edges,
        material_groups=sorted(set(material_groups)),
        is_valid=(invalid_tris == 0 and has_uvs),
        warnings=warnings,
    )
