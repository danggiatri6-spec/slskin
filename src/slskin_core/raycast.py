"""3D ray-triangle intersection and UV barycentric interpolation for 3D surface painting."""

from __future__ import annotations

import numpy as np

from slskin_core.creator import SurfacePoint3D, UVCoordinate2D


def unproject_screen_ray(
    x: float,
    y: float,
    width: int,
    height: int,
    mvp: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute world/model-space ray (origin, direction) from screen pixel (x, y).

    `mvp` is the row-major 4x4 projection * view matrix.
    """
    ndc_x = (2.0 * x / max(width, 1)) - 1.0
    ndc_y = 1.0 - (2.0 * y / max(height, 1))
    inv_mvp = np.linalg.inv(mvp)

    near_clip = np.array([ndc_x, ndc_y, -1.0, 1.0], dtype=np.float64)
    far_clip = np.array([ndc_x, ndc_y, 1.0, 1.0], dtype=np.float64)

    near_world = inv_mvp @ near_clip
    far_world = inv_mvp @ far_clip
    near_world = near_world[:3] / near_world[3]
    far_world = far_world[:3] / far_world[3]

    direction = far_world - near_world
    norm = np.linalg.norm(direction)
    if norm > 1e-9:
        direction = direction / norm
    return near_world.astype(np.float32), direction.astype(np.float32)


def ray_mesh_intersect(
    ray_origin: np.ndarray,
    ray_dir: np.ndarray,
    vertices: np.ndarray,
    indices: np.ndarray,
) -> SurfacePoint3D | None:
    """Vectorized Moller-Trumbore ray-triangle intersection over indexed mesh.

    `vertices`: shape (N, 8) -> (x, y, z, nx, ny, nz, u, v).
    `indices`: shape (3*M,) triangle vertex indices.
    Returns closest `SurfacePoint3D` with barycentric-interpolated UV, or None.
    """
    tris = indices.reshape(-1, 3)
    v0 = vertices[tris[:, 0], :3]
    v1 = vertices[tris[:, 1], :3]
    v2 = vertices[tris[:, 2], :3]

    e1 = v1 - v0
    e2 = v2 - v0
    pvec = np.cross(ray_dir, e2)
    det = np.einsum("ij,ij->i", e1, pvec)

    eps = 1e-6
    valid = np.abs(det) > eps
    if not np.any(valid):
        return None

    inv_det = np.zeros_like(det)
    inv_det[valid] = 1.0 / det[valid]

    tvec = ray_origin - v0
    u_bary = np.einsum("ij,ij->i", tvec, pvec) * inv_det
    valid &= (u_bary >= 0.0) & (u_bary <= 1.0)

    qvec = np.cross(tvec, e1)
    v_bary = np.einsum("ij,j->i", qvec, ray_dir) * inv_det
    valid &= (v_bary >= 0.0) & (u_bary + v_bary <= 1.0)

    t_hit = np.einsum("ij,ij->i", e2, qvec) * inv_det
    valid &= t_hit > eps

    if not np.any(valid):
        return None

    hit_indices = np.where(valid)[0]
    best_local = int(np.argmin(t_hit[hit_indices]))
    face_idx = int(hit_indices[best_local])

    w1 = float(u_bary[face_idx])
    w2 = float(v_bary[face_idx])
    w0 = 1.0 - w1 - w2

    i0, i1, i2 = tris[face_idx]
    p = w0 * vertices[i0, :3] + w1 * vertices[i1, :3] + w2 * vertices[i2, :3]
    n = w0 * vertices[i0, 3:6] + w1 * vertices[i1, 3:6] + w2 * vertices[i2, 3:6]
    n_norm = np.linalg.norm(n)
    if n_norm > 1e-6:
        n = n / n_norm
    uv = w0 * vertices[i0, 6:8] + w1 * vertices[i1, 6:8] + w2 * vertices[i2, 6:8]

    return SurfacePoint3D(
        x=float(p[0]),
        y=float(p[1]),
        z=float(p[2]),
        nx=float(n[0]),
        ny=float(n[1]),
        nz=float(n[2]),
        uv=UVCoordinate2D(
            u=max(0.0, min(1.0, float(uv[0]))),
            v=max(0.0, min(1.0, float(uv[1]))),
        ),
        face_index=face_idx,
    )
