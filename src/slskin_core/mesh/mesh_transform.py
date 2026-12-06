"""Coordinate system and unit transformations for SL Mesh import/export."""

from __future__ import annotations

import numpy as np


def transform_mesh_coordinates(
    positions: np.ndarray,
    normals: np.ndarray,
    *,
    source_up: str = "Y_UP",
    target_up: str = "Z_UP",
    unit_scale: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert vertex positions, normals, and return the 4x4 transform matrix.

    Y_UP -> Z_UP rotates +90 deg around X: (x, y, z) -> (x, -z, y).
    Z_UP -> Y_UP rotates -90 deg around X: (x, y, z) -> (x, z, -y).
    """
    mat = np.eye(4, dtype=np.float32)
    if source_up == "Y_UP" and target_up == "Z_UP":
        rot = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float32)
    elif source_up == "Z_UP" and target_up == "Y_UP":
        rot = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=np.float32)
    else:
        rot = np.eye(3, dtype=np.float32)

    mat[:3, :3] = rot * float(unit_scale)
    new_pos = (positions @ (rot.T * float(unit_scale))).astype(np.float32)
    new_norm = (normals @ rot.T).astype(np.float32)
    norms_len = np.linalg.norm(new_norm, axis=1, keepdims=True)
    new_norm = np.where(norms_len > 1e-6, new_norm / np.maximum(norms_len, 1e-6), new_norm)
    return new_pos, new_norm, mat
