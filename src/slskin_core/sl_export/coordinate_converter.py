"""Coordinate & unit conversion for Second Life DAE export (Z_UP, meters)."""

from __future__ import annotations

import numpy as np

from slskin_core.mesh.mesh_model import SLMeshData
from slskin_core.mesh.mesh_transform import transform_mesh_coordinates


def convert_mesh_for_sl_export(
    mesh: SLMeshData,
    *,
    target_up: str = "Z_UP",
    unit_scale: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Transform vertex positions and normals to SL target coordinates and meters."""
    return transform_mesh_coordinates(
        mesh.positions,
        mesh.normals,
        source_up=mesh.coord_meta.source_up_axis,
        target_up=target_up,
        unit_scale=unit_scale,
    )
