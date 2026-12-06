"""Core SLMeshData container uniting topology, UVs, skeleton, weights, and profile."""

from __future__ import annotations

from enum import Enum

import numpy as np
from pydantic import BaseModel

from slskin_core.mesh.mesh_profile import SLMeshProfile
from slskin_core.mesh.skeleton import SkeletonHierarchy
from slskin_core.mesh.skin_weights import SkinWeightTable
from slskin_core.mesh.uv_mapping import MeshUVMapping


class MeshDomain(str, Enum):
    HEAD = "head"
    UPPER_BODY = "upper_body"
    LOWER_BODY = "lower_body"


class CoordinateSystemMeta(BaseModel):
    """Tracks original mesh coordinate system and applied conversion."""

    source_up_axis: str = "Y_UP"
    target_up_axis: str = "Z_UP"
    unit_scale_meters: float = 1.0
    transform_matrix_4x4: list[float] = [
        1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
    ]


class SLMeshData:
    """In-memory SL Mesh asset with NumPy geometry buffers and structured metadata."""

    def __init__(
        self,
        *,
        positions: np.ndarray,
        normals: np.ndarray,
        uvs: np.ndarray,
        faces: np.ndarray,
        material_groups: list[str],
        profile: SLMeshProfile,
        uv_mapping: MeshUVMapping | None = None,
        skeleton: SkeletonHierarchy | None = None,
        skin_weights: SkinWeightTable | None = None,
        coord_meta: CoordinateSystemMeta | None = None,
        scene_nodes: list[str] | None = None,
        domain_face_ranges: dict[str, tuple[int, int]] | None = None,
    ) -> None:
        self.positions = positions.astype(np.float32)
        self.normals = normals.astype(np.float32)
        self.uvs = uvs.astype(np.float32)
        self.faces = faces.astype(np.int32)
        self.material_groups = list(material_groups)
        self.profile = profile
        self.uv_mapping = uv_mapping or MeshUVMapping(
            domain=profile.domain,
            vertex_count=len(positions),
            face_count=len(faces),
        )
        self.skeleton = skeleton or SkeletonHierarchy()
        self.skin_weights = skin_weights or SkinWeightTable(vertex_count=len(positions))
        self.coord_meta = coord_meta or CoordinateSystemMeta(source_up_axis=profile.up_axis)
        self.scene_nodes = list(scene_nodes or [])
        self.domain_face_ranges: dict[str, tuple[int, int]] = dict(domain_face_ranges or {})

    def to_interleaved_vbo(self) -> tuple[np.ndarray, np.ndarray]:
        """Return (N, 8) interleaved float32 array (x,y,z,nx,ny,nz,u,v) and flat int32 indices."""
        n = len(self.positions)
        uv = self.uvs if len(self.uvs) == n else np.zeros((n, 2), dtype=np.float32)
        norms = self.normals if len(self.normals) == n else np.tile([0.0, 0.0, 1.0], (n, 1))
        vbo = np.hstack([self.positions, norms, uv]).astype(np.float32)
        return vbo, self.faces.reshape(-1).astype(np.int32)
