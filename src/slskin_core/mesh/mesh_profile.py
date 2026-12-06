"""SLMeshProfile and MeshValidationReport for M5 Mesh Profile management."""

from __future__ import annotations

from datetime import UTC, datetime
from uuid import uuid4

from pydantic import BaseModel, Field


class MeshValidationReport(BaseModel):
    """Comprehensive geometry, UV, normal, and manifold diagnostics."""

    vertex_count: int
    face_count: int
    has_uvs: bool
    has_normals: bool
    invalid_triangle_count: int = 0
    abnormal_normal_count: int = 0
    out_of_bounds_uv_count: int = 0
    duplicate_vertex_count: int = 0
    non_manifold_edge_count: int = 0
    material_groups: list[str] = Field(default_factory=list)
    is_valid: bool = True
    warnings: list[str] = Field(default_factory=list)


class SLMeshProfile(BaseModel):
    """Versioned metadata profile for an imported SL Avatar mesh."""

    profile_id: str = Field(default_factory=lambda: f"meshprof_{uuid4().hex[:8]}")
    version: str = "1.0.0"
    name: str
    domain: str = "head"  # head | upper_body | lower_body
    source_format: str  # dae | obj
    source_sha256: str
    license_type: str = "custom"  # sl_official | third_party_bento | custom
    is_procedural_proxy: bool = False
    up_axis: str = "Y_UP"
    unit_scale_meters: float = 1.0
    validation: MeshValidationReport
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
