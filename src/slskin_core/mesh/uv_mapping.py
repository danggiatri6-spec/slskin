"""UV mapping metadata for an imported SL Mesh."""

from __future__ import annotations

from pydantic import BaseModel, Field


class MeshUVMapping(BaseModel):
    """Per-mesh UV coordinate range and island summary."""

    domain: str = "head"
    vertex_count: int = 0
    face_count: int = 0
    u_min: float = 0.0
    u_max: float = 1.0
    v_min: float = 0.0
    v_max: float = 1.0
    out_of_bounds_count: int = 0
    island_count: int = 0
    seam_edge_count: int = 0
    notes: list[str] = Field(default_factory=list)
