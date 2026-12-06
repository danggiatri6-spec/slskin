"""Sparse per-vertex skin weights for SL Mesh and Bento rigging."""

from __future__ import annotations

from pydantic import BaseModel, Field


class VertexWeightEntry(BaseModel):
    """Bone influences for a single vertex (max 4 in Second Life)."""

    joint_names: list[str] = Field(default_factory=list)
    weights: list[float] = Field(default_factory=list)


class SkinWeightTable(BaseModel):
    """Per-vertex skinning weights table."""

    vertex_count: int = 0
    entries: list[VertexWeightEntry] = Field(default_factory=list)
    bind_shape_matrix: list[float] = Field(
        default_factory=lambda: [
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
    )
