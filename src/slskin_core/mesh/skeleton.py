"""Skeleton hierarchy models for SL Mesh import and Bento rigging."""

from __future__ import annotations

from pydantic import BaseModel, Field


class SkeletonJoint(BaseModel):
    """Single joint node in a skeleton hierarchy."""

    name: str
    parent_name: str | None = None
    bind_matrix: list[float] = Field(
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
    inverse_bind_matrix: list[float] = Field(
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


class SkeletonHierarchy(BaseModel):
    """Ordered skeleton joint tree with category classification."""

    skeleton_type: str = Field(
        default="test",
        description="sl_official_bento | third_party_bento | custom | test",
    )
    up_axis: str = "Z_UP"
    joints: list[SkeletonJoint] = Field(default_factory=list)

    def joint_names(self) -> list[str]:
        return [j.name for j in self.joints]
