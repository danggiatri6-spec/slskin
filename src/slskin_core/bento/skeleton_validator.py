"""Skeleton hierarchy validator: duplicates, missing parents, cycles, and matrices."""

from __future__ import annotations

from pydantic import BaseModel, Field

from slskin_core.bento.bind_pose import validate_bind_pose_matrices
from slskin_core.bento.inverse_bind import validate_inverse_bind_matrices
from slskin_core.mesh.skeleton import SkeletonHierarchy


class SkeletonValidationReport(BaseModel):
    joint_count: int
    skeleton_type: str
    duplicate_joints: list[str] = Field(default_factory=list)
    missing_parents: list[str] = Field(default_factory=list)
    has_cycle: bool = False
    matrix_errors: list[str] = Field(default_factory=list)
    is_valid: bool = True


def validate_skeleton(skeleton: SkeletonHierarchy) -> SkeletonValidationReport:
    seen: set[str] = set()
    dups: list[str] = []
    for j in skeleton.joints:
        if j.name in seen:
            dups.append(j.name)
        seen.add(j.name)

    missing_parents = [
        f"{j.name}->{j.parent_name}"
        for j in skeleton.joints
        if j.parent_name is not None and j.parent_name not in seen
    ]

    parent_map = {j.name: j.parent_name for j in skeleton.joints}
    has_cycle = False
    for j in skeleton.joints:
        visited: set[str] = set()
        cur: str | None = j.name
        while cur is not None:
            if cur in visited:
                has_cycle = True
                break
            visited.add(cur)
            cur = parent_map.get(cur)
        if has_cycle:
            break

    mat_errors = validate_bind_pose_matrices(skeleton) + validate_inverse_bind_matrices(skeleton)
    is_valid = not dups and not missing_parents and not has_cycle and not mat_errors
    return SkeletonValidationReport(
        joint_count=len(skeleton.joints),
        skeleton_type=skeleton.skeleton_type,
        duplicate_joints=dups,
        missing_parents=missing_parents,
        has_cycle=has_cycle,
        matrix_errors=mat_errors,
        is_valid=is_valid,
    )
