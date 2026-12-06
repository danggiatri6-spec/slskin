"""Bind pose 4x4 matrix validation."""

from __future__ import annotations

import numpy as np

from slskin_core.mesh.skeleton import SkeletonHierarchy


def validate_bind_pose_matrices(skeleton: SkeletonHierarchy) -> list[str]:
    errors: list[str] = []
    for joint in skeleton.joints:
        if len(joint.bind_matrix) != 16:
            errors.append(f"Joint '{joint.name}' bind_matrix must have 16 floats.")
            continue
        mat = np.array(joint.bind_matrix, dtype=np.float32).reshape(4, 4)
        if not np.all(np.isfinite(mat)) or abs(float(np.linalg.det(mat))) < 1e-7:
            errors.append(f"Joint '{joint.name}' bind_matrix is singular or non-finite.")
    return errors
