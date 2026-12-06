"""Inverse bind 4x4 matrix validation."""

from __future__ import annotations

import numpy as np

from slskin_core.mesh.skeleton import SkeletonHierarchy


def validate_inverse_bind_matrices(skeleton: SkeletonHierarchy) -> list[str]:
    errors: list[str] = []
    for joint in skeleton.joints:
        if len(joint.inverse_bind_matrix) != 16:
            errors.append(f"Joint '{joint.name}' inverse_bind_matrix must have 16 floats.")
            continue
        mat = np.array(joint.inverse_bind_matrix, dtype=np.float32).reshape(4, 4)
        if not np.all(np.isfinite(mat)) or abs(float(np.linalg.det(mat))) < 1e-7:
            errors.append(f"Joint '{joint.name}' inverse_bind_matrix is singular or non-finite.")
    return errors
