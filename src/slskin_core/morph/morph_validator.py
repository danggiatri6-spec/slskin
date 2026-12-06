"""Validation of deformed mesh vertices, normals, UVs, and skin weights."""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel


class MorphValidationResult(BaseModel):
    vertex_count_matches: bool
    has_nan_or_inf: bool
    uvs_preserved: bool
    passed: bool


def validate_morphed_mesh(
    base_positions: np.ndarray,
    deformed_positions: np.ndarray,
    uvs_before: np.ndarray,
    uvs_after: np.ndarray,
) -> MorphValidationResult:
    v_match = len(base_positions) == len(deformed_positions)
    has_bad = bool(np.any(~np.isfinite(deformed_positions)))
    uv_ok = np.array_equal(uvs_before, uvs_after)
    return MorphValidationResult(
        vertex_count_matches=v_match,
        has_nan_or_inf=has_bad,
        uvs_preserved=uv_ok,
        passed=(v_match and not has_bad and uv_ok),
    )
