"""MorphTarget registry and 7 built-in generic editor test morphs."""

from __future__ import annotations

import numpy as np

from slskin_core.morph.morph_mask import build_spatial_vertex_mask
from slskin_core.morph.morph_target import MorphMetadata, VertexMorphTarget


class MorphRegistry:
    def __init__(self) -> None:
        self._targets: dict[str, VertexMorphTarget] = {}

    def register(self, target: VertexMorphTarget) -> None:
        self._targets[target.metadata.morph_id] = target

    def get(self, morph_id: str) -> VertexMorphTarget:
        return self._targets[morph_id]

    def all_targets(self) -> dict[str, VertexMorphTarget]:
        return dict(self._targets)


def create_builtin_editor_morphs(
    base_positions: np.ndarray,
    mesh_profile_id: str = "generic_editor_test",
) -> dict[str, VertexMorphTarget]:
    """Generate 7 generic editor test morphs (NOT official SL Morph Targets)."""
    is_full_body = len(base_positions) > 0 and float(np.min(base_positions[:, 1])) < -0.90
    if is_full_body:
        specs = [
            (
                "nose_bridge_height", "Nose Bridge Height", "nose",
                (0.0, 0.72, 0.15), 0.12, (0.0, 0.0, 0.03),
            ),
            ("nose_width", "Nose Width", "nose", (0.0, 0.69, 0.15), 0.10, (0.02, 0.0, 0.0)),
            ("jaw_width", "Jaw Width", "jaw", (0.0, 0.60, 0.06), 0.14, (0.03, 0.0, 0.0)),
            (
                "chin_projection", "Chin Projection", "jaw",
                (0.0, 0.58, 0.11), 0.10, (0.0, 0.0, 0.03),
            ),
            ("cheek_volume", "Cheek Volume", "face", (0.0, 0.67, 0.12), 0.14, (0.025, 0.0, 0.015)),
            ("lip_volume", "Lip Volume", "lips", (0.0, 0.63, 0.14), 0.09, (0.0, 0.0, 0.02)),
            (
                "forehead_shape", "Forehead Shape", "face",
                (0.0, 0.80, 0.12), 0.13, (0.0, 0.015, 0.02),
            ),
        ]
    else:
        specs = [
            (
                "nose_bridge_height", "Nose Bridge Height", "nose",
                (0.0, 0.05, 0.65), 0.35, (0.0, 0.0, 0.08),
            ),
            ("nose_width", "Nose Width", "nose", (0.0, -0.05, 0.65), 0.30, (0.05, 0.0, 0.0)),
            ("jaw_width", "Jaw Width", "jaw", (0.0, -0.45, 0.25), 0.55, (0.10, 0.0, 0.0)),
            (
                "chin_projection", "Chin Projection", "jaw",
                (0.0, -0.60, 0.45), 0.35, (0.0, 0.0, 0.09),
            ),
            ("cheek_volume", "Cheek Volume", "face", (0.0, -0.10, 0.50), 0.50, (0.07, 0.0, 0.04)),
            ("lip_volume", "Lip Volume", "lips", (0.0, -0.28, 0.60), 0.28, (0.0, 0.0, 0.06)),
            (
                "forehead_shape", "Forehead Shape", "face",
                (0.0, 0.42, 0.50), 0.45, (0.0, 0.05, 0.06),
            ),
        ]
    out: dict[str, VertexMorphTarget] = {}
    for mid, label, cat, center, radius, axis_delta in specs:
        mask = build_spatial_vertex_mask(base_positions, center, radius)
        deltas = np.zeros_like(base_positions, dtype=np.float32)
        # Symmetric X expansion for width morphs, directional for projection
        if axis_delta[0] != 0.0:
            deltas[:, 0] = np.sign(base_positions[:, 0]) * axis_delta[0]
        deltas[:, 1] = axis_delta[1]
        deltas[:, 2] = axis_delta[2]
        out[mid] = VertexMorphTarget(
            metadata=MorphMetadata(
                morph_id=mid,
                name=label,
                category=cat,
                mesh_profile_id=mesh_profile_id,
                is_official_sl_morph=False,
            ),
            delta_positions=deltas,
            vertex_mask=mask,
        )
    return out
