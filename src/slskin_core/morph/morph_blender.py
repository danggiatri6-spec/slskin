"""Linear morph target blending: P_final = P_base + sum(weight_i * delta_i)."""

from __future__ import annotations

import numpy as np

from slskin_core.morph.morph_target import VertexMorphTarget


def blend_morph_positions(
    base_positions: np.ndarray,
    morphs: dict[str, VertexMorphTarget],
    weights: dict[str, float],
) -> np.ndarray:
    """Compute P_final = P_base + sum(clamped_weight_i * delta_i * vertex_mask_i)."""
    out = base_positions.astype(np.float32, copy=True)
    for mid, morph in morphs.items():
        w = float(weights.get(mid, 0.0))
        if abs(w) < 1e-6:
            continue
        if len(morph.delta_positions) != len(base_positions):
            raise ValueError(
                f"Morph '{mid}' count {len(morph.delta_positions)} != {len(base_positions)}."
            )
        w = max(morph.metadata.min_weight, min(morph.metadata.max_weight, w))
        out += w * morph.delta_positions * morph.vertex_mask[:, None]
    return out
