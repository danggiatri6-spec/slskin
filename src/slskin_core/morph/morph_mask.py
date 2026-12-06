"""Spatial vertex mask generator for regional morphing."""

from __future__ import annotations

import numpy as np


def build_spatial_vertex_mask(
    base_positions: np.ndarray,
    center: tuple[float, float, float],
    radius: float,
) -> np.ndarray:
    """Build smooth cosine-falloff vertex mask in [0, 1] around `center`."""
    c = np.array(center, dtype=np.float32)
    dist = np.linalg.norm(base_positions - c, axis=1)
    t = np.clip(dist / max(radius, 1e-4), 0.0, 1.0)
    return (0.5 * (1.0 + np.cos(np.pi * t))).astype(np.float32)
