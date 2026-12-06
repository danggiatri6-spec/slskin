"""Conversion helpers for sparse native Linden Binary Mesh morph records."""

from __future__ import annotations

import numpy as np

from slskin_core.mesh.llm_importer import LLMMorphData
from slskin_core.morph.morph_target import MorphMetadata, VertexMorphTarget


def sl_zup_deltas_to_viewer_yup(deltas: np.ndarray) -> np.ndarray:
    """Convert displacement vectors (not points) from SL Z-up to SLSkin Y-up."""
    values = np.asarray(deltas, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] != 3:
        raise ValueError("Morph displacement data must have shape (N, 3).")
    converted = np.empty_like(values)
    converted[:, 0] = -values[:, 1]
    converted[:, 1] = values[:, 2]
    converted[:, 2] = values[:, 0]
    return converted


def build_llm_morph_target(
    morph: LLMMorphData,
    *,
    vertex_count: int,
    mesh_profile_id: str,
    category: str = "face",
    min_weight: float,
    max_weight: float,
) -> VertexMorphTarget:
    """Expand an LLM sparse morph into a validated full-size native morph target.

    The output uses the SLSkin viewer coordinate basis and a binary sparse mask.
    Parameter limits are intentionally not guessed here; avatar_lad controls those.
    """
    if vertex_count <= 0:
        raise ValueError("vertex_count must be positive.")
    if not np.isfinite([min_weight, max_weight]).all() or min_weight > max_weight:
        raise ValueError("Morph parameter limits must be finite and ordered.")
    indices = np.asarray(morph.vertex_indices, dtype=np.int64)
    sparse_deltas = np.asarray(morph.coords_delta, dtype=np.float32)
    if indices.ndim != 1:
        raise ValueError("Morph vertex indices must be one-dimensional.")
    if sparse_deltas.shape != (len(indices), 3):
        raise ValueError("Morph coordinate deltas must have shape (N, 3).")
    if np.any(indices < 0) or np.any(indices >= vertex_count):
        raise ValueError(f"Morph {morph.name!r} contains an out-of-range vertex index.")
    if len(np.unique(indices)) != len(indices):
        raise ValueError(f"Morph {morph.name!r} contains duplicate vertex indices.")
    if not np.isfinite(sparse_deltas).all():
        raise ValueError(f"Morph {morph.name!r} contains non-finite displacement values.")

    dense_deltas = np.zeros((vertex_count, 3), dtype=np.float32)
    mask = np.zeros((vertex_count,), dtype=np.float32)
    dense_deltas[indices] = sl_zup_deltas_to_viewer_yup(sparse_deltas)
    mask[indices] = 1.0
    return VertexMorphTarget(
        metadata=MorphMetadata(
            morph_id=f"sl_llm:{morph.name}",
            name=morph.name.replace("_", " "),
            category=category,
            mesh_profile_id=mesh_profile_id,
            is_official_sl_morph=True,
            min_weight=min_weight,
            max_weight=max_weight,
        ),
        delta_positions=dense_deltas,
        vertex_mask=mask,
    )
