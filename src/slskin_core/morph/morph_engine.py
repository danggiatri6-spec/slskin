"""High-level MorphEngine driving real vertex positions, normals, and Undo/Redo."""

from __future__ import annotations

import numpy as np

from slskin_core.morph.morph_blender import blend_morph_positions
from slskin_core.morph.morph_history import MorphHistory
from slskin_core.morph.morph_registry import MorphRegistry, create_builtin_editor_morphs
from slskin_core.morph.morph_target import VertexMorphTarget


def _recompute_vertex_normals(positions: np.ndarray, faces: np.ndarray) -> np.ndarray:
    normals = np.zeros_like(positions, dtype=np.float32)
    tris = faces.reshape(-1, 3)
    v0 = positions[tris[:, 0]]
    v1 = positions[tris[:, 1]]
    v2 = positions[tris[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    for k in range(3):
        np.add.at(normals, tris[:, k], fn)
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    return np.where(
        lengths > 1e-6, normals / np.maximum(lengths, 1e-6), np.array([0, 0, 1], dtype=np.float32)
    )


class MorphEngine:
    """Applies real vertex morphs to a Base Mesh without modifying UVs or skin weights."""

    def __init__(
        self,
        base_positions: np.ndarray,
        faces: np.ndarray,
        mesh_profile_id: str = "generic_editor_test",
    ) -> None:
        self.base_positions = base_positions.astype(np.float32, copy=True)
        self.faces = faces.astype(np.int32, copy=True)
        self.registry = MorphRegistry()
        for target in create_builtin_editor_morphs(self.base_positions, mesh_profile_id).values():
            self.registry.register(target)
        self.history = MorphHistory({mid: 0.0 for mid in self.registry.all_targets()})

    def register_morph(self, target: VertexMorphTarget) -> None:
        self.registry.register(target)
        weights = self.history.current
        weights.setdefault(target.metadata.morph_id, 0.0)
        self.history.push(weights)

    def set_weight(self, morph_id: str, weight: float) -> np.ndarray:
        weights = self.history.current
        target = self.registry.get(morph_id)
        weights[morph_id] = max(target.metadata.min_weight, min(target.metadata.max_weight, weight))
        self.history.push(weights)
        return self.compute_positions()

    def compute_positions(self) -> np.ndarray:
        return blend_morph_positions(
            self.base_positions, self.registry.all_targets(), self.history.current
        )

    def compute_positions_and_normals(self) -> tuple[np.ndarray, np.ndarray]:
        pos = self.compute_positions()
        norms = _recompute_vertex_normals(pos, self.faces)
        return pos, norms

    def undo(self) -> np.ndarray:
        self.history.undo()
        return self.compute_positions()

    def redo(self) -> np.ndarray:
        self.history.redo()
        return self.compute_positions()
