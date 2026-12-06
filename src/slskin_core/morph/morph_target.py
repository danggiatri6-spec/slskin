"""Vertex-level MorphTarget model with delta_positions, vertex_mask, and save/load."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from pydantic import BaseModel


class MorphMetadata(BaseModel):
    morph_id: str
    name: str
    category: str = "face"
    mesh_profile_id: str = "generic_editor_test"
    is_official_sl_morph: bool = False
    min_weight: float = -1.0
    max_weight: float = 1.0


class VertexMorphTarget:
    """Real vertex displacement morph target matching Base Mesh vertex count."""

    def __init__(
        self,
        metadata: MorphMetadata,
        delta_positions: np.ndarray,
        vertex_mask: np.ndarray | None = None,
    ) -> None:
        self.metadata = metadata
        self.delta_positions = delta_positions.astype(np.float32)
        n = len(self.delta_positions)
        self.vertex_mask = (
            vertex_mask.astype(np.float32)
            if vertex_mask is not None
            else np.ones((n,), dtype=np.float32)
        )
        if len(self.vertex_mask) != n:
            raise ValueError("vertex_mask length must match delta_positions length.")

    def save(self, directory: str | Path) -> Path:
        root = Path(directory)
        root.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            root / f"{self.metadata.morph_id}.npz",
            delta_positions=self.delta_positions,
            vertex_mask=self.vertex_mask,
        )
        meta_path = root / f"{self.metadata.morph_id}.json"
        meta_path.write_text(self.metadata.model_dump_json(indent=2), encoding="utf-8")
        return meta_path

    @classmethod
    def load(cls, directory: str | Path, morph_id: str) -> VertexMorphTarget:
        root = Path(directory)
        meta = MorphMetadata.model_validate_json(
            (root / f"{morph_id}.json").read_text(encoding="utf-8")
        )
        arrs = np.load(root / f"{morph_id}.npz")
        return cls(
            metadata=meta,
            delta_positions=arrs["delta_positions"],
            vertex_mask=arrs["vertex_mask"],
        )
