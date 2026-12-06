"""LOD bundle management (High/Medium/Low/Lowest) without fake random triangle deletion."""

from __future__ import annotations

from pydantic import BaseModel

from slskin_core.mesh.mesh_model import SLMeshData


class LODLevelStatus(BaseModel):
    level: str  # High | Medium | Low | Lowest
    status: str  # PROVIDED | NOT_GENERATED
    face_count: int = 0


class LODBundle:
    """Tracks High/Medium/Low/Lowest LOD meshes; never fabricates LODs via random deletion."""

    def __init__(self, high_mesh: SLMeshData) -> None:
        self.levels: dict[str, SLMeshData | None] = {
            "High": high_mesh,
            "Medium": None,
            "Low": None,
            "Lowest": None,
        }

    def set_lod_mesh(self, level: str, mesh: SLMeshData) -> None:
        if level not in self.levels:
            raise ValueError(f"Unknown LOD level: {level}")
        self.levels[level] = mesh

    def status_summary(self) -> list[LODLevelStatus]:
        return [
            LODLevelStatus(
                level=lvl,
                status="PROVIDED" if mesh is not None else "NOT_GENERATED",
                face_count=len(mesh.faces) if mesh is not None else 0,
            )
            for lvl, mesh in self.levels.items()
        ]
