"""UV Island detection, UV Seam analysis, and semantic UV Calibration registry."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from pydantic import BaseModel, Field

HEAD_SEMANTIC_REGIONS = (
    "forehead",
    "left_eye",
    "right_eye",
    "left_eyebrow",
    "right_eyebrow",
    "nose_bridge",
    "left_nose_ala",
    "right_nose_ala",
    "left_cheek",
    "right_cheek",
    "upper_lip",
    "lower_lip",
    "chin",
    "neck",
)

BODY_SEMANTIC_REGIONS = (
    "chest",
    "abdomen",
    "back",
    "left_shoulder",
    "right_shoulder",
    "left_arm",
    "right_arm",
    "left_hand",
    "right_hand",
    "pelvis",
    "left_leg",
    "right_leg",
)


class UVIsland(BaseModel):
    """Connected component of triangles in UV space."""

    island_id: int
    face_indices: list[int] = Field(default_factory=list)
    uv_bounds: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)


class UVSeam(BaseModel):
    """3D mesh edge shared by two faces whose UV coordinates are discontinuous."""

    edge_vertices: tuple[int, int]
    face_a: int
    face_b: int
    uv_a0: tuple[float, float]
    uv_a1: tuple[float, float]
    uv_b0: tuple[float, float]
    uv_b1: tuple[float, float]


class UVIslandDetector:
    """Detects connected UV islands and UV seam edges from mesh faces & UVs."""

    @staticmethod
    def detect_islands(uvs: np.ndarray, faces: np.ndarray, tol: float = 1e-4) -> list[UVIsland]:
        if len(faces) == 0 or len(uvs) == 0:
            return []

        # Map quantized UV coordinate -> faces touching it
        uv_to_faces: dict[tuple[int, int], list[int]] = defaultdict(list)
        q_uvs = np.round(uvs / tol).astype(np.int64)
        for fidx, tri in enumerate(faces):
            for vi in tri:
                key = (int(q_uvs[vi, 0]), int(q_uvs[vi, 1]))
                uv_to_faces[key].append(fidx)

        visited = [False] * len(faces)
        islands: list[UVIsland] = []
        for start in range(len(faces)):
            if visited[start]:
                continue
            stack = [start]
            visited[start] = True
            comp_faces: list[int] = []
            while stack:
                cur = stack.pop()
                comp_faces.append(cur)
                for vi in faces[cur]:
                    key = (int(q_uvs[vi, 0]), int(q_uvs[vi, 1]))
                    for nb in uv_to_faces[key]:
                        if not visited[nb]:
                            visited[nb] = True
                            stack.append(nb)
            verts = faces[comp_faces].reshape(-1)
            u_vals = uvs[verts, 0]
            v_vals = uvs[verts, 1]
            islands.append(
                UVIsland(
                    island_id=len(islands),
                    face_indices=sorted(comp_faces),
                    uv_bounds=(
                        float(np.min(u_vals)),
                        float(np.min(v_vals)),
                        float(np.max(u_vals)),
                        float(np.max(v_vals)),
                    ),
                )
            )
        return islands

    @staticmethod
    def detect_seams(
        positions: np.ndarray,
        uvs: np.ndarray,
        faces: np.ndarray,
        uv_tol: float = 1e-3,
    ) -> list[UVSeam]:
        """Find 3D edges where adjacent faces have split UV coordinates."""
        if len(faces) == 0 or len(uvs) == 0:
            return []
        q_pos = np.round(positions, 5)
        edge_faces: dict[
            tuple[tuple[float, ...], tuple[float, ...]], list[tuple[int, int, int]]
        ] = defaultdict(list)
        for fidx, tri in enumerate(faces):
            for a_idx, b_idx in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
                pa = tuple(float(x) for x in q_pos[a_idx])
                pb = tuple(float(x) for x in q_pos[b_idx])
                key = (pa, pb) if pa <= pb else (pb, pa)
                edge_faces[key].append((fidx, int(a_idx), int(b_idx)))

        seams: list[UVSeam] = []
        for items in edge_faces.values():
            if len(items) == 2:
                (fa, a0, a1), (fb, b0, b1) = items
                uva0, uva1 = uvs[a0], uvs[a1]
                uvb0, uvb1 = uvs[b0], uvs[b1]
                d_same = np.linalg.norm(uva0 - uvb0) + np.linalg.norm(uva1 - uvb1)
                d_flip = np.linalg.norm(uva0 - uvb1) + np.linalg.norm(uva1 - uvb0)
                if min(float(d_same), float(d_flip)) > uv_tol:
                    seams.append(
                        UVSeam(
                            edge_vertices=(a0, a1),
                            face_a=fa,
                            face_b=fb,
                            uv_a0=(float(uva0[0]), float(uva0[1])),
                            uv_a1=(float(uva1[0]), float(uva1[1])),
                            uv_b0=(float(uvb0[0]), float(uvb0[1])),
                            uv_b1=(float(uvb1[0]), float(uvb1[1])),
                        )
                    )
        return seams

    @staticmethod
    def rasterize_island_mask(
        islands: list[UVIsland],
        uvs: np.ndarray,
        faces: np.ndarray,
        width: int,
        height: int,
    ) -> np.ndarray:
        """Rasterize all UV islands into a boolean (H, W) mask."""
        img = Image.new("L", (width, height), 0)
        draw = ImageDraw.Draw(img)
        for isl in islands:
            for fidx in isl.face_indices:
                tri = faces[fidx]
                pts = [
                    (
                        float(uvs[vi, 0]) * (width - 1),
                        (1.0 - float(uvs[vi, 1])) * (height - 1),
                    )
                    for vi in tri
                ]
                draw.polygon(pts, fill=255)
        return np.array(img, dtype=np.uint8) > 0


class UVCalibrationRegion(BaseModel):
    """M5 semantic UV region bound to a specific Mesh Profile."""

    region_id: str
    mesh_profile_id: str
    domain: str = "head"
    uv_polygon: list[tuple[float, float]] = Field(default_factory=list)
    uv_island_ids: list[int] = Field(default_factory=list)
    adjacent_regions: list[str] = Field(default_factory=list)
    seam_edges: list[tuple[int, int]] = Field(default_factory=list)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    calibration_status: str = "UNVERIFIED"


class UVCalibrationProfile(BaseModel):
    """Versioned UV calibration profile with SHA256 integrity."""

    mesh_profile_id: str
    version: str = "1.0.0"
    regions: dict[str, UVCalibrationRegion] = Field(default_factory=dict)
    sha256: str = ""

    def compute_sha256(self) -> str:
        payload = json.dumps(
            self.model_copy(update={"sha256": ""}).model_dump(mode="json"),
            sort_keys=True,
        )
        self.sha256 = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        return self.sha256

    def save(self, path: str | Path) -> Path:
        self.compute_sha256()
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        return out

    @classmethod
    def load(cls, path: str | Path) -> UVCalibrationProfile:
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))


class UVProfileRegistry:
    """Manages isolated UVCalibrationProfiles per Mesh Profile."""

    def __init__(self) -> None:
        self._profiles: dict[str, UVCalibrationProfile] = {}

    def register(self, profile: UVCalibrationProfile) -> None:
        profile.compute_sha256()
        self._profiles[profile.mesh_profile_id] = profile

    def get(self, mesh_profile_id: str) -> UVCalibrationProfile:
        if mesh_profile_id not in self._profiles:
            raise KeyError(f"Unknown UVCalibrationProfile: {mesh_profile_id}")
        return self._profiles[mesh_profile_id]

    @staticmethod
    def create_unverified_for_mesh(
        mesh_profile_id: str, domain: str = "head"
    ) -> UVCalibrationProfile:
        names = HEAD_SEMANTIC_REGIONS if domain == "head" else BODY_SEMANTIC_REGIONS
        regions = {
            rid: UVCalibrationRegion(
                region_id=rid,
                mesh_profile_id=mesh_profile_id,
                domain=domain,
                calibration_status="UNVERIFIED",
                confidence=0.0,
            )
            for rid in names
        }
        prof = UVCalibrationProfile(mesh_profile_id=mesh_profile_id, regions=regions)
        prof.compute_sha256()
        return prof
