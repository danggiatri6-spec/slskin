"""Save and load SLMeshData bundles (.json metadata + .npz geometry buffers)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from slskin_core.mesh.mesh_model import CoordinateSystemMeta, SLMeshData
from slskin_core.mesh.mesh_profile import SLMeshProfile
from slskin_core.mesh.skeleton import SkeletonHierarchy
from slskin_core.mesh.skin_weights import SkinWeightTable
from slskin_core.mesh.uv_mapping import MeshUVMapping


def save_mesh_bundle(bundle_dir: str | Path, mesh: SLMeshData) -> Path:
    root = Path(bundle_dir)
    root.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        root / "geometry.npz",
        positions=mesh.positions,
        normals=mesh.normals,
        uvs=mesh.uvs,
        faces=mesh.faces,
    )
    meta = {
        "profile": mesh.profile.model_dump(mode="json"),
        "uv_mapping": mesh.uv_mapping.model_dump(mode="json"),
        "skeleton": mesh.skeleton.model_dump(mode="json"),
        "skin_weights": mesh.skin_weights.model_dump(mode="json"),
        "coord_meta": mesh.coord_meta.model_dump(mode="json"),
        "material_groups": mesh.material_groups,
        "scene_nodes": mesh.scene_nodes,
    }
    meta_path = root / "mesh_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta_path


def load_mesh_bundle(bundle_dir: str | Path) -> SLMeshData:
    root = Path(bundle_dir)
    arrays = np.load(root / "geometry.npz")
    meta = json.loads((root / "mesh_meta.json").read_text(encoding="utf-8"))
    return SLMeshData(
        positions=arrays["positions"],
        normals=arrays["normals"],
        uvs=arrays["uvs"],
        faces=arrays["faces"],
        material_groups=meta.get("material_groups", []),
        profile=SLMeshProfile.model_validate(meta["profile"]),
        uv_mapping=MeshUVMapping.model_validate(meta["uv_mapping"]),
        skeleton=SkeletonHierarchy.model_validate(meta["skeleton"]),
        skin_weights=SkinWeightTable.model_validate(meta["skin_weights"]),
        coord_meta=CoordinateSystemMeta.model_validate(meta["coord_meta"]),
        scene_nodes=meta.get("scene_nodes", []),
    )
