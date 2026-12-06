"""Post-export COLLADA DAE re-parse validator."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

from pydantic import BaseModel, Field

from slskin_core.bento.skeleton_validator import validate_skeleton
from slskin_core.mesh.mesh_importer import import_dae_mesh
from slskin_core.sl_export.lod_generator import LODLevelStatus


class DAEValidationReport(BaseModel):
    file_generated: bool
    dae_self_check_passed: bool
    sl_viewer_import_verified: bool = False
    sl_upload_verified: bool = False
    vertex_count: int = 0
    face_count: int = 0
    joint_count: int = 0
    max_influences_per_vertex: int = 0
    weight_sum_ok: bool = False
    uv_complete: bool = False
    lod_statuses: list[LODLevelStatus] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)


def validate_exported_dae(
    dae_path: str | Path,
    *,
    expected_vertex_count: int,
    expected_face_count: int,
    expected_joint_count: int,
    lod_statuses: list[LODLevelStatus] | None = None,
) -> DAEValidationReport:
    """Re-parse the exported DAE file and verify XML, topology, UVs, skeleton, and weights."""
    p = Path(dae_path)
    if not p.exists():
        return DAEValidationReport(
            file_generated=False,
            dae_self_check_passed=False,
            errors=["Exported DAE file does not exist."],
        )

    reloaded = import_dae_mesh(p)
    errors: list[str] = []

    # Independent XML structural checks (accessors, skeleton ref, unit/up_axis)
    tree = ET.parse(p)
    root = tree.getroot()
    ns = f"{root.tag.split('}', 1)[0]}}}" if root.tag.startswith("{") else ""
    if root.find(f".//{ns}asset/{ns}up_axis") is None:
        errors.append("Missing <asset><up_axis> in exported DAE.")
    if root.find(f".//{ns}asset/{ns}unit") is None:
        errors.append("Missing <asset><unit> in exported DAE.")
    for acc in root.findall(f".//{ns}accessor"):
        if int(acc.attrib.get("count", "0")) <= 0 or int(acc.attrib.get("stride", "0")) <= 0:
            errors.append(f"Invalid <accessor> count/stride: {acc.attrib}")
    if expected_joint_count > 0:
        inst_ctrl = root.find(f".//{ns}instance_controller")
        if inst_ctrl is None or inst_ctrl.find(f"{ns}skeleton") is None:
            errors.append("Missing <instance_controller><skeleton> binding in scene.")
    if len(reloaded.positions) != expected_vertex_count:
        errors.append(
            f"Vertex count mismatch: {len(reloaded.positions)} != {expected_vertex_count}"
        )
    if len(reloaded.faces) != expected_face_count:
        errors.append(f"Face count mismatch: {len(reloaded.faces)} != {expected_face_count}")
    if not reloaded.profile.validation.has_uvs:
        errors.append("UV coordinates missing in exported DAE.")
    if reloaded.profile.validation.invalid_triangle_count > 0:
        errors.append("Exported DAE contains invalid triangles.")

    skel_rep = validate_skeleton(reloaded.skeleton)
    if not skel_rep.is_valid:
        errors.append(f"Skeleton validation failed: {skel_rep.model_dump()}")
    if len(reloaded.skeleton.joints) != expected_joint_count:
        errors.append(
            f"Joint count mismatch: {len(reloaded.skeleton.joints)} != {expected_joint_count}"
        )

    max_inf = max((len(e.weights) for e in reloaded.skin_weights.entries), default=0)
    weight_sum_ok = all(
        abs(sum(e.weights) - 1.0) <= 1e-3 for e in reloaded.skin_weights.entries if e.weights
    )
    if max_inf > 4:
        errors.append(f"Vertex exceeds 4 bone influences: {max_inf}")
    if not weight_sum_ok:
        errors.append("Vertex weight sums deviate from 1.0.")

    return DAEValidationReport(
        file_generated=True,
        dae_self_check_passed=(len(errors) == 0),
        sl_viewer_import_verified=False,
        sl_upload_verified=False,
        vertex_count=len(reloaded.positions),
        face_count=len(reloaded.faces),
        joint_count=len(reloaded.skeleton.joints),
        max_influences_per_vertex=max_inf,
        weight_sum_ok=weight_sum_ok,
        uv_complete=reloaded.profile.validation.has_uvs,
        lod_statuses=lod_statuses or [],
        errors=errors,
    )
