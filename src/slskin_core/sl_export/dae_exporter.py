"""High-level Second Life Bento DAE exporter."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np

from slskin_core.bento.skeleton_validator import validate_skeleton
from slskin_core.bento.weight_processor import process_skin_weights
from slskin_core.mesh.mesh_model import SLMeshData
from slskin_core.mesh.skeleton import SkeletonHierarchy
from slskin_core.sl_export.collada_writer import write_collada_dae
from slskin_core.sl_export.coordinate_converter import convert_mesh_for_sl_export
from slskin_core.sl_export.dae_validator import DAEValidationReport, validate_exported_dae
from slskin_core.sl_export.lod_generator import LODBundle


def _transform_skeleton_matrices(
    skeleton: SkeletonHierarchy, transform_4x4: np.ndarray
) -> SkeletonHierarchy:
    """Apply coordinate conversion M @ mat @ M^-1 to joint bind & inverse_bind matrices."""
    if np.allclose(transform_4x4, np.eye(4, dtype=np.float32)):
        return skeleton
    inv_m = np.linalg.inv(transform_4x4)
    out_skel = copy.deepcopy(skeleton)
    out_skel.up_axis = "Z_UP"
    for joint in out_skel.joints:
        b = np.array(joint.bind_matrix, dtype=np.float32).reshape(4, 4)
        ibm = np.array(joint.inverse_bind_matrix, dtype=np.float32).reshape(4, 4)
        joint.bind_matrix = (transform_4x4 @ b @ inv_m).reshape(-1).tolist()
        joint.inverse_bind_matrix = (transform_4x4 @ ibm @ inv_m).reshape(-1).tolist()
    return out_skel


def export_bento_dae(
    mesh: SLMeshData,
    output_path: str | Path,
    *,
    zero_weight_policy: str = "assign_root",
    lod_bundle: LODBundle | None = None,
) -> tuple[Path, DAEValidationReport]:
    """Validate, convert coordinates, normalize weights, write DAE, and run self-check."""
    if len(mesh.positions) == 0 or len(mesh.faces) == 0:
        raise ValueError("Cannot export empty mesh.")
    if not mesh.profile.validation.has_uvs:
        raise ValueError("Cannot export mesh without UV coordinates.")

    skel_rep = validate_skeleton(mesh.skeleton)
    if not skel_rep.is_valid:
        raise ValueError(f"Skeleton validation failed: {skel_rep.model_dump()}")

    norm_weights, w_rep = process_skin_weights(
        mesh.skin_weights, mesh.skeleton, zero_weight_policy=zero_weight_policy
    )
    if not w_rep.is_valid:
        raise ValueError(f"Skin weight validation failed: {w_rep.model_dump()}")

    pos_sl, norm_sl, xform_4x4 = convert_mesh_for_sl_export(mesh, target_up="Z_UP", unit_scale=1.0)
    skel_sl = _transform_skeleton_matrices(mesh.skeleton, xform_4x4)
    out = write_collada_dae(
        output_path,
        mesh_name=mesh.profile.name,
        positions=pos_sl,
        normals=norm_sl,
        uvs=mesh.uvs,
        faces=mesh.faces,
        skeleton=skel_sl,
        skin_weights=norm_weights,
        material_name=mesh.material_groups[0] if mesh.material_groups else "sl_skin_mat",
        up_axis="Z_UP",
    )

    lod = lod_bundle or LODBundle(mesh)
    report = validate_exported_dae(
        out,
        expected_vertex_count=len(pos_sl),
        expected_face_count=len(mesh.faces),
        expected_joint_count=len(skel_sl.joints),
        lod_statuses=lod.status_summary(),
    )
    if not report.dae_self_check_passed:
        raise ValueError(f"Exported DAE failed self-check: {report.errors}")
    return out, report
