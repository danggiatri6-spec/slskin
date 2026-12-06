"""Built-in parametric Female & Male SL-proportioned humanoid body+head proxy meshes."""

from __future__ import annotations

import math
from typing import Literal

import numpy as np

from slskin_core.bento.bento_skeleton import create_test_bento_skeleton
from slskin_core.mesh.mesh_model import SLMeshData
from slskin_core.mesh.mesh_profile import SLMeshProfile
from slskin_core.mesh.mesh_validator import validate_mesh_topology
from slskin_core.mesh.skin_weights import SkinWeightTable, VertexWeightEntry

AvatarGender = Literal["female", "male"]


def _recompute_normals(positions: np.ndarray, faces: np.ndarray) -> np.ndarray:
    normals = np.zeros_like(positions, dtype=np.float32)
    tris = faces.reshape(-1, 3)
    v0 = positions[tris[:, 0]]
    v1 = positions[tris[:, 1]]
    v2 = positions[tris[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    for k in range(3):
        np.add.at(normals, tris[:, k], fn)
    lens = np.linalg.norm(normals, axis=1, keepdims=True)
    return np.where(
        lens > 1e-6, normals / np.maximum(lens, 1e-6), np.array([0.0, 0.0, 1.0], dtype=np.float32)
    ).astype(np.float32)


def _loft_part(
    rings: list[tuple[float, float, float, float, str]],
    *,
    cx: float = 0.0,
    cz: float = 0.0,
    slices: int = 24,
    v_offset: float = 0.0,
    v_scale: float = 1.0,
    base_vertex_index: int = 0,
) -> tuple[list[list[float]], list[list[float]], list[list[int]], list[str]]:
    """Loft a closed-ring anatomical tube into positions, uvs, faces, and joint names."""
    pos_list: list[list[float]] = []
    uv_list: list[list[float]] = []
    face_list: list[list[int]] = []
    joint_list: list[str] = []

    n_rings = len(rings)
    for i, (y, rx, rz, z_shift, joint) in enumerate(rings):
        v = v_offset + (i / max(n_rings - 1, 1)) * v_scale
        for j in range(slices + 1):
            u = j / slices
            theta = 2.0 * math.pi * u - math.pi * 0.5
            x = cx + rx * math.cos(theta)
            z = cz + z_shift + rz * math.sin(theta)
            pos_list.append([x, y, z])
            uv_list.append([u, 1.0 - v])
            joint_list.append(joint)

    stride = slices + 1
    for i in range(n_rings - 1):
        for j in range(slices):
            a = base_vertex_index + i * stride + j
            b = a + stride
            face_list.append([a, b, a + 1])
            face_list.append([b, b + 1, a + 1])

    return pos_list, uv_list, face_list, joint_list


def generate_builtin_sl_avatar(gender: AvatarGender = "female") -> SLMeshData:
    """Load the official Second Life native System Avatar (.llm) with native SLUVs.

    Falls back to parametric proxy only if `.llm` assets are absent.
    """
    try:
        from slskin_core.mesh.llm_importer import load_native_sl_avatar

        return load_native_sl_avatar(gender)
    except FileNotFoundError:
        pass
    is_female = gender == "female"

    # Anatomical proportions in [-0.95 .. +0.95] vertical space (Y-up)
    shoulder_rx = 0.25 if is_female else 0.32
    chest_rx = 0.22 if is_female else 0.26
    chest_rz = 0.16 if is_female else 0.15
    chest_z = 0.03 if is_female else 0.02
    waist_rx = 0.15 if is_female else 0.21
    waist_rz = 0.11 if is_female else 0.13
    hip_rx = 0.23 if is_female else 0.21
    hip_rz = 0.15 if is_female else 0.13
    jaw_rx = 0.105 if is_female else 0.125
    head_rx = 0.135 if is_female else 0.145
    head_rz = 0.155 if is_female else 0.165

    # 1. Head + Neck + Torso + Pelvis main body loft
    torso_head_rings = [
        (0.92, 0.01, 0.01, 0.00, "mHead"),  # crown
        (0.86, head_rx * 0.82, head_rz * 0.85, 0.00, "mHead"),
        (0.76, head_rx, head_rz, 0.01, "mHead"),  # brow/temples
        (0.66, jaw_rx * 1.08, head_rz * 0.88, 0.015, "mHead"),  # cheekbones
        (0.58, jaw_rx, head_rz * 0.78, 0.01, "mFaceJaw"),  # jaw/chin
        (0.51, 0.075 if is_female else 0.09, 0.075, -0.01, "mNeck"),  # neck
        (0.43, 0.09 if is_female else 0.105, 0.085, -0.01, "mNeck"),  # neck base
        (0.37, shoulder_rx, 0.12, 0.00, "mChest"),  # shoulders
        (0.24, chest_rx, chest_rz, chest_z, "mChest"),  # chest/bust
        (0.06, waist_rx, waist_rz, 0.00, "mTorso"),  # waist
        (-0.12, hip_rx, hip_rz, -0.01, "mPelvis"),  # hips/pelvis
        (-0.22, hip_rx * 0.85, hip_rz * 0.85, -0.01, "mPelvis"),
        (-0.26, 0.01, 0.01, 0.00, "mPelvis"),
    ]

    all_pos: list[list[float]] = []
    all_uv: list[list[float]] = []
    all_faces: list[list[int]] = []
    all_joints: list[str] = []

    p, u, f, j = _loft_part(
        torso_head_rings, slices=24, v_offset=0.0, v_scale=0.65, base_vertex_index=0
    )
    all_pos.extend(p)
    all_uv.extend(u)
    all_faces.extend(f)
    all_joints.extend(j)

    # 2. Left & Right Arms
    arm_r = 0.052 if is_female else 0.064
    for sign in (-1.0, 1.0):
        sx = sign * (shoulder_rx + 0.03)
        ex = sign * (shoulder_rx + 0.11)
        wx = sign * (shoulder_rx + 0.16)
        arm_rings = [
            (0.36, arm_r * 1.1, arm_r * 1.1, 0.0, "mChest"),
            (0.14, arm_r * 0.95, arm_r * 0.95, 0.0, "mChest"),
            (-0.08, arm_r * 0.78, arm_r * 0.78, 0.01, "mTorso"),
            (-0.16, 0.01, 0.01, 0.01, "mTorso"),
        ]
        # Slight outward taper along X by offsetting each ring
        p_a, u_a, f_a, j_a = _loft_part(
            arm_rings,
            cx=(sx + ex) * 0.5,
            slices=12,
            v_offset=0.65,
            v_scale=0.15,
            base_vertex_index=len(all_pos),
        )
        # Apply progressive outward arm angle
        for idx, pt in enumerate(p_a):
            t = max(0.0, min(1.0, (0.36 - pt[1]) / 0.52))
            pt[0] += sign * (t * (wx - sx) * 0.55)
        all_pos.extend(p_a)
        all_uv.extend(u_a)
        all_faces.extend(f_a)
        all_joints.extend(j_a)

    # 3. Left & Right Legs
    thigh_r = 0.092 if is_female else 0.095
    calf_r = 0.062 if is_female else 0.068
    for sign in (-1.0, 1.0):
        lx = sign * (0.105 if is_female else 0.11)
        leg_rings = [
            (-0.18, thigh_r, thigh_r, 0.0, "mPelvis"),
            (-0.48, thigh_r * 0.78, thigh_r * 0.78, 0.0, "mPelvis"),
            (-0.74, calf_r, calf_r, -0.01, "mPelvis"),
            (-0.92, calf_r * 0.65, calf_r * 0.85, 0.02, "mPelvis"),
            (-0.95, 0.01, 0.01, 0.02, "mPelvis"),
        ]
        p_l, u_l, f_l, j_l = _loft_part(
            leg_rings,
            cx=lx,
            slices=14,
            v_offset=0.80,
            v_scale=0.20,
            base_vertex_index=len(all_pos),
        )
        all_pos.extend(p_l)
        all_uv.extend(u_l)
        all_faces.extend(f_l)
        all_joints.extend(j_l)

    pos_arr = np.array(all_pos, dtype=np.float32)
    uv_arr = np.array(all_uv, dtype=np.float32)
    face_arr = np.array(all_faces, dtype=np.int32)
    norm_arr = _recompute_normals(pos_arr, face_arr)

    report = validate_mesh_topology(pos_arr, norm_arr, uv_arr, face_arr, [f"sl_{gender}_body"])
    prof = SLMeshProfile(
        name=f"sl_{gender}_builtin_proxy",
        source_format="procedural",
        source_sha256=f"builtin_{gender}_v1",
        is_procedural_proxy=True,
        validation=report,
    )
    weights = SkinWeightTable(
        vertex_count=len(pos_arr),
        entries=[VertexWeightEntry(joint_names=[jn], weights=[1.0]) for jn in all_joints],
    )
    return SLMeshData(
        positions=pos_arr,
        normals=norm_arr,
        uvs=uv_arr,
        faces=face_arr,
        material_groups=[f"sl_{gender}_body"],
        profile=prof,
        skeleton=create_test_bento_skeleton(),
        skin_weights=weights,
    )
