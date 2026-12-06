"""Native Second Life Linden Binary Mesh (.llm) parser & official SLUV avatar loader."""

from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from slskin_core.assets import SkinUVDomain
from slskin_core.bento.bento_skeleton import create_test_bento_skeleton
from slskin_core.mesh.mesh_model import SLMeshData
from slskin_core.mesh.mesh_profile import SLMeshProfile
from slskin_core.mesh.mesh_validator import validate_mesh_topology
from slskin_core.mesh.skin_weights import SkinWeightTable, VertexWeightEntry
from slskin_core.runtime_paths import get_resource_root


@dataclass
class LLMMorphData:
    name: str
    vertex_indices: np.ndarray
    coords_delta: np.ndarray
    normals_delta: np.ndarray


@dataclass
class LLMMeshRaw:
    positions: np.ndarray
    normals: np.ndarray
    uvs: np.ndarray
    faces: np.ndarray
    joint_names: list[str]
    weights: list[VertexWeightEntry]
    morphs: dict[str, LLMMorphData]
    sha256: str


def _native_assets_dir() -> Path:
    candidates = [
        Path(__file__).resolve().parents[1] / "sl_native_assets",
        get_resource_root() / "slskin_core" / "sl_native_assets",
        get_resource_root() / "src" / "slskin_core" / "sl_native_assets",
    ]
    for c in candidates:
        if (c / "avatar_head.llm").exists():
            return c
    raise FileNotFoundError("Native SL .llm assets directory not found.")


def parse_llm_file(path: str | Path) -> LLMMeshRaw:
    """Parse a binary `Linden Binary Mesh 1.0` (.llm) file with vertices, UVs, weights, & morphs."""
    p = Path(path)
    data = p.read_bytes()
    if not data.startswith(b"Linden Binary Mesh 1.0"):
        raise ValueError(f"Unsupported .llm header in {p.name}")

    has_weights, has_detail_uv = struct.unpack_from("<BB", data, 24)
    offset_pos = np.array(struct.unpack_from("<3f", data, 26), dtype=np.float32)
    # skip rotationAngles (12), rotationOrder (1), scale (12)
    num_verts, = struct.unpack_from("<H", data, 63)
    off = 65

    coords = np.frombuffer(data, dtype="<f4", count=num_verts * 3, offset=off).reshape(num_verts, 3)
    off += num_verts * 12
    normals = np.frombuffer(
        data, dtype="<f4", count=num_verts * 3, offset=off
    ).reshape(num_verts, 3)
    off += num_verts * 12
    # skip binormals
    off += num_verts * 12
    uvs = np.frombuffer(data, dtype="<f4", count=num_verts * 2, offset=off).reshape(num_verts, 2)
    off += num_verts * 8
    if has_detail_uv:
        off += num_verts * 8

    raw_weights = None
    if has_weights:
        raw_weights = np.frombuffer(data, dtype="<f4", count=num_verts, offset=off).copy()
        off += num_verts * 4

    num_faces, = struct.unpack_from("<H", data, off)
    off += 2
    faces = np.frombuffer(data, dtype="<u2", count=num_faces * 3, offset=off).reshape(num_faces, 3)
    off += num_faces * 6

    joint_names: list[str] = []
    if has_weights:
        num_joints, = struct.unpack_from("<H", data, off)
        off += 2
        for _ in range(num_joints):
            jname = data[off : off + 64].split(b"\x00", 1)[0].decode("ascii", errors="ignore")
            joint_names.append(jname)
            off += 64

    # Parse embedded SL morph targets
    morphs: dict[str, LLMMorphData] = {}
    while off + 64 <= len(data):
        mname = data[off : off + 64].split(b"\x00", 1)[0].decode("ascii", errors="ignore")
        off += 64
        if not mname or mname in ("End Morphs", "End Linden Binary Mesh"):
            break
        mv_count, = struct.unpack_from("<I", data, off)
        off += 4
        # Each morph vertex: uint32 index + 3f pos + 3f norm + 3f binorm + 2f uv = 48 bytes
        if mv_count > 0:
            rec_dtype = np.dtype(
                [
                    ("idx", "<u4"),
                    ("pos", "<f4", 3),
                    ("norm", "<f4", 3),
                    ("binorm", "<f4", 3),
                    ("uv", "<f4", 2),
                ]
            )
            recs = np.frombuffer(data, dtype=rec_dtype, count=mv_count, offset=off)
            morphs[mname] = LLMMorphData(
                name=mname,
                vertex_indices=recs["idx"].astype(np.int32),
                coords_delta=recs["pos"].astype(np.float32),
                normals_delta=recs["norm"].astype(np.float32),
            )
            off += mv_count * 48

    # Decode Linden Lab float weights: integer part (1-based joint index), fractional (blend weight)
    weight_entries: list[VertexWeightEntry] = []
    if raw_weights is not None and joint_names:
        for wval in raw_weights:
            idx0 = max(0, min(len(joint_names) - 1, int(math_floor(wval)) - 1))
            frac = float(wval - math_floor(wval))
            idx1 = min(len(joint_names) - 1, idx0 + 1)
            if idx0 == idx1 or frac <= 1e-4:
                weight_entries.append(
                    VertexWeightEntry(joint_names=[joint_names[idx0]], weights=[1.0])
                )
            else:
                w0 = round(1.0 - frac, 4)
                w1 = round(frac, 4)
                weight_entries.append(
                    VertexWeightEntry(
                        joint_names=[joint_names[idx0], joint_names[idx1]],
                        weights=[w0, w1],
                    )
                )
    else:
        weight_entries = [
            VertexWeightEntry(joint_names=["mPelvis"], weights=[1.0]) for _ in range(num_verts)
        ]

    # Apply part offset in SL Z-up space
    pos_zup = coords.astype(np.float32) + offset_pos[None, :]
    return LLMMeshRaw(
        positions=pos_zup,
        normals=normals.astype(np.float32),
        uvs=uvs.astype(np.float32),
        faces=faces.astype(np.int32),
        joint_names=joint_names,
        weights=weight_entries,
        morphs=morphs,
        sha256=hashlib.sha256(data).hexdigest(),
    )


def math_floor(val: float) -> int:
    import math

    return int(math.floor(float(val)))


def _sl_zup_to_viewer_yup(pos: np.ndarray, norms: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert SL Z-up (+X fwd, +Y left, +Z up) to SLSkin Y-up (+Y up, +Z fwd)."""
    out_p = np.empty_like(pos, dtype=np.float32)
    out_p[:, 0] = -pos[:, 1]
    out_p[:, 1] = pos[:, 2] - 1.08
    out_p[:, 2] = pos[:, 0]

    out_n = np.empty_like(norms, dtype=np.float32)
    out_n[:, 0] = -norms[:, 1]
    out_n[:, 1] = norms[:, 2]
    out_n[:, 2] = norms[:, 0]
    lens = np.linalg.norm(out_n, axis=1, keepdims=True)
    out_n = np.where(lens > 1e-6, out_n / np.maximum(lens, 1e-6), out_n)
    return out_p, out_n.astype(np.float32)


def load_native_sl_avatar(
    gender: Literal["female", "male"] = "female",
    domain: SkinUVDomain | None = None,
) -> SLMeshData:
    """Load the official Second Life System Avatar (.llm) body+head mesh with native SLUVs."""
    asset_dir = _native_assets_dir()
    part_specs = [
        (SkinUVDomain.HEAD, "avatar_head.llm", "Male_Head"),
        (SkinUVDomain.UPPER_BODY, "avatar_upper_body.llm", "Male_Torso"),
        (SkinUVDomain.LOWER_BODY, "avatar_lower_body.llm", "Male_Legs"),
    ]
    if domain is not None:
        part_specs = [s for s in part_specs if s[0] == domain]

    all_pos: list[np.ndarray] = []
    all_norm: list[np.ndarray] = []
    all_uv: list[np.ndarray] = []
    all_faces: list[np.ndarray] = []
    all_weights: list[VertexWeightEntry] = []
    mat_groups: list[str] = []
    sha_parts: list[str] = []
    domain_face_ranges: dict[str, tuple[int, int]] = {}
    v_offset = 0
    f_offset = 0

    for dom, fname, male_morph_name in part_specs:
        raw = parse_llm_file(asset_dir / fname)
        pos = raw.positions.copy()
        norm = raw.normals.copy()
        if gender == "male" and male_morph_name in raw.morphs:
            m = raw.morphs[male_morph_name]
            valid = m.vertex_indices < len(pos)
            pos[m.vertex_indices[valid]] += m.coords_delta[valid]
            norm[m.vertex_indices[valid]] += m.normals_delta[valid]

        pos_yup, norm_yup = _sl_zup_to_viewer_yup(pos, norm)
        all_pos.append(pos_yup)
        all_norm.append(norm_yup)
        all_uv.append(raw.uvs)
        all_faces.append(raw.faces + v_offset)
        all_weights.extend(raw.weights)
        mat_groups.append(dom.value)
        sha_parts.append(raw.sha256[:12])
        domain_face_ranges[dom.value] = (f_offset, f_offset + len(raw.faces))
        v_offset += len(pos_yup)
        f_offset += len(raw.faces)

    pos_arr = np.concatenate(all_pos, axis=0)
    pos_arr[:, 0] -= 0.5 * (float(np.min(pos_arr[:, 0])) + float(np.max(pos_arr[:, 0])))
    norm_arr = np.concatenate(all_norm, axis=0)
    uv_arr = np.concatenate(all_uv, axis=0)
    face_arr = np.concatenate(all_faces, axis=0)

    # Ensure Bento skeleton includes any SL classic joint names referenced by .llm weights
    skel = create_test_bento_skeleton()
    known = set(skel.joint_names())
    from slskin_core.mesh.skeleton import SkeletonJoint

    for w in all_weights:
        for jn in w.joint_names:
            if jn not in known:
                skel.joints.append(SkeletonJoint(name=jn, parent_name="mPelvis"))
                known.add(jn)

    report = validate_mesh_topology(pos_arr, norm_arr, uv_arr, face_arr, mat_groups)
    prof = SLMeshProfile(
        name=f"sl_native_{gender}",
        source_format="llm",
        source_sha256="_".join(sha_parts),
        is_procedural_proxy=False,
        validation=report,
    )
    return SLMeshData(
        positions=pos_arr,
        normals=norm_arr,
        uvs=uv_arr,
        faces=face_arr,
        material_groups=mat_groups,
        profile=prof,
        skeleton=skel,
        skin_weights=SkinWeightTable(vertex_count=len(pos_arr), entries=all_weights),
        domain_face_ranges=domain_face_ranges,
    )
