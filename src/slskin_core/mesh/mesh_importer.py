"""Full COLLADA (.dae) and Wavefront (.obj) importer with Skeleton & Skin Weights."""

from __future__ import annotations

import hashlib
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from slskin_core.mesh.mesh_model import CoordinateSystemMeta, SLMeshData
from slskin_core.mesh.mesh_profile import SLMeshProfile
from slskin_core.mesh.mesh_validator import validate_mesh_topology
from slskin_core.mesh.skeleton import SkeletonHierarchy, SkeletonJoint
from slskin_core.mesh.skin_weights import SkinWeightTable, VertexWeightEntry
from slskin_core.mesh.uv_mapping import MeshUVMapping


def compute_file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve_obj_index(raw_index: int, item_count: int, kind: str, token: str) -> int:
    """Resolve a Wavefront index; positive indices are 1-based and negative are relative."""
    if raw_index == 0:
        raise ValueError(f"OBJ {kind} index cannot be zero: {token}")
    index = raw_index - 1 if raw_index > 0 else item_count + raw_index
    if index < 0 or index >= item_count:
        raise ValueError(f"Invalid OBJ {kind} index in face token {token!r}")
    return index


def _triangulate_obj_polygon(
    polygon: list[int], positions: list[list[float]]
) -> list[list[int]]:
    """Triangulate a simple, planar polygon using projected ear clipping."""
    if len(polygon) < 3:
        raise ValueError("OBJ face must contain at least three vertices.")
    if len(polygon) == 3:
        return [[polygon[0], polygon[1], polygon[2]]]

    points = np.asarray([positions[index] for index in polygon], dtype=np.float64)
    # Newell's normal gives a stable projection axis for non-axis-aligned polygons.
    normal = np.zeros(3, dtype=np.float64)
    for current, following in zip(points, np.roll(points, -1, axis=0), strict=True):
        normal += np.array(
            [
                (current[1] - following[1]) * (current[2] + following[2]),
                (current[2] - following[2]) * (current[0] + following[0]),
                (current[0] - following[0]) * (current[1] + following[1]),
            ]
        )
    drop_axis = int(np.argmax(np.abs(normal)))
    if np.linalg.norm(normal) <= 1e-12:
        raise ValueError("Cannot triangulate a degenerate OBJ polygon.")
    projected = np.delete(points, drop_axis, axis=1)

    def cross2(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
        return float((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))

    signed_area = sum(
        projected[i, 0] * projected[(i + 1) % len(projected), 1]
        - projected[(i + 1) % len(projected), 0] * projected[i, 1]
        for i in range(len(projected))
    )
    if abs(signed_area) <= 1e-12:
        raise ValueError("Cannot triangulate an OBJ polygon with zero projected area.")
    orientation = 1.0 if signed_area > 0 else -1.0
    remaining = list(range(len(polygon)))
    triangles: list[list[int]] = []

    def inside_triangle(
        p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray
    ) -> bool:
        eps = 1e-10
        c1 = orientation * cross2(a, b, p)
        c2 = orientation * cross2(b, c, p)
        c3 = orientation * cross2(c, a, p)
        return c1 >= -eps and c2 >= -eps and c3 >= -eps

    while len(remaining) > 3:
        ear_found = False
        for offset, current in enumerate(remaining):
            previous = remaining[offset - 1]
            following = remaining[(offset + 1) % len(remaining)]
            a, b, c = projected[previous], projected[current], projected[following]
            if orientation * cross2(a, b, c) <= 1e-12:
                continue
            if any(
                inside_triangle(projected[other], a, b, c)
                for other in remaining
                if other not in (previous, current, following)
            ):
                continue
            triangles.append([polygon[previous], polygon[current], polygon[following]])
            del remaining[offset]
            ear_found = True
            break
        if not ear_found:
            raise ValueError(
                "OBJ face is self-intersecting, non-planar, or numerically degenerate."
            )
    triangles.append([polygon[index] for index in remaining])
    return triangles


def _build_uv_mapping(domain: str, uvs: np.ndarray, faces: np.ndarray) -> MeshUVMapping:
    if len(uvs) == 0:
        return MeshUVMapping(domain=domain, vertex_count=0, face_count=len(faces))
    oob = int(np.sum((uvs[:, 0] < 0.0) | (uvs[:, 0] > 1.0) | (uvs[:, 1] < 0.0) | (uvs[:, 1] > 1.0)))
    return MeshUVMapping(
        domain=domain,
        vertex_count=len(uvs),
        face_count=len(faces),
        u_min=float(np.min(uvs[:, 0])),
        u_max=float(np.max(uvs[:, 0])),
        v_min=float(np.min(uvs[:, 1])),
        v_max=float(np.max(uvs[:, 1])),
        out_of_bounds_count=oob,
    )


def import_obj_mesh(
    path: str | Path,
    *,
    name: str | None = None,
    domain: str = "head",
    license_type: str = "custom",
    version: str = "1.0.0",
) -> SLMeshData:
    """Import Wavefront .obj preserving positions, UVs, normals, faces, and material groups."""
    file_path = Path(path)
    raw_pos: list[list[float]] = []
    raw_uvs: list[list[float]] = []
    raw_norms: list[list[float]] = []
    mat_groups: list[str] = []

    out_pos: list[list[float]] = []
    out_uvs: list[list[float]] = []
    out_norms: list[list[float]] = []
    out_faces: list[list[int]] = []
    vert_cache: dict[tuple[int, int, int], int] = {}

    for line in file_path.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.strip().split()
        if not parts or parts[0].startswith("#"):
            continue
        tag = parts[0]
        if tag == "v" and len(parts) >= 4:
            raw_pos.append([float(parts[1]), float(parts[2]), float(parts[3])])
        elif tag == "vt" and len(parts) >= 3:
            raw_uvs.append([float(parts[1]), float(parts[2])])
        elif tag == "vn" and len(parts) >= 4:
            raw_norms.append([float(parts[1]), float(parts[2]), float(parts[3])])
        elif tag in ("usemtl", "g") and len(parts) >= 2:
            mat_groups.append(parts[1])
        elif tag == "f" and len(parts) >= 4:
            poly: list[int] = []
            for tok in parts[1:]:
                comps = tok.split("/")
                if not comps[0]:
                    raise ValueError(f"OBJ face token has no vertex index: {tok!r}")
                vi = _resolve_obj_index(int(comps[0]), len(raw_pos), "vertex", tok)
                ti = (
                    _resolve_obj_index(int(comps[1]), len(raw_uvs), "texture", tok)
                    if len(comps) > 1 and comps[1]
                    else -1
                )
                ni = (
                    _resolve_obj_index(int(comps[2]), len(raw_norms), "normal", tok)
                    if len(comps) > 2 and comps[2]
                    else -1
                )
                key = (vi, ti, ni)
                if key not in vert_cache:
                    vert_cache[key] = len(out_pos)
                    out_pos.append(raw_pos[vi])
                    out_uvs.append(raw_uvs[ti] if ti >= 0 else [0.0, 0.0])
                    out_norms.append(raw_norms[ni] if ni >= 0 else [0.0, 0.0, 1.0])
                poly.append(vert_cache[key])
            out_faces.extend(_triangulate_obj_polygon(poly, out_pos))

    pos_arr = np.array(out_pos, dtype=np.float32)
    norm_arr = np.array(out_norms, dtype=np.float32)
    uv_arr = np.array(out_uvs, dtype=np.float32) if raw_uvs else np.zeros((0, 2), dtype=np.float32)
    face_arr = np.array(out_faces, dtype=np.int32)

    report = validate_mesh_topology(pos_arr, norm_arr, uv_arr, face_arr, mat_groups)
    profile = SLMeshProfile(
        name=name or file_path.stem,
        version=version,
        domain=domain,
        source_format="obj",
        source_sha256=compute_file_sha256(file_path),
        license_type=license_type,
        is_procedural_proxy=False,
        validation=report,
    )
    return SLMeshData(
        positions=pos_arr,
        normals=norm_arr,
        uvs=uv_arr,
        faces=face_arr,
        material_groups=report.material_groups,
        profile=profile,
        uv_mapping=_build_uv_mapping(domain, uv_arr, face_arr),
    )


def _parse_dae_skeleton(
    root: ET.Element, ns: str, up_axis: str
) -> tuple[SkeletonHierarchy, list[str]]:
    joints: list[SkeletonJoint] = []
    scene_nodes: list[str] = []

    def _walk_node(node: ET.Element, parent_joint: str | None) -> None:
        nid = node.attrib.get("name") or node.attrib.get("id") or ""
        ntype = node.attrib.get("type", "NODE")
        if nid:
            scene_nodes.append(nid)
        if ntype == "JOINT":
            mat_el = node.find(f"{ns}matrix")
            mat = (
                [float(x) for x in mat_el.text.strip().split()]
                if mat_el is not None and mat_el.text
                else SkeletonJoint(name=nid).bind_matrix
            )
            joints.append(SkeletonJoint(name=nid, parent_name=parent_joint, bind_matrix=mat))
            next_parent = nid
        else:
            next_parent = parent_joint
        for child in node.findall(f"{ns}node"):
            _walk_node(child, next_parent)

    for visual_scene in root.findall(f".//{ns}library_visual_scenes/{ns}visual_scene"):
        for top_node in visual_scene.findall(f"{ns}node"):
            _walk_node(top_node, None)

    return SkeletonHierarchy(skeleton_type="custom", up_axis=up_axis, joints=joints), scene_nodes


def _parse_dae_skin_weights(
    root: ET.Element,
    ns: str,
    skeleton: SkeletonHierarchy,
    raw_vert_map: list[int],
    total_out_verts: int,
) -> SkinWeightTable:
    skin_el = root.find(f".//{ns}library_controllers/{ns}controller/{ns}skin")
    if skin_el is None:
        return SkinWeightTable(vertex_count=total_out_verts)

    bsm_el = skin_el.find(f"{ns}bind_shape_matrix")
    bsm = (
        [float(x) for x in bsm_el.text.strip().split()]
        if bsm_el is not None and bsm_el.text
        else SkinWeightTable().bind_shape_matrix
    )

    name_sources: dict[str, list[str]] = {}
    float_sources: dict[str, list[float]] = {}
    for src in skin_el.findall(f"{ns}source"):
        sid = src.attrib.get("id", "")
        na = src.find(f"{ns}Name_array")
        if na is not None and na.text:
            name_sources[sid] = na.text.strip().split()
        fa = src.find(f"{ns}float_array")
        if fa is not None and fa.text:
            float_sources[sid] = [float(x) for x in fa.text.strip().split()]

    joints_el = skin_el.find(f"{ns}joints")
    joint_names: list[str] = []
    if joints_el is not None:
        j_inp = joints_el.find(f"{ns}input[@semantic='JOINT']")
        ibm_inp = joints_el.find(f"{ns}input[@semantic='INV_BIND_MATRIX']")
        if j_inp is not None:
            joint_names = name_sources.get(j_inp.attrib.get("source", "").lstrip("#"), [])
        if ibm_inp is not None:
            ibms = float_sources.get(ibm_inp.attrib.get("source", "").lstrip("#"), [])
            joint_by_name = {j.name: j for j in skeleton.joints}
            for idx, jname in enumerate(joint_names):
                if jname in joint_by_name and (idx + 1) * 16 <= len(ibms):
                    joint_by_name[jname].inverse_bind_matrix = ibms[idx * 16 : (idx + 1) * 16]

    vw_el = skin_el.find(f"{ns}vertex_weights")
    if vw_el is None:
        return SkinWeightTable(vertex_count=total_out_verts, bind_shape_matrix=bsm)

    vcount_el = vw_el.find(f"{ns}vcount")
    v_el = vw_el.find(f"{ns}v")
    vw_inputs = vw_el.findall(f"{ns}input")
    input_stride = max(
        (int(item.attrib.get("offset", "0")) for item in vw_inputs), default=-1
    ) + 1
    joint_input = next(
        (item for item in vw_inputs if item.attrib.get("semantic") == "JOINT"), None
    )
    weight_input = next(
        (item for item in vw_inputs if item.attrib.get("semantic") == "WEIGHT"), None
    )
    if joint_input is None or weight_input is None or input_stride <= 0:
        raise ValueError("COLLADA vertex_weights must define JOINT and WEIGHT inputs.")
    joint_offset = int(joint_input.attrib.get("offset", "0"))
    weight_offset = int(weight_input.attrib.get("offset", "0"))
    raw_weights = float_sources.get(
        weight_input.attrib.get("source", "").lstrip("#"), []
    )

    raw_entries: list[VertexWeightEntry] = []
    if vcount_el is not None and vcount_el.text and v_el is not None and v_el.text:
        vcounts = [int(x) for x in vcount_el.text.strip().split()]
        v_values = [int(x) for x in v_el.text.strip().split()]
        expected_values = sum(vcounts) * input_stride
        if len(v_values) != expected_values:
            raise ValueError(
                "COLLADA vertex_weights v array length does not match vcount and input offsets."
            )
        cursor = 0
        for cnt in vcounts:
            j_list: list[str] = []
            w_list: list[float] = []
            for _ in range(cnt):
                ji = v_values[cursor + joint_offset]
                wi = v_values[cursor + weight_offset]
                cursor += input_stride
                if not 0 <= ji < len(joint_names):
                    raise ValueError(f"COLLADA vertex_weights has invalid joint index {ji}.")
                if not 0 <= wi < len(raw_weights):
                    raise ValueError(f"COLLADA vertex_weights has invalid weight index {wi}.")
                j_list.append(joint_names[ji])
                w_list.append(raw_weights[wi])
            raw_entries.append(VertexWeightEntry(joint_names=j_list, weights=w_list))

    entries = [
        raw_entries[raw_vi] if 0 <= raw_vi < len(raw_entries) else VertexWeightEntry()
        for raw_vi in raw_vert_map
    ]
    return SkinWeightTable(vertex_count=total_out_verts, entries=entries, bind_shape_matrix=bsm)


def import_dae_mesh(
    path: str | Path,
    *,
    name: str | None = None,
    domain: str = "head",
    license_type: str = "custom",
    version: str = "1.0.0",
) -> SLMeshData:
    """Import COLLADA (.dae) with Geometry, Polylist/Triangles, Skeleton, and Skin Weights."""
    file_path = Path(path)
    try:
        tree = ET.parse(file_path)
    except ET.ParseError as exc:
        raise ValueError(f"Invalid COLLADA XML file: {exc}") from exc

    root = tree.getroot()
    ns = f"{root.tag.split('}', 1)[0]}}}" if root.tag.startswith("{") else ""

    up_axis_el = root.find(f".//{ns}asset/{ns}up_axis")
    up_axis = up_axis_el.text.strip() if up_axis_el is not None and up_axis_el.text else "Y_UP"
    unit_el = root.find(f".//{ns}asset/{ns}unit")
    unit_scale = float(unit_el.attrib.get("meter", "1.0")) if unit_el is not None else 1.0

    mesh_el = root.find(f".//{ns}geometry/{ns}mesh")
    if mesh_el is None:
        raise ValueError("COLLADA file contains no <geometry><mesh> element.")

    sources: dict[str, tuple[np.ndarray, int]] = {}
    for src in mesh_el.findall(f"{ns}source"):
        sid = src.attrib.get("id", "")
        flt_el = src.find(f"{ns}float_array")
        acc_el = src.find(f".//{ns}accessor")
        if flt_el is not None and flt_el.text:
            vals = np.fromstring(flt_el.text.strip(), sep=" ", dtype=np.float32)
            stride = int(acc_el.attrib.get("stride", "3")) if acc_el is not None else 3
            sources[sid] = (vals.reshape(-1, stride), stride)

    vertices_el = mesh_el.find(f"{ns}vertices")
    pos_source_id = None
    verts_id = ""
    if vertices_el is not None:
        verts_id = vertices_el.attrib.get("id", "")
        pos_in = vertices_el.find(f"{ns}input[@semantic='POSITION']")
        if pos_in is not None:
            pos_source_id = pos_in.attrib.get("source", "").lstrip("#")

    prims = mesh_el.findall(f"{ns}triangles") + mesh_el.findall(f"{ns}polylist")
    if not prims:
        raise ValueError("COLLADA mesh contains no <triangles> or <polylist>.")

    out_pos: list[list[float]] = []
    out_norms: list[list[float]] = []
    out_uvs: list[list[float]] = []
    out_faces: list[list[int]] = []
    mat_groups: list[str] = []
    raw_vert_map: list[int] = []
    vert_cache: dict[tuple[int, int, int], int] = {}
    has_uv_input = False

    for prim in prims:
        if "material" in prim.attrib:
            mat_groups.append(prim.attrib["material"])
        inputs = prim.findall(f"{ns}input")
        stride = max((int(i.attrib.get("offset", "0")) for i in inputs), default=0) + 1
        sem_map: dict[str, tuple[int, str]] = {}
        for inp in inputs:
            sem = inp.attrib.get("semantic", "")
            off = int(inp.attrib.get("offset", "0"))
            src_ref = inp.attrib.get("source", "").lstrip("#")
            if sem == "VERTEX" and src_ref == verts_id and pos_source_id:
                src_ref = pos_source_id
            sem_map[sem] = (off, src_ref)

        p_el = prim.find(f"{ns}p")
        if p_el is None or not p_el.text:
            continue
        p_vals = [int(x) for x in p_el.text.strip().split()]
        v_off, pos_id = sem_map.get("VERTEX", (0, pos_source_id or ""))
        n_off, norm_id = sem_map.get("NORMAL", (-1, ""))
        t_off, uv_id = sem_map.get("TEXCOORD", (-1, ""))

        pos_src = sources.get(pos_id, (np.zeros((0, 3), dtype=np.float32), 3))[0]
        norm_src = sources.get(norm_id, (np.zeros((0, 3), dtype=np.float32), 3))[0]
        uv_src = sources.get(uv_id, (np.zeros((0, 2), dtype=np.float32), 2))[0]
        if len(uv_src) > 0:
            has_uv_input = True

        vc_el = prim.find(f"{ns}vcount")
        if prim.tag.endswith("polylist") and vc_el is not None and vc_el.text:
            vcounts = [int(x) for x in vc_el.text.strip().split()]
        else:
            vcounts = [3] * (len(p_vals) // (stride * 3))

        p_cursor = 0
        for poly_len in vcounts:
            poly_indices: list[int] = []
            for _ in range(poly_len):
                base = p_cursor * stride
                p_cursor += 1
                vi = p_vals[base + v_off]
                ni = p_vals[base + n_off] if n_off >= 0 else -1
                ti = p_vals[base + t_off] if t_off >= 0 else -1
                key = (vi, ti, ni)
                if key not in vert_cache:
                    vert_cache[key] = len(out_pos)
                    raw_vert_map.append(vi)
                    out_pos.append(pos_src[vi][:3].tolist())
                    out_norms.append(
                        norm_src[ni][:3].tolist() if 0 <= ni < len(norm_src) else [0.0, 0.0, 1.0]
                    )
                    out_uvs.append(uv_src[ti][:2].tolist() if 0 <= ti < len(uv_src) else [0.0, 0.0])
                poly_indices.append(vert_cache[key])
            for k in range(1, len(poly_indices) - 1):
                out_faces.append([poly_indices[0], poly_indices[k], poly_indices[k + 1]])

    pos_arr = np.array(out_pos, dtype=np.float32)
    norm_arr = np.array(out_norms, dtype=np.float32)
    uv_arr = (
        np.array(out_uvs, dtype=np.float32) if has_uv_input else np.zeros((0, 2), dtype=np.float32)
    )
    face_arr = np.array(out_faces, dtype=np.int32)

    skeleton, scene_nodes = _parse_dae_skeleton(root, ns, up_axis)
    skin_weights = _parse_dae_skin_weights(root, ns, skeleton, raw_vert_map, len(pos_arr))
    report = validate_mesh_topology(pos_arr, norm_arr, uv_arr, face_arr, mat_groups)

    profile = SLMeshProfile(
        name=name or file_path.stem,
        version=version,
        domain=domain,
        source_format="dae",
        source_sha256=compute_file_sha256(file_path),
        license_type=license_type,
        is_procedural_proxy=False,
        up_axis=up_axis,
        unit_scale_meters=unit_scale,
        validation=report,
    )
    return SLMeshData(
        positions=pos_arr,
        normals=norm_arr,
        uvs=uv_arr,
        faces=face_arr,
        material_groups=report.material_groups,
        profile=profile,
        uv_mapping=_build_uv_mapping(domain, uv_arr, face_arr),
        skeleton=skeleton,
        skin_weights=skin_weights,
        coord_meta=CoordinateSystemMeta(source_up_axis=up_axis, unit_scale_meters=unit_scale),
        scene_nodes=scene_nodes,
    )


def import_sl_mesh(path: str | Path, **kwargs) -> SLMeshData:
    """Dispatch .dae or .obj SL Mesh import by extension."""
    ext = Path(path).suffix.lower()
    if ext == ".dae":
        return import_dae_mesh(path, **kwargs)
    if ext == ".obj":
        return import_obj_mesh(path, **kwargs)
    raise ValueError(f"Unsupported SL mesh format '{ext}'. Expected .dae or .obj.")
