"""COLLADA 1.4.1 XML writer for Second Life Bento rigged meshes."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from slskin_core.mesh.skeleton import SkeletonHierarchy
from slskin_core.mesh.skin_weights import SkinWeightTable


def _fmt_floats(arr: np.ndarray | list[float]) -> str:
    flat = np.asarray(arr, dtype=np.float32).reshape(-1)
    return " ".join(f"{float(v):.6f}" for v in flat)


def write_collada_dae(
    output_path: str | Path,
    *,
    mesh_name: str,
    positions: np.ndarray,
    normals: np.ndarray,
    uvs: np.ndarray,
    faces: np.ndarray,
    skeleton: SkeletonHierarchy,
    skin_weights: SkinWeightTable,
    material_name: str = "sl_skin_mat",
    up_axis: str = "Z_UP",
) -> Path:
    """Write a complete COLLADA 1.4.1 .dae file with Geometry, Skin Controller, and Skeleton."""
    root = ET.Element(
        "COLLADA",
        {
            "xmlns": "http://www.collada.org/2005/11/COLLADASchema",
            "version": "1.4.1",
        },
    )
    asset = ET.SubElement(root, "asset")
    ET.SubElement(asset, "unit", {"name": "meter", "meter": "1"})
    ET.SubElement(asset, "up_axis").text = up_axis

    # Materials
    lib_eff = ET.SubElement(root, "library_effects")
    eff = ET.SubElement(lib_eff, "effect", {"id": f"{material_name}-effect"})
    prof = ET.SubElement(eff, "profile_COMMON")
    tech = ET.SubElement(prof, "technique", {"sid": "common"})
    ET.SubElement(tech, "lambert")

    lib_mat = ET.SubElement(root, "library_materials")
    mat = ET.SubElement(lib_mat, "material", {"id": material_name, "name": material_name})
    ET.SubElement(mat, "instance_effect", {"url": f"#{material_name}-effect"})

    # Geometry
    lib_geo = ET.SubElement(root, "library_geometries")
    geo_id = f"{mesh_name}-mesh"
    geo = ET.SubElement(lib_geo, "geometry", {"id": geo_id, "name": mesh_name})
    mesh_el = ET.SubElement(geo, "mesh")

    n_verts = len(positions)
    for sid, data, stride, params in (
        (f"{geo_id}-positions", positions, 3, ("X", "Y", "Z")),
        (f"{geo_id}-normals", normals, 3, ("X", "Y", "Z")),
        (f"{geo_id}-uvs", uvs, 2, ("S", "T")),
    ):
        src = ET.SubElement(mesh_el, "source", {"id": sid})
        arr_id = f"{sid}-array"
        ET.SubElement(
            src, "float_array", {"id": arr_id, "count": str(n_verts * stride)}
        ).text = _fmt_floats(data)
        tc = ET.SubElement(src, "technique_common")
        acc = ET.SubElement(
            tc, "accessor", {"source": f"#{arr_id}", "count": str(n_verts), "stride": str(stride)}
        )
        for p in params:
            ET.SubElement(acc, "param", {"name": p, "type": "float"})

    verts_el = ET.SubElement(mesh_el, "vertices", {"id": f"{geo_id}-vertices"})
    ET.SubElement(verts_el, "input", {"semantic": "POSITION", "source": f"#{geo_id}-positions"})

    tris_el = ET.SubElement(
        mesh_el, "triangles", {"material": material_name, "count": str(len(faces))}
    )
    ET.SubElement(
        tris_el, "input", {"semantic": "VERTEX", "source": f"#{geo_id}-vertices", "offset": "0"}
    )
    ET.SubElement(
        tris_el, "input", {"semantic": "NORMAL", "source": f"#{geo_id}-normals", "offset": "1"}
    )
    ET.SubElement(
        tris_el, "input", {"semantic": "TEXCOORD", "source": f"#{geo_id}-uvs", "offset": "2"}
    )
    p_tokens = [f"{int(vi)} {int(vi)} {int(vi)}" for tri in faces for vi in tri]
    ET.SubElement(tris_el, "p").text = " ".join(p_tokens)

    # Skin Controller
    ctrl_id = f"{mesh_name}-skin"
    if skeleton.joints:
        lib_ctrl = ET.SubElement(root, "library_controllers")
        ctrl = ET.SubElement(lib_ctrl, "controller", {"id": ctrl_id, "name": ctrl_id})
        skin = ET.SubElement(ctrl, "skin", {"source": f"#{geo_id}"})
        ET.SubElement(skin, "bind_shape_matrix").text = _fmt_floats(skin_weights.bind_shape_matrix)

        joint_names = skeleton.joint_names()
        j_idx_map = {name: i for i, name in enumerate(joint_names)}

        j_src = ET.SubElement(skin, "source", {"id": f"{ctrl_id}-joints"})
        ET.SubElement(
            j_src, "Name_array", {"id": f"{ctrl_id}-joints-array", "count": str(len(joint_names))}
        ).text = " ".join(joint_names)
        j_tc = ET.SubElement(j_src, "technique_common")
        j_acc = ET.SubElement(
            j_tc,
            "accessor",
            {"source": f"#{ctrl_id}-joints-array", "count": str(len(joint_names)), "stride": "1"},
        )
        ET.SubElement(j_acc, "param", {"name": "JOINT", "type": "name"})

        ibm_flat = [v for j in skeleton.joints for v in j.inverse_bind_matrix]
        ibm_src = ET.SubElement(skin, "source", {"id": f"{ctrl_id}-bind_poses"})
        ET.SubElement(
            ibm_src,
            "float_array",
            {"id": f"{ctrl_id}-bind_poses-array", "count": str(len(ibm_flat))},
        ).text = _fmt_floats(ibm_flat)
        ibm_tc = ET.SubElement(ibm_src, "technique_common")
        ibm_acc = ET.SubElement(
            ibm_tc,
            "accessor",
            {
                "source": f"#{ctrl_id}-bind_poses-array",
                "count": str(len(joint_names)),
                "stride": "16",
            },
        )
        ET.SubElement(ibm_acc, "param", {"name": "TRANSFORM", "type": "float4x4"})

        flat_weights: list[float] = []
        vcounts: list[str] = []
        v_pairs: list[str] = []
        for entry in skin_weights.entries:
            vcounts.append(str(len(entry.weights)))
            for jname, w in zip(entry.joint_names, entry.weights, strict=False):
                ji = j_idx_map[jname]
                wi = len(flat_weights)
                flat_weights.append(w)
                v_pairs.append(f"{ji} {wi}")

        w_src = ET.SubElement(skin, "source", {"id": f"{ctrl_id}-weights"})
        ET.SubElement(
            w_src,
            "float_array",
            {"id": f"{ctrl_id}-weights-array", "count": str(len(flat_weights))},
        ).text = _fmt_floats(flat_weights)
        w_tc = ET.SubElement(w_src, "technique_common")
        w_acc = ET.SubElement(
            w_tc,
            "accessor",
            {"source": f"#{ctrl_id}-weights-array", "count": str(len(flat_weights)), "stride": "1"},
        )
        ET.SubElement(w_acc, "param", {"name": "WEIGHT", "type": "float"})

        joints_el = ET.SubElement(skin, "joints")
        ET.SubElement(joints_el, "input", {"semantic": "JOINT", "source": f"#{ctrl_id}-joints"})
        ET.SubElement(
            joints_el, "input", {"semantic": "INV_BIND_MATRIX", "source": f"#{ctrl_id}-bind_poses"}
        )

        vw_el = ET.SubElement(skin, "vertex_weights", {"count": str(len(skin_weights.entries))})
        ET.SubElement(
            vw_el, "input", {"semantic": "JOINT", "source": f"#{ctrl_id}-joints", "offset": "0"}
        )
        ET.SubElement(
            vw_el, "input", {"semantic": "WEIGHT", "source": f"#{ctrl_id}-weights", "offset": "1"}
        )
        ET.SubElement(vw_el, "vcount").text = " ".join(vcounts)
        ET.SubElement(vw_el, "v").text = " ".join(v_pairs)

    # Visual Scene
    lib_vs = ET.SubElement(root, "library_visual_scenes")
    vs = ET.SubElement(lib_vs, "visual_scene", {"id": "Scene", "name": "Scene"})

    if skeleton.joints:
        children_map: dict[str | None, list] = {}
        for j in skeleton.joints:
            children_map.setdefault(j.parent_name, []).append(j)

        def _emit_joint(parent_el: ET.Element, joint) -> None:
            jn = ET.SubElement(
                parent_el,
                "node",
                {"id": joint.name, "name": joint.name, "sid": joint.name, "type": "JOINT"},
            )
            ET.SubElement(jn, "matrix", {"sid": "transform"}).text = _fmt_floats(joint.bind_matrix)
            for ch in children_map.get(joint.name, []):
                _emit_joint(jn, ch)

        for root_j in children_map.get(None, []):
            _emit_joint(vs, root_j)

        mesh_node = ET.SubElement(vs, "node", {"id": mesh_name, "name": mesh_name, "type": "NODE"})
        inst = ET.SubElement(mesh_node, "instance_controller", {"url": f"#{ctrl_id}"})
        root_name = skeleton.joints[0].name
        ET.SubElement(inst, "skeleton").text = f"#{root_name}"
        bm = ET.SubElement(inst, "bind_material")
        tc = ET.SubElement(bm, "technique_common")
        ET.SubElement(
            tc, "instance_material", {"symbol": material_name, "target": f"#{material_name}"}
        )
    else:
        mesh_node = ET.SubElement(vs, "node", {"id": mesh_name, "name": mesh_name, "type": "NODE"})
        ET.SubElement(mesh_node, "instance_geometry", {"url": f"#{geo_id}"})

    scene = ET.SubElement(root, "scene")
    ET.SubElement(scene, "instance_visual_scene", {"url": "#Scene"})

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    ET.indent(root, space="  ")
    ET.ElementTree(root).write(out, encoding="utf-8", xml_declaration=True)
    return out
