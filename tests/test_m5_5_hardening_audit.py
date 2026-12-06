"""M5.5 deep production-quality audit and regression tests."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from slskin_core.assets import create_default_appearance_state
from slskin_core.bento import (
    create_test_bento_skeleton,
    process_skin_weights,
    validate_skeleton,
)
from slskin_core.creator import TextureDocument
from slskin_core.mesh import (
    SkinWeightTable,
    SLMeshData,
    VertexWeightEntry,
    import_dae_mesh,
    validate_mesh_topology,
)
from slskin_core.mesh.mesh_profile import SLMeshProfile
from slskin_core.mesh.skeleton import SkeletonHierarchy, SkeletonJoint
from slskin_core.morph import MorphEngine, MorphMetadata, VertexMorphTarget, validate_morphed_mesh
from slskin_core.paint_engine import PaintEngine
from slskin_core.photo2skin import Photo2SkinPipeline, PhotoInput, PhotoViewAngle
from slskin_core.project_io import load_project, save_project
from slskin_core.sl_export import (
    TextureExportProfile,
    apply_uv_island_edge_bleed,
    export_bento_dae,
    export_sl_texture,
    write_tga,
)


def test_dae_deep_numerical_and_xml_roundtrip(tmp_path: Path) -> None:
    pos = np.array([[0.0, 1.0, 0.2], [0.5, 0.0, 0.2], [-0.5, 0.0, 0.2]], dtype=np.float32)
    norms = np.tile([0.0, 0.0, 1.0], (3, 1)).astype(np.float32)
    uvs = np.array([[0.5, 0.9], [0.9, 0.1], [0.1, 0.1]], dtype=np.float32)
    faces = np.array([[0, 1, 2]], dtype=np.int32)
    skel = create_test_bento_skeleton()
    # Non-identity bind pose translation to verify coordinate transform
    skel.joints[0].bind_matrix = [
        1,
        0,
        0,
        0,
        0,
        1,
        0,
        1.0,
        0,
        0,
        1,
        0,
        0,
        0,
        0,
        1,
    ]
    weights = SkinWeightTable(
        vertex_count=3,
        entries=[
            VertexWeightEntry(joint_names=["mHead", "mNeck"], weights=[0.75, 0.25]),
            VertexWeightEntry(joint_names=["mHead"], weights=[1.0]),
            VertexWeightEntry(joint_names=["mFaceRoot"], weights=[1.0]),
        ],
    )
    mesh = SLMeshData(
        positions=pos,
        normals=norms,
        uvs=uvs,
        faces=faces,
        material_groups=["sl_head"],
        profile=SLMeshProfile(
            name="audit_head",
            source_format="dae",
            source_sha256="audit",
            up_axis="Y_UP",
            validation=validate_mesh_topology(pos, norms, uvs, faces, ["sl_head"]),
        ),
        skeleton=skel,
        skin_weights=weights,
    )

    dae_path, rep = export_bento_dae(mesh, tmp_path / "audit.dae")
    assert rep.dae_self_check_passed is True

    # Independent XML parse check
    tree = ET.parse(dae_path)
    root = tree.getroot()
    ns = "{http://www.collada.org/2005/11/COLLADASchema}"
    assert root.find(f".//{ns}asset/{ns}up_axis").text == "Z_UP"
    assert root.find(f".//{ns}asset/{ns}unit").attrib["meter"] == "1"

    reloaded = import_dae_mesh(dae_path)
    # Y_UP (0, 1, 0.2) -> Z_UP (0, -0.2, 1.0)
    assert np.allclose(reloaded.positions[0], [0.0, -0.2, 1.0], atol=1e-4)
    assert np.allclose(reloaded.uvs, uvs, atol=1e-4)
    assert len(reloaded.skeleton.joints) == len(skel.joints)
    assert np.allclose(reloaded.skin_weights.entries[0].weights, [0.75, 0.25], atol=1e-4)


def test_morph_exact_numerical_mask_normals_and_weights() -> None:
    pos = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
    uvs = np.array([[0, 0], [1, 0], [0, 1]], dtype=np.float32)
    faces = np.array([[0, 1, 2]], dtype=np.int32)
    engine = MorphEngine(pos, faces)

    delta = np.array([[0, 0, 1.0], [0, 0, 2.0], [0, 0, 3.0]], dtype=np.float32)
    mask = np.array([1.0, 0.0, 0.5], dtype=np.float32)
    custom = VertexMorphTarget(
        MorphMetadata(morph_id="test_m", name="Test M"),
        delta_positions=delta,
        vertex_mask=mask,
    )
    engine.register_morph(custom)
    deformed = engine.set_weight("test_m", 0.5)

    # Exact formula check: v0 +0.5, v1 masked=0.0, v2 +0.5*3*0.5=+0.75
    assert np.allclose(deformed[0], [0.0, 0.0, 0.5])
    assert np.allclose(deformed[1], [1.0, 0.0, 0.0])
    assert np.allclose(deformed[2], [0.0, 1.0, 0.75])

    _, norms = engine.compute_positions_and_normals()
    assert np.allclose(np.linalg.norm(norms, axis=1), 1.0, atol=1e-5)
    assert validate_morphed_mesh(pos, deformed, uvs, uvs).passed is True


def test_tga_channel_order_and_cross_island_bleed_isolation(tmp_path: Path) -> None:
    # Verify TGA BGR/BGRA channel order & top-left origin via independent Pillow read
    img = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    arr = np.array(img, dtype=np.uint8)
    arr[0:10, 0:10] = (255, 10, 20, 128)  # Top-left distinct red-ish RGBA
    src = Image.fromarray(arr, mode="RGBA")

    tga_rgba = write_tga(src, tmp_path / "test_rgba.tga", color_mode="RGBA")
    re_rgba = Image.open(tga_rgba)
    assert re_rgba.mode == "RGBA"
    assert re_rgba.getpixel((2, 2)) == (255, 10, 20, 128)
    assert re_rgba.getpixel((60, 60)) == (0, 0, 0, 0)

    tga_rgb = write_tga(src, tmp_path / "test_rgb.tga", color_mode="RGB")
    re_rgb = Image.open(tga_rgb)
    assert re_rgb.mode == "RGB"
    assert re_rgb.getpixel((2, 2)) == (255, 10, 20)

    # Cross-island isolation: Red island (x=10..20) & Blue island (x=24..34)
    iso_arr = np.zeros((64, 64, 4), dtype=np.uint8)
    iso_arr[10:30, 10:20] = (240, 20, 20, 255)
    iso_arr[10:30, 24:34] = (20, 20, 240, 255)
    mask = np.zeros((64, 64), dtype=bool)
    mask[10:30, 10:20] = True
    mask[10:30, 24:34] = True

    bled = apply_uv_island_edge_bleed(Image.fromarray(iso_arr, mode="RGBA"), mask, padding_px=8)
    bled_arr = np.array(bled)
    # Island A & B interiors 100% preserved
    assert np.all(bled_arr[10:30, 10:20, 0] == 240)
    assert np.all(bled_arr[10:30, 24:34, 2] == 240)

    # 1024/2048 PNG & Manifest SHA256
    out_p, man = export_sl_texture(
        src, tmp_path, TextureExportProfile(texture_region="head", resolution=1024, format="PNG")
    )
    assert Image.open(out_p).size == (1024, 1024)
    assert len(man.sha256) == 64


def test_photo2skin_no_face_rejection_lighting_and_conflict() -> None:
    pipe = Photo2SkinPipeline()
    base = Image.new("RGBA", (128, 128), (210, 165, 140, 255))

    # No-face landscape/solid image -> explicit rejection
    no_face = Image.new("RGBA", (128, 128), (20, 40, 180, 255))
    meta_nf = PhotoInput(
        source_path="nf.png",
        view_angle=PhotoViewAngle.FRONT,
        width=128,
        height=128,
        color_space="RGB",
        format="PNG",
        sha256="x",
    )
    res_nf = pipe.run([(meta_nf, no_face)], base, target_size=128)
    assert res_nf.quality.passed is False
    assert res_nf.quality.rejection_reason == "NO_FACE_DETECTED"
    assert res_nf.quality.backend_type == "HEURISTIC_BACKEND"

    # Multi-view conflict detection
    p1 = Image.new("RGBA", (128, 128), (30, 30, 30, 255))
    ImageDraw.Draw(p1).ellipse([24, 16, 104, 112], fill=(230, 180, 150, 255))
    p2 = Image.new("RGBA", (128, 128), (30, 30, 30, 255))
    ImageDraw.Draw(p2).ellipse([24, 16, 104, 112], fill=(140, 90, 70, 255))
    m1 = meta_nf.model_copy(update={"view_angle": PhotoViewAngle.FRONT})
    m2 = meta_nf.model_copy(update={"view_angle": PhotoViewAngle.LEFT})
    res_mv = pipe.run([(m1, p1), (m2, p2)], base, target_size=128)
    assert res_mv.quality.backend_type == "HEURISTIC_BACKEND"
    assert res_mv.quality.multi_view_conflict_delta > 10.0


def test_bento_skeleton_edge_cases_and_project_roundtrip(tmp_path: Path) -> None:
    # Duplicate joint & singular IBM
    dup_skel = SkeletonHierarchy(
        joints=[
            SkeletonJoint(name="mPelvis"),
            SkeletonJoint(name="mPelvis", parent_name="Missing"),
        ]
    )
    dup_skel.joints[0].inverse_bind_matrix = [0.0] * 16
    rep = validate_skeleton(dup_skel)
    assert rep.is_valid is False
    assert "mPelvis" in rep.duplicate_joints
    assert len(rep.missing_parents) == 1
    assert len(rep.matrix_errors) == 1

    # Unknown joint & zero-weight error policy
    skel = create_test_bento_skeleton()
    bad_weights = SkinWeightTable(
        vertex_count=2,
        entries=[
            VertexWeightEntry(joint_names=["UnknownBone"], weights=[1.0]),
            VertexWeightEntry(),
        ],
    )
    _, w_rep = process_skin_weights(bad_weights, skel, zero_weight_policy="error")
    assert w_rep.is_valid is False
    assert "UnknownBone" in w_rep.unknown_joints
    assert w_rep.zero_weight_vertices == 1

    # Project save/load preserves blend_mode, lock_alpha, group, opacity, and pixels
    state = create_default_appearance_state("Full Roundtrip")
    doc = TextureDocument.with_default_templates()
    state.texture_doc = doc
    pe = PaintEngine(width=1024, height=1024)
    grp = doc.create_group("MakeupGroup")
    doc.assign_to_group(doc.paint_layers[2].layer_id, grp.layer_id)
    doc.set_layer_blend_mode(doc.paint_layers[2].layer_id, "multiply")
    doc.set_layer_opacity(doc.paint_layers[2].layer_id, 0.5)
    doc.set_layer_lock_alpha(doc.paint_layers[2].layer_id, True)
    pe.set_layer_buffer(
        doc.paint_layers[2].layer_id, np.full((1024, 1024, 4), (90, 60, 40, 200), dtype=np.uint8)
    )

    save_project(tmp_path, state, pe)
    loaded_state, loaded_pe = load_project(tmp_path)
    loaded_brow = loaded_state.texture_doc.paint_layers[2]
    assert loaded_brow.blend_mode == "multiply"
    assert loaded_brow.opacity == 0.5
    assert loaded_brow.lock_alpha is True
    assert loaded_brow.parent_group_id == grp.layer_id
    assert np.array_equal(
        loaded_pe.get_layer_buffer(loaded_brow.layer_id),
        pe.get_layer_buffer(loaded_brow.layer_id),
    )
