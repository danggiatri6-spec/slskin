"""M5 end-to-end automated tests for SL Mesh, UV Islands, Photo2Skin, Morph, Bento, and Export."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from PySide6.QtWidgets import QApplication

from slskin_client.ui.main_window import MainWindow
from slskin_core.bento import (
    create_test_bento_skeleton,
    process_skin_weights,
    validate_skeleton,
)
from slskin_core.mesh import (
    SkinWeightTable,
    SLMeshData,
    VertexWeightEntry,
    import_dae_mesh,
    load_mesh_bundle,
    save_mesh_bundle,
    validate_mesh_topology,
)
from slskin_core.mesh.mesh_profile import SLMeshProfile
from slskin_core.mesh.skeleton import SkeletonHierarchy, SkeletonJoint
from slskin_core.morph import MorphEngine, VertexMorphTarget, validate_morphed_mesh
from slskin_core.photo2skin import Photo2SkinPipeline, PhotoViewAngle, load_photo_input
from slskin_core.sl_export import (
    LODBundle,
    TextureExportProfile,
    apply_uv_island_edge_bleed,
    export_bento_dae,
    export_sl_texture,
    export_sl_texture_bundle,
)
from slskin_core.test_assets import generate_test_uv_texture
from slskin_core.uv import UVIslandDetector, UVProfileRegistry

_RIGGED_POLYLIST_DAE = """<?xml version="1.0" encoding="utf-8"?>
<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">
  <asset><unit name="meter" meter="1"/><up_axis>Y_UP</up_axis></asset>
  <library_geometries>
    <geometry id="QuadMesh" name="QuadMesh">
      <mesh>
        <source id="pos">
          <float_array id="pos-arr" count="12">0 0 0 1 0 0 1 1 0 0 1 0</float_array>
          <technique_common>
            <accessor source="#pos-arr" count="4" stride="3">
              <param name="X" type="float"/>
              <param name="Y" type="float"/>
              <param name="Z" type="float"/>
            </accessor>
          </technique_common>
        </source>
        <source id="uv">
          <float_array id="uv-arr" count="8">0.1 0.1 0.9 0.1 0.9 0.9 0.1 0.9</float_array>
          <technique_common>
            <accessor source="#uv-arr" count="4" stride="2">
              <param name="S" type="float"/><param name="T" type="float"/>
            </accessor>
          </technique_common>
        </source>
        <vertices id="verts"><input semantic="POSITION" source="#pos"/></vertices>
        <polylist material="skin_mat" count="1">
          <input semantic="VERTEX" source="#verts" offset="0"/>
          <input semantic="TEXCOORD" source="#uv" offset="1"/>
          <vcount>4</vcount>
          <p>0 0 1 1 2 2 3 3</p>
        </polylist>
      </mesh>
    </geometry>
  </library_geometries>
  <library_controllers>
    <controller id="QuadSkin">
      <skin source="#QuadMesh">
        <bind_shape_matrix>1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1</bind_shape_matrix>
        <source id="joints">
          <Name_array id="joints-arr" count="2">mPelvis mHead</Name_array>
        </source>
        <source id="ibms">
          <float_array id="ibms-arr" count="32">
            1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1
            1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1
          </float_array>
        </source>
        <source id="weights">
          <float_array id="weights-arr" count="2">0.3 0.7</float_array>
        </source>
        <joints>
          <input semantic="JOINT" source="#joints"/>
          <input semantic="INV_BIND_MATRIX" source="#ibms"/>
        </joints>
        <vertex_weights count="4">
          <input semantic="JOINT" source="#joints" offset="0"/>
          <input semantic="WEIGHT" source="#weights" offset="1"/>
          <vcount>2 1 1 1</vcount>
          <v>0 0 1 1 1 1 1 1 0 0</v>
        </vertex_weights>
      </skin>
    </controller>
  </library_controllers>
  <library_visual_scenes>
    <visual_scene id="Scene">
      <node id="mPelvis" name="mPelvis" type="JOINT">
        <matrix>1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1</matrix>
        <node id="mHead" name="mHead" type="JOINT">
          <matrix>1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1</matrix>
        </node>
      </node>
    </visual_scene>
  </library_visual_scenes>
</COLLADA>
"""


def test_m5_1_dae_polylist_skeleton_weights_and_bundle(tmp_path: Path) -> None:
    dae_path = tmp_path / "rigged_quad.dae"
    dae_path.write_text(_RIGGED_POLYLIST_DAE, encoding="utf-8")

    mesh = import_dae_mesh(dae_path, domain="head")
    assert len(mesh.faces) == 2  # Quad polylist triangulated to 2 tris
    assert mesh.skeleton.joint_names() == ["mPelvis", "mHead"]
    assert len(mesh.skin_weights.entries) == 4
    assert mesh.skin_weights.entries[0].joint_names == ["mPelvis", "mHead"]

    bundle_dir = tmp_path / "bundle"
    save_mesh_bundle(bundle_dir, mesh)
    reloaded = load_mesh_bundle(bundle_dir)
    assert np.array_equal(reloaded.positions, mesh.positions)
    assert reloaded.skeleton.joint_names() == ["mPelvis", "mHead"]

    # Non-manifold check: 3 faces sharing edge (0, 1)
    pos = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1]], dtype=np.float32)
    norms = np.tile([0, 0, 1], (5, 1)).astype(np.float32)
    uvs = np.zeros((5, 2), dtype=np.float32)
    faces = np.array([[0, 1, 2], [0, 1, 3], [0, 1, 4]], dtype=np.int32)
    rep = validate_mesh_topology(pos, norms, uvs, faces, ["m"])
    assert rep.non_manifold_edge_count == 1


def test_m5_2_uv_islands_seams_and_calibration_registry(tmp_path: Path) -> None:
    pos = np.array(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 0], [1, 0, 0], [0, -1, 0]], dtype=np.float32
    )
    uvs = np.array(
        [[0.1, 0.5], [0.4, 0.5], [0.25, 0.8], [0.6, 0.5], [0.9, 0.5], [0.75, 0.2]],
        dtype=np.float32,
    )
    faces = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int32)

    islands = UVIslandDetector.detect_islands(uvs, faces)
    assert len(islands) == 2
    seams = UVIslandDetector.detect_seams(pos, uvs, faces)
    assert len(seams) == 1

    reg = UVProfileRegistry()
    prof = reg.create_unverified_for_mesh("sl_head_test", domain="head")
    assert len(prof.regions) == 14
    assert all(r.calibration_status == "UNVERIFIED" for r in prof.regions.values())
    saved = prof.save(tmp_path / "uv_cal.json")
    loaded = prof.load(saved)
    assert loaded.sha256 == prof.sha256


def test_m5_3_photo2skin_end_to_end_pipeline(tmp_path: Path) -> None:
    # Create synthetic portrait photo (JPG) with skin-colored face ellipse
    photo = Image.new("RGB", (256, 256), (40, 50, 70))
    draw = ImageDraw.Draw(photo)
    draw.ellipse([56, 36, 200, 220], fill=(215, 165, 138))
    photo_path = tmp_path / "front_face.jpg"
    photo.save(photo_path, format="JPEG")

    meta, rgba = load_photo_input(photo_path, view_angle=PhotoViewAngle.FRONT, target_domain="head")
    assert meta.format == "JPG"

    base = generate_test_uv_texture(size=256)
    res = Photo2SkinPipeline().run([(meta, rgba)], base, target_size=256)
    assert res.quality.passed is True
    assert res.texture_rgba.size == (256, 256)
    assert len(res.landmarks) == 1


def test_m5_4_real_vertex_morph_engine_and_undo(tmp_path: Path) -> None:
    pos = np.array([[0, 0, 0.65], [0.2, 0, 0.65], [0, 0.2, 0.65]], dtype=np.float32)
    uvs = np.array([[0.5, 0.5], [0.6, 0.5], [0.5, 0.6]], dtype=np.float32)
    faces = np.array([[0, 1, 2]], dtype=np.int32)

    engine = MorphEngine(pos, faces)
    assert len(engine.registry.all_targets()) == 7
    deformed = engine.set_weight("nose_bridge_height", 0.8)
    assert not np.array_equal(deformed, pos)

    qa = validate_morphed_mesh(pos, deformed, uvs, uvs)
    assert qa.passed is True

    reverted = engine.undo()
    assert np.allclose(reverted, pos)
    redone = engine.redo()
    assert np.allclose(redone, deformed)

    target = engine.registry.get("nose_bridge_height")
    target.save(tmp_path)
    loaded_t = VertexMorphTarget.load(tmp_path, "nose_bridge_height")
    assert np.allclose(loaded_t.delta_positions, target.delta_positions)


def test_m5_5_sl_texture_export_edge_bleed_png_and_tga(tmp_path: Path) -> None:
    img = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
    arr = np.array(img, dtype=np.uint8)
    arr[64:192, 64:192] = (210, 160, 130, 255)
    src = Image.fromarray(arr, mode="RGBA")
    mask = np.zeros((256, 256), dtype=bool)
    mask[64:192, 64:192] = True

    bled = apply_uv_island_edge_bleed(src, mask, padding_px=8)
    bled_arr = np.array(bled)
    # Interior preserved
    assert tuple(bled_arr[128, 128]) == (210, 160, 130, 255)
    # Exterior padded (no black contamination)
    assert tuple(bled_arr[60, 128, :3]) == (210, 160, 130)

    out_png, m_png = export_sl_texture(
        src, tmp_path, TextureExportProfile(texture_region="head", resolution=1024, format="PNG")
    )
    assert out_png.exists() and m_png.resolution == 1024

    out_tga, m_tga = export_sl_texture(
        src,
        tmp_path,
        TextureExportProfile(
            texture_region="head", resolution=2048, format="TGA", color_mode="RGB"
        ),
    )
    assert out_tga.exists() and m_tga.format == "TGA"

    bundle = export_sl_texture_bundle(
        {"head": src, "upper_body": src, "lower_body": src}, tmp_path / "batch", resolution=1024
    )
    assert set(bundle.keys()) == {"head", "upper_body", "lower_body"}


def test_m5_6_7_bento_weights_and_dae_export_roundtrip(tmp_path: Path) -> None:
    skel = create_test_bento_skeleton()
    assert validate_skeleton(skel).is_valid is True

    # Cycle detection
    bad_skel = SkeletonHierarchy(
        joints=[SkeletonJoint(name="A", parent_name="B"), SkeletonJoint(name="B", parent_name="A")]
    )
    assert validate_skeleton(bad_skel).has_cycle is True

    # 6-bone influence truncated to 4 and normalized to 1.0
    table = SkinWeightTable(
        vertex_count=3,
        entries=[
            VertexWeightEntry(
                joint_names=["mPelvis", "mTorso", "mChest", "mNeck", "mHead", "mFaceRoot"],
                weights=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
            ),
            VertexWeightEntry(joint_names=["mHead"], weights=[1.0]),
            VertexWeightEntry(),  # zero-weight
        ],
    )
    norm_table, w_rep = process_skin_weights(table, skel, zero_weight_policy="assign_root")
    assert w_rep.truncated_vertices == 1
    assert w_rep.zero_weight_vertices == 1
    assert len(norm_table.entries[0].weights) == 4
    assert abs(sum(norm_table.entries[0].weights) - 1.0) < 1e-5

    pos = np.array([[0, 0, 0], [1, 0, 0], [0.5, 1, 0]], dtype=np.float32)
    norms = np.tile([0, 0, 1], (3, 1)).astype(np.float32)
    uvs = np.array([[0.1, 0.1], [0.9, 0.1], [0.5, 0.9]], dtype=np.float32)
    faces = np.array([[0, 1, 2]], dtype=np.int32)
    val_rep = validate_mesh_topology(pos, norms, uvs, faces, ["sl_skin"])
    mesh = SLMeshData(
        positions=pos,
        normals=norms,
        uvs=uvs,
        faces=faces,
        material_groups=["sl_skin"],
        profile=SLMeshProfile(
            name="test_bento_head",
            source_format="dae",
            source_sha256="abc",
            validation=val_rep,
        ),
        skeleton=skel,
        skin_weights=norm_table,
    )

    dae_out, dae_rep = export_bento_dae(
        mesh, tmp_path / "exported_bento.dae", lod_bundle=LODBundle(mesh)
    )
    assert dae_out.exists()
    assert dae_rep.file_generated is True
    assert dae_rep.dae_self_check_passed is True
    assert dae_rep.sl_viewer_import_verified is False
    assert any(item.status == "NOT_GENERATED" for item in dae_rep.lod_statuses)


def test_m5_8_ui_photo2skin_to_creator_and_sl_export(tmp_path: Path) -> None:
    app_qt = QApplication.instance() or QApplication(sys.argv[:1])
    photo = Image.new("RGB", (128, 128), (40, 50, 70))
    ImageDraw.Draw(photo).ellipse([24, 16, 104, 112], fill=(215, 165, 138))
    p_path = tmp_path / "p.png"
    photo.save(p_path)

    win = MainWindow()
    win.show()
    win.photo2skin_ws.add_photo_file(str(p_path))
    win.photo2skin_ws._on_prepare_project()
    win.photo2skin_ws._on_accept_to_creator()
    assert win.tabs.currentWidget() is win.creator_ws

    # Morph slider drives real vertex positions
    base_pos = win.session.morph_engine.compute_positions().copy()
    win.creator_ws._on_slider_changed("nose_bridge_height", 0.7)
    new_pos = win.session.morph_engine.compute_positions()
    assert not np.array_equal(base_pos, new_pos)

    # Export SL texture + Bento DAE from Creator
    win.creator_ws._on_export_sl_texture(
        {
            "output_dir": str(tmp_path),
            "format": "PNG",
            "resolution": 1024,
            "color_mode": "RGBA",
            "padding_px": 8,
        }
    )
    win.creator_ws._on_export_bento_dae(str(tmp_path / "ui_out.dae"))
    assert (tmp_path / "ui_out.dae").exists()

    win.close()
    app_qt.processEvents()
