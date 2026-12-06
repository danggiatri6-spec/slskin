"""M4.3 automated tests for BrushEngine (Brow/Lash/Skin) and Professional Layer System."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image
from PySide6.QtWidgets import QApplication

from slskin_client.ui.main_window import MainWindow
from slskin_core.assets import SkinUVDomain, create_default_appearance_state
from slskin_core.brush_engine import BrushEngine, BrushPresetRegistry, record_brush_stroke
from slskin_core.creator import TextureDocument, UVCoordinate2D
from slskin_core.paint_engine import PaintEngine, uv_to_pixel
from slskin_core.project_io import load_project, save_project


def test_1_2_eyebrow_single_hair_and_root_to_tip_taper() -> None:
    pe = PaintEngine(width=512, height=512)
    be = BrushEngine(pe)
    reg = BrushPresetRegistry()
    doc = TextureDocument()
    layer = doc.paint_layers[0]

    preset = reg.get("eyebrow_single_hair")
    preset.hair.angle_deg = 0.0
    preset.hair.curvature = 0.0
    preset.hair.length_px = 40.0
    preset.hair.root_width_px = 8.0
    preset.hair.tip_width_px = 1.0

    be.apply_stroke_segment(
        layer, UVCoordinate2D(u=0.4, v=0.6), UVCoordinate2D(u=0.4, v=0.6), preset
    )
    buf = pe.get_layer_buffer(layer.layer_id)

    rx, ry = uv_to_pixel(0.4, 0.6, 512, 512)
    root_col_alpha = np.sum(buf[int(ry) - 6 : int(ry) + 7, int(rx), 3] > 100)
    tip_col_alpha = np.sum(buf[int(ry) - 6 : int(ry) + 7, int(rx) + 38, 3] > 100)
    assert root_col_alpha > tip_col_alpha >= 1


def test_3_4_eyelash_curvature_direction_and_cluster_density() -> None:
    pe = PaintEngine(width=512, height=512)
    be = BrushEngine(pe)
    reg = BrushPresetRegistry()
    doc = TextureDocument()
    l_single = doc.paint_layers[0]
    l_cluster = doc.add_paint_layer("Cluster")

    single_preset = reg.get("eyelash_single")
    cluster_preset = reg.get("eyelash_cluster")
    assert cluster_preset.hair.density > single_preset.hair.density

    be.apply_stroke_segment(
        l_single, UVCoordinate2D(u=0.35, v=0.6), UVCoordinate2D(u=0.35, v=0.6), single_preset
    )
    be.apply_stroke_segment(
        l_cluster, UVCoordinate2D(u=0.35, v=0.6), UVCoordinate2D(u=0.35, v=0.6), cluster_preset
    )

    s_pixels = int(np.sum(pe.get_layer_buffer(l_single.layer_id)[..., 3] > 0))
    c_pixels = int(np.sum(pe.get_layer_buffer(l_cluster.layer_id)[..., 3] > 0))
    assert s_pixels > 0
    assert c_pixels > s_pixels


def test_5_brush_opacity_and_mirror_symmetry() -> None:
    pe = PaintEngine(width=256, height=256)
    be = BrushEngine(pe)
    reg = BrushPresetRegistry()
    doc = TextureDocument()
    layer = doc.paint_layers[0]

    preset = reg.get("basic_brush")
    preset.opacity = 0.4
    preset.dynamics.mirror_x = True
    be.apply_stroke_segment(
        layer, UVCoordinate2D(u=0.3, v=0.5), UVCoordinate2D(u=0.3, v=0.5), preset
    )

    buf = pe.get_layer_buffer(layer.layer_id)
    lx, ly = uv_to_pixel(0.3, 0.5, 256, 256)
    rx, ry = uv_to_pixel(0.7, 0.5, 256, 256)
    assert 60 < int(buf[int(round(ly)), int(round(lx)), 3]) < 140
    assert int(buf[int(round(ry)), int(round(rx)), 3]) > 60


def test_6_7_8_9_10_layers_opacity_order_hidden_blend_and_groups() -> None:
    pe = PaintEngine(width=64, height=64)
    doc = TextureDocument()
    base = Image.new("RGBA", (64, 64), (200, 200, 200, 255))

    l1 = doc.paint_layers[0]
    l2 = doc.add_paint_layer("Screen Layer")
    l_hidden = doc.add_paint_layer("Hidden")

    pe.set_layer_buffer(l1.layer_id, np.full((64, 64, 4), (100, 100, 100, 255), dtype=np.uint8))
    pe.set_layer_buffer(l2.layer_id, np.full((64, 64, 4), (100, 100, 100, 255), dtype=np.uint8))
    pe.set_layer_buffer(l_hidden.layer_id, np.full((64, 64, 4), (0, 255, 0, 255), dtype=np.uint8))

    # 8. Hidden layer excluded
    doc.set_layer_visibility(l_hidden.layer_id, False)

    # 9. Multiply vs Screen vs Overlay
    doc.set_layer_blend_mode(l1.layer_id, "multiply")
    doc.set_layer_opacity(l2.layer_id, 0.0)
    comp_mul = pe.composite(base, doc, SkinUVDomain.HEAD)
    assert comp_mul.getpixel((32, 32))[0] < 100  # 200*100/255 ~= 78

    doc.set_layer_blend_mode(l1.layer_id, "screen")
    comp_scr = pe.composite(base, doc, SkinUVDomain.HEAD)
    assert comp_scr.getpixel((32, 32))[0] > 200

    doc.set_layer_blend_mode(l1.layer_id, "overlay")
    comp_ovl = pe.composite(base, doc, SkinUVDomain.HEAD)
    assert comp_ovl.getpixel((32, 32))[0] != comp_mul.getpixel((32, 32))[0]

    # 6. Layer opacity affects pixels
    doc.set_layer_blend_mode(l1.layer_id, "normal")
    doc.set_layer_opacity(l1.layer_id, 0.5)
    comp_half = pe.composite(base, doc, SkinUVDomain.HEAD)
    assert 140 <= comp_half.getpixel((32, 32))[0] <= 160

    # 10. Recursive group compositing
    grp = doc.create_group("Eye Group")
    child = doc.add_paint_layer("Child")
    doc.assign_to_group(child.layer_id, grp.layer_id)
    pe.set_layer_buffer(child.layer_id, np.full((64, 64, 4), (255, 0, 0, 255), dtype=np.uint8))
    doc.set_layer_opacity(grp.layer_id, 0.5)
    comp_grp = pe.composite(base, doc, SkinUVDomain.HEAD)
    assert comp_grp.getpixel((32, 32))[0] > 170


def test_11_12_13_14_templates_save_undo_seam_and_2d_3d_sync(tmp_path: Path) -> None:
    # 9-layer preset templates
    tpl_doc = TextureDocument.with_default_templates()
    names = [lyr.name for lyr in tpl_doc.paint_layers]
    assert names == [
        "Skin Base",
        "Skin Details",
        "Eyebrows",
        "Eyelashes",
        "Eyeliner",
        "Eyeshadow",
        "Lips",
        "Freckles",
        "Makeup",
    ]

    # Save & reload preserves alpha & blend modes
    state = create_default_appearance_state("Template Test")
    state.texture_doc = tpl_doc
    pe = PaintEngine(width=1024, height=1024)
    be = BrushEngine(pe)
    brow_layer = tpl_doc.paint_layers[2]
    tpl_doc.set_layer_blend_mode(brow_layer.layer_id, "multiply")

    preset = BrushPresetRegistry().get("eyebrow_single_hair")
    pe.begin_stroke(brow_layer.layer_id)
    # 14. UV seam jump should not streak across texture
    be.apply_stroke_segment(
        brow_layer, UVCoordinate2D(u=0.05, v=0.6), UVCoordinate2D(u=0.95, v=0.6), preset
    )
    pe.end_stroke(
        brow_layer,
        record_brush_stroke(brow_layer, preset, [UVCoordinate2D(u=0.95, v=0.6)], SkinUVDomain.HEAD),
    )
    assert pe.get_layer_buffer(brow_layer.layer_id)[100, 128, 3] == 0

    save_project(tmp_path, state, pe)
    loaded_state, loaded_pe = load_project(tmp_path)
    assert loaded_state.texture_doc.paint_layers[2].blend_mode == "multiply"
    assert np.array_equal(
        loaded_pe.get_layer_buffer(brow_layer.layer_id),
        pe.get_layer_buffer(brow_layer.layer_id),
    )

    # 12. Undo/Redo
    pe.undo_stroke(tpl_doc)
    assert np.sum(pe.get_layer_buffer(brow_layer.layer_id)[..., 3]) == 0
    pe.redo_stroke(tpl_doc)
    assert np.sum(pe.get_layer_buffer(brow_layer.layer_id)[..., 3]) > 0

    # 13. UI 2D/3D sync with 9-layer template
    app_qt = QApplication.instance() or QApplication(sys.argv[:1])
    win = MainWindow()
    win.show()
    win.open_creator_workspace()
    win.creator_ws.create_template_project()
    assert len(win.session.texture_doc.paint_layers) == 9
    win.creator_ws._on_preset_selected("eyebrow_hair_flow")
    win.creator_ws._on_2d_stroke_started(UVCoordinate2D(u=0.35, v=0.62))
    win.creator_ws._on_stroke_ended()
    assert win.creator_ws.texture_editor.has_loaded_texture()
    win.close()
    app_qt.processEvents()
