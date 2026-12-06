"""M4.4 pixel-level QA tests for hair quality, UV seams, layer integrity, tablet, and workflow."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
from PySide6.QtWidgets import QApplication

from slskin_client.ui.main_window import MainWindow
from slskin_core.assets import SkinUVDomain, create_default_appearance_state
from slskin_core.brush_engine import BrushEngine, BrushPresetRegistry, render_brush_preview
from slskin_core.creator import TextureDocument, UVCoordinate2D
from slskin_core.paint_engine import PaintEngine, uv_to_pixel
from slskin_core.project_io import load_project, save_project


def test_hair_quality_left_right_independent_and_preview() -> None:
    pe = PaintEngine(width=256, height=256)
    be = BrushEngine(pe)
    reg = BrushPresetRegistry()
    doc = TextureDocument()
    layer = doc.paint_layers[0]

    # Left-only brow brush must not paint on right half (u >= 0.5)
    preset = reg.get("eyebrow_single_hair")
    assert preset.hair is not None
    preset.hair.side = "left"
    be.apply_stroke_segment(
        layer, UVCoordinate2D(u=0.75, v=0.6), UVCoordinate2D(u=0.75, v=0.6), preset
    )
    assert np.sum(pe.get_layer_buffer(layer.layer_id)[..., 3]) == 0

    be.apply_stroke_segment(
        layer, UVCoordinate2D(u=0.25, v=0.6), UVCoordinate2D(u=0.25, v=0.6), preset
    )
    assert np.sum(pe.get_layer_buffer(layer.layer_id)[..., 3]) > 0

    preview = render_brush_preview(preset)
    assert preview.size == (160, 56)
    assert np.std(np.array(preview)[..., :3]) > 1.0


def test_uv_seam_wrap_for_brow_lashes_and_hair_strand() -> None:
    reg = BrushPresetRegistry()
    for bid in ("eyebrow_single_hair", "upper_lash", "lower_lash", "hair_strand"):
        pe = PaintEngine(width=256, height=256)
        be = BrushEngine(pe)
        doc = TextureDocument()
        layer = doc.paint_layers[0]
        preset = reg.get(bid)
        assert preset.hair is not None
        preset.hair.angle_deg = 0.0
        preset.hair.length_px = 32.0

        # Start near right UV boundary u=0.96 -> wraps across u=1.0 to left boundary u~0.04
        be.apply_stroke_segment(
            layer, UVCoordinate2D(u=0.96, v=0.5), UVCoordinate2D(u=0.96, v=0.5), preset
        )
        buf = pe.get_layer_buffer(layer.layer_id)
        assert np.any(buf[:, 240:, 3] > 0)
        assert np.any(buf[:, :20, 3] > 0)


def test_uv_stretch_compensation_keeps_width_consistent() -> None:
    pe1 = PaintEngine(width=256, height=256)
    pe2 = PaintEngine(width=256, height=256)
    reg = BrushPresetRegistry()
    p = reg.get("hair_strand")
    d1, d2 = TextureDocument(), TextureDocument()
    l1, l2 = d1.paint_layers[0], d2.paint_layers[0]

    BrushEngine(pe1).apply_stroke_segment(
        l1, UVCoordinate2D(u=0.5, v=0.5), UVCoordinate2D(u=0.5, v=0.5), p, uv_scale=(1.0, 1.0)
    )
    BrushEngine(pe2).apply_stroke_segment(
        l2, UVCoordinate2D(u=0.5, v=0.5), UVCoordinate2D(u=0.5, v=0.5), p, uv_scale=(2.0, 0.5)
    )
    c1 = int(np.sum(pe1.get_layer_buffer(l1.layer_id)[..., 3] > 0))
    c2 = int(np.sum(pe2.get_layer_buffer(l2.layer_id)[..., 3] > 0))
    # Compensated strand pixel area stays within reasonable bounds (not 4x blown up)
    assert 0.5 * c1 <= c2 <= 1.8 * c1


def test_layer_50_percent_opacity_reload_group_lock_alpha_and_perf(tmp_path: Path) -> None:
    state = create_default_appearance_state("Opacity QA")
    doc = state.texture_doc
    assert isinstance(doc, TextureDocument)
    pe = PaintEngine(width=512, height=512)
    base = Image.new("RGBA", (512, 512), (200, 200, 200, 255))

    l1 = doc.paint_layers[0]
    pe.set_layer_buffer(l1.layer_id, np.full((512, 512, 4), (100, 100, 100, 255), dtype=np.uint8))
    doc.set_layer_opacity(l1.layer_id, 0.5)

    comp_before = pe.composite(base, doc, SkinUVDomain.HEAD)
    assert 145 <= comp_before.getpixel((256, 256))[0] <= 155

    save_project(tmp_path, state, pe)
    loaded_state, loaded_pe = load_project(tmp_path)
    assert loaded_state.texture_doc.paint_layers[0].opacity == 0.5
    comp_after = loaded_pe.composite(base, loaded_state.texture_doc, SkinUVDomain.HEAD)
    assert comp_after.getpixel((256, 256)) == comp_before.getpixel((256, 256))

    # Group opacity applied once (not double-counted)
    grp = doc.create_group("G")
    child = doc.add_paint_layer("C")
    doc.assign_to_group(child.layer_id, grp.layer_id)
    pe.set_layer_buffer(child.layer_id, np.full((512, 512, 4), (0, 0, 0, 255), dtype=np.uint8))
    doc.set_layer_opacity(l1.layer_id, 0.0)
    doc.set_layer_opacity(grp.layer_id, 0.5)
    comp_grp = pe.composite(base, doc, SkinUVDomain.HEAD)
    # 200 * 0.5 + 0 * 0.5 = 100
    assert 95 <= comp_grp.getpixel((256, 256))[0] <= 105

    # Lock alpha prevents painting on transparent pixels
    lock_layer = doc.add_paint_layer("LockAlpha")
    doc.set_layer_lock_alpha(lock_layer.layer_id, True)
    be = BrushEngine(pe)
    be.apply_stroke_segment(
        lock_layer,
        UVCoordinate2D(u=0.5, v=0.5),
        UVCoordinate2D(u=0.5, v=0.5),
        BrushPresetRegistry().get("hard_brush"),
    )
    assert np.sum(pe.get_layer_buffer(lock_layer.layer_id)[..., 3]) == 0

    # 25-layer compositing performance benchmark
    for i in range(25):
        extra = doc.add_paint_layer(f"Perf_{i}")
        pe.set_layer_buffer(
            extra.layer_id, np.full((512, 512, 4), (120, 120, 120, 40), dtype=np.uint8)
        )
    t0 = time.perf_counter()
    pe.composite(base, doc, SkinUVDomain.HEAD)
    assert (time.perf_counter() - t0) < 2.0


def test_tablet_pressure_scaling_and_preset_persistence_workflow(tmp_path: Path) -> None:
    pe = PaintEngine(width=256, height=256)
    be = BrushEngine(pe)
    reg = BrushPresetRegistry()
    doc = TextureDocument()
    l_low = doc.paint_layers[0]
    l_high = doc.add_paint_layer("HighPressure")

    preset = reg.get("basic_brush")
    preset.opacity = 1.0
    be.apply_stroke_segment(
        l_low, UVCoordinate2D(u=0.5, v=0.5), UVCoordinate2D(u=0.5, v=0.5), preset, pressure=0.25
    )
    be.apply_stroke_segment(
        l_high, UVCoordinate2D(u=0.5, v=0.5), UVCoordinate2D(u=0.5, v=0.5), preset, pressure=1.0
    )
    px, py = uv_to_pixel(0.5, 0.5, 256, 256)
    a_low = int(pe.get_layer_buffer(l_low.layer_id)[int(round(py)), int(round(px)), 3])
    a_high = int(pe.get_layer_buffer(l_high.layer_id)[int(round(py)), int(round(px)), 3])
    assert a_low < a_high

    # Preset save & load roundtrip
    preset_path = reg.save_preset("eyebrow_hair_flow", tmp_path / "custom_brow.json")
    loaded = reg.load_preset(preset_path)
    assert loaded.brush_id == "eyebrow_hair_flow"

    # UI workflow smoke: swatches + live preview
    app_qt = QApplication.instance() or QApplication(sys.argv[:1])
    win = MainWindow()
    win.show()
    win.open_creator_workspace()
    win.creator_ws.texture_editor.set_brush_color((168, 72, 78, 255))
    assert not win.creator_ws.texture_editor.brush_preview_label.pixmap().isNull()
    win.close()
    app_qt.processEvents()
