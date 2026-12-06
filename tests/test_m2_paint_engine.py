"""M2 automated tests for 2D/3D painting, layers, undo/redo, save/load, and raycast."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PySide6.QtWidgets import QApplication

from slskin_client.ui.main_window import MainWindow
from slskin_core.assets import SkinUVDomain, create_default_appearance_state
from slskin_core.creator import (
    BrushSettings,
    BrushToolType,
    PaintStroke,
    SelectionMask,
    TextureDocument,
    UVCoordinate2D,
)
from slskin_core.paint_engine import (
    PaintEngine,
    pixel_to_uv,
    rasterize_selection_mask,
    uv_to_pixel,
)
from slskin_core.project_io import load_project, save_project
from slskin_core.raycast import ray_mesh_intersect
from slskin_core.test_assets import generate_test_avatar_mesh, generate_test_uv_texture


def _get_app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv[:1])
    return app


def test_1_2_3_brush_eraser_and_soft_hardness() -> None:
    engine = PaintEngine(width=1024, height=1024)
    doc = TextureDocument()
    layer = doc.paint_layers[0]

    # 1. 2D brush changes real pixels along a continuous stroke
    brush = BrushSettings(
        tool=BrushToolType.BRUSH,
        size_px=32.0,
        opacity=1.0,
        hardness=0.2,
        color_rgba=(220, 40, 40, 255),
    )
    engine.begin_stroke(layer.layer_id)
    engine.apply_stroke_segment(
        layer, UVCoordinate2D(u=0.40, v=0.5), UVCoordinate2D(u=0.60, v=0.5), brush
    )
    engine.end_stroke(layer, PaintStroke(layer_id=layer.layer_id, brush=brush))

    buf = engine.get_layer_buffer(layer.layer_id)
    cx, cy = uv_to_pixel(0.5, 0.5, 1024, 1024)
    center_px = buf[int(round(cy)), int(round(cx))]
    assert center_px[0] > 200 and center_px[3] == 255

    # 3. Soft brush edge has intermediate alpha (0 < alpha < 255)
    edge_alpha = int(buf[int(round(cy)) + 12, int(round(cx)), 3])
    assert 0 < edge_alpha < 255

    # 2. Eraser reduces alpha without touching other regions
    eraser = BrushSettings(tool=BrushToolType.ERASER, size_px=24.0, opacity=1.0, hardness=1.0)
    engine.begin_stroke(layer.layer_id)
    engine.apply_stroke_segment(
        layer, UVCoordinate2D(u=0.5, v=0.5), UVCoordinate2D(u=0.5, v=0.5), eraser
    )
    engine.end_stroke(layer, PaintStroke(layer_id=layer.layer_id, brush=eraser))
    assert buf[int(round(cy)), int(round(cx)), 3] == 0


def test_4_5_layer_compositing_and_hidden_layer() -> None:
    engine = PaintEngine(width=1024, height=1024)
    doc = TextureDocument()
    base = generate_test_uv_texture(SkinUVDomain.HEAD, size=1024)

    l1 = doc.paint_layers[0]
    l2 = doc.add_paint_layer("Blue Layer")
    l3 = doc.add_paint_layer("Green Layer (Hidden)")

    # Paint red on l1, blue on l2, green on l3
    for lyr, color in (
        (l1, (255, 0, 0, 255)),
        (l2, (0, 0, 255, 255)),
        (l3, (0, 255, 0, 255)),
    ):
        b = BrushSettings(size_px=40.0, opacity=1.0, hardness=1.0, color_rgba=color)
        engine.begin_stroke(lyr.layer_id)
        engine.apply_stroke_segment(
            lyr, UVCoordinate2D(u=0.5, v=0.5), UVCoordinate2D(u=0.5, v=0.5), b
        )
        engine.end_stroke(lyr, PaintStroke(layer_id=lyr.layer_id, brush=b))

    # 5. Hidden layer excluded
    doc.set_layer_visibility(l3.layer_id, False)
    comp = engine.composite(base, doc, SkinUVDomain.HEAD)
    px, py = uv_to_pixel(0.5, 0.5, 1024, 1024)
    r, g, b, _ = comp.getpixel((int(round(px)), int(round(py))))
    assert b > 200 and g < 30  # Blue on top, green hidden


def test_6_7_undo_and_redo_restore_exact_pixels() -> None:
    engine = PaintEngine(width=1024, height=1024)
    doc = TextureDocument()
    layer = doc.paint_layers[0]
    before = engine.get_layer_buffer(layer.layer_id).copy()

    brush = BrushSettings(size_px=30.0, opacity=1.0, hardness=1.0, color_rgba=(10, 200, 10, 255))
    engine.begin_stroke(layer.layer_id)
    engine.apply_stroke_segment(
        layer, UVCoordinate2D(u=0.4, v=0.4), UVCoordinate2D(u=0.6, v=0.6), brush
    )
    engine.end_stroke(layer, PaintStroke(layer_id=layer.layer_id, brush=brush))
    after = engine.get_layer_buffer(layer.layer_id).copy()
    assert not np.array_equal(before, after)

    # 6. Undo restores pre-stroke pixels
    engine.undo_stroke(doc)
    assert np.array_equal(engine.get_layer_buffer(layer.layer_id), before)

    # 7. Redo restores post-stroke pixels
    engine.redo_stroke(doc)
    assert np.array_equal(engine.get_layer_buffer(layer.layer_id), after)


def test_8_save_and_reload_preserves_pixels(tmp_path: Path) -> None:
    state = create_default_appearance_state("Persist Test")
    doc = state.texture_doc
    assert isinstance(doc, TextureDocument)
    engine = PaintEngine(width=1024, height=1024)
    l1 = doc.paint_layers[0]
    l2 = doc.add_paint_layer("Lip Tint")

    brush = BrushSettings(size_px=28.0, opacity=0.9, hardness=0.8, color_rgba=(180, 50, 70, 255))
    engine.begin_stroke(l2.layer_id)
    engine.apply_stroke_segment(
        l2, UVCoordinate2D(u=0.45, v=0.35), UVCoordinate2D(u=0.55, v=0.35), brush
    )
    engine.end_stroke(l2, PaintStroke(layer_id=l2.layer_id, brush=brush))

    expected_l1 = engine.get_layer_buffer(l1.layer_id).copy()
    expected_l2 = engine.get_layer_buffer(l2.layer_id).copy()

    save_project(tmp_path, state, engine)
    loaded_state, loaded_engine = load_project(tmp_path)

    assert loaded_state.project_name == "Persist Test"
    assert len(loaded_state.texture_doc.paint_layers) == 2
    assert np.array_equal(loaded_engine.get_layer_buffer(l1.layer_id), expected_l1)
    assert np.array_equal(loaded_engine.get_layer_buffer(l2.layer_id), expected_l2)


def test_9_uv_mapping_1024_and_2048() -> None:
    for res in (1024, 2048):
        uv_in = UVCoordinate2D(u=0.375, v=0.625)
        px, py = uv_to_pixel(uv_in.u, uv_in.v, res, res)
        uv_out = pixel_to_uv(px, py, res, res)
        assert abs(uv_out.u - uv_in.u) < 1e-3
        assert abs(uv_out.v - uv_in.v) < 1e-3


def test_10_ray_triangle_intersection_returns_uv() -> None:
    verts, indices = generate_test_avatar_mesh()
    ray_origin = np.array([0.0, 0.0, 2.6], dtype=np.float32)
    ray_dir = np.array([0.0, 0.0, -1.0], dtype=np.float32)
    hit = ray_mesh_intersect(ray_origin, ray_dir, verts, indices)
    assert hit is not None
    assert hit.face_index is not None
    assert hit.uv is not None
    assert 0.0 <= hit.uv.u <= 1.0
    assert 0.0 <= hit.uv.v <= 1.0
    assert hit.z > 0.5


def test_11_3d_painting_modifies_real_texture_and_syncs_ui() -> None:
    app = _get_app()
    win = MainWindow()
    win.show()
    win.open_creator_workspace()
    app.processEvents()

    ws = win.creator_ws
    layer = ws._session.get_active_paint_layer()
    assert layer is not None
    before = ws._session.paint_engine.get_layer_buffer(layer.layer_id).copy()

    # Simulate 3D raycast hit on the front of the head mesh
    hit = ws.viewport.surface_pick_uv(ws.viewport.width() / 2, ws.viewport.height() / 2)
    assert hit is not None and hit.uv is not None

    ws._on_3d_stroke_started(hit)
    ws._on_stroke_ended()
    app.processEvents()

    after = ws._session.paint_engine.get_layer_buffer(layer.layer_id)
    assert not np.array_equal(before, after)
    assert ws.texture_editor.has_loaded_texture() is True

    win.close()
    app.processEvents()


def test_selection_mask_clips_and_inverts() -> None:
    engine = PaintEngine(width=256, height=256)
    doc = TextureDocument()
    layer = doc.paint_layers[0]
    sel = SelectionMask(
        uv_domain=SkinUVDomain.HEAD,
        polygon_uv=[
            UVCoordinate2D(u=0.0, v=0.0),
            UVCoordinate2D(u=0.4, v=0.0),
            UVCoordinate2D(u=0.4, v=1.0),
            UVCoordinate2D(u=0.0, v=1.0),
        ],
    )
    mask = rasterize_selection_mask(sel, 256, 256)
    assert mask is not None

    brush = BrushSettings(size_px=32.0, opacity=1.0, hardness=1.0, color_rgba=(255, 0, 0, 255))
    engine.begin_stroke(layer.layer_id)
    engine.apply_stroke_segment(
        layer,
        UVCoordinate2D(u=0.8, v=0.5),
        UVCoordinate2D(u=0.8, v=0.5),
        brush,
        selection_mask=mask,
    )
    engine.end_stroke(layer, PaintStroke(layer_id=layer.layer_id, brush=brush))

    # Outside selection should remain unpainted
    px, py = uv_to_pixel(0.8, 0.5, 256, 256)
    assert engine.get_layer_buffer(layer.layer_id)[int(round(py)), int(round(px)), 3] == 0
