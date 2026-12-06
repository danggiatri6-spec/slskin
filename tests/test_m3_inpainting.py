"""M3 automated tests for MaskEngine, 3D-to-UV selection, /v1/appearance/inpaint, and Creator."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image
from PySide6.QtWidgets import QApplication

from slskin_client.ui.main_window import MainWindow
from slskin_cloud.app import app
from slskin_cloud.engine.inpaint import decode_b64_image, encode_b64_image
from slskin_core.assets import EditDomain, ProtectionRegion, SkinUVDomain
from slskin_core.creator import SelectionMask, UVCoordinate2D
from slskin_core.mask_engine import (
    binarize_mask,
    compute_editable_mask,
    dilate_erode_mask,
    feather_mask,
    load_mask_png,
    rasterize_3d_triangles_to_uv,
    rasterize_protection_regions,
    rasterize_selection,
    save_mask_png,
    select_3d_triangles_in_radius,
)
from slskin_core.protocol import InpaintRequest, JobStatus
from slskin_core.test_assets import generate_test_avatar_mesh, generate_test_uv_texture


def _get_app() -> QApplication:
    app_qt = QApplication.instance()
    if app_qt is None:
        app_qt = QApplication(sys.argv[:1])
    return app_qt


def test_1_2_3_7_mask_binarize_feather_dilate_and_protection_priority(tmp_path: Path) -> None:
    sel = SelectionMask(
        mode="polygon",
        polygon_uv=[
            UVCoordinate2D(u=0.25, v=0.25),
            UVCoordinate2D(u=0.75, v=0.25),
            UVCoordinate2D(u=0.75, v=0.75),
            UVCoordinate2D(u=0.25, v=0.75),
        ],
        feather_px=0,
    )
    raw = rasterize_selection(sel, 256, 256)
    binary = binarize_mask(raw)
    assert binary.dtype == np.bool_
    assert binary[128, 128]
    assert not binary[10, 10]

    # 2. Feathering produces smooth intermediate values
    feathered = feather_mask(raw, feather_px=6)
    edge_val = float(feathered[64, 128])
    assert 0.05 < edge_val < 0.95

    # Dilate & Erode
    dilated = dilate_erode_mask(raw, 4)
    eroded = dilate_erode_mask(raw, -4)
    assert np.sum(dilated > 0.5) > np.sum(raw > 0.5) > np.sum(eroded > 0.5)

    # 3 & 7. Protection priority: Editable = Selection * (1 - Protection)
    prot = rasterize_protection_regions(
        [ProtectionRegion(region_id="nose_ala", name="Nose Ala", strength=1.0)], 256, 256
    )
    editable = compute_editable_mask(raw, prot)
    assert np.all(editable[prot >= 0.99] == 0.0)

    # Save & load mask PNG
    mask_path = save_mask_png(editable, tmp_path / "editable.png")
    loaded = load_mask_png(mask_path)
    assert np.allclose(editable, loaded, atol=1.0 / 255.0 + 1e-4)


def test_4_5_6_2d_and_3d_uv_selection_and_seam_handling() -> None:
    # 4. 2D brush selection maps to UV
    brush_sel = SelectionMask(
        mode="brush",
        brush_points_uv=[UVCoordinate2D(u=0.4, v=0.5), UVCoordinate2D(u=0.6, v=0.5)],
        brush_radius_px=16.0,
        feather_px=0,
    )
    m2d = rasterize_selection(brush_sel, 256, 256)
    assert m2d[128, 128] > 0.9
    assert m2d[10, 10] == 0.0

    # 5. Real 3D avatar mesh (1536 triangles) selection -> UV mask
    verts, indices = generate_test_avatar_mesh()
    assert len(indices) // 3 >= 1000
    faces = select_3d_triangles_in_radius((0.68, 0.0, 0.0), 0.25, verts, indices)
    assert len(faces) > 0
    m3d = rasterize_3d_triangles_to_uv(faces, verts, indices, 256, 256)
    assert np.any(m3d > 0.5)

    # 6. UV seam-crossing triangle wraps at edges (u~0 / u~1) without streaking center
    seam_verts = np.array(
        [
            [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.96, 0.50],
            [0.1, 0.0, 0.0, 0.0, 0.0, 1.0, 0.04, 0.50],
            [0.05, 0.1, 0.0, 0.0, 0.0, 1.0, 0.98, 0.60],
        ],
        dtype=np.float32,
    )
    seam_idx = np.array([0, 1, 2], dtype=np.int32)
    seam_mask = rasterize_3d_triangles_to_uv([0], seam_verts, seam_idx, 256, 256)
    # Center (u=0.5, v=0.5) must NOT be filled by a seam-crossing streak
    assert seam_mask[128, 128] == 0.0
    # Edge near u=0.98 should be filled
    assert np.any(seam_mask[:, 245:] > 0.5)


def test_8_9_10_inpaint_api_respects_masks_and_handles_failure() -> None:
    client = TestClient(app)
    src_img = generate_test_uv_texture(SkinUVDomain.HEAD, size=256)
    src_arr = np.array(src_img, dtype=np.uint8)

    sel = SelectionMask(
        mode="polygon",
        polygon_uv=[
            UVCoordinate2D(u=0.2, v=0.2),
            UVCoordinate2D(u=0.8, v=0.2),
            UVCoordinate2D(u=0.8, v=0.8),
            UVCoordinate2D(u=0.2, v=0.8),
        ],
        feather_px=0,
    )
    sel_arr = rasterize_selection(sel, 256, 256)
    prot_arr = rasterize_protection_regions(
        [ProtectionRegion(region_id="nose_ala", name="Nose Ala")], 256, 256
    )
    edit_arr = compute_editable_mask(sel_arr, prot_arr)

    edit_img = Image.fromarray((edit_arr * 255).astype(np.uint8), mode="L")
    prot_img = Image.fromarray((prot_arr * 255).astype(np.uint8), mode="L")

    req = InpaintRequest(
        source_image_b64=encode_b64_image(src_img),
        editable_mask_b64=encode_b64_image(edit_img),
        protection_mask_b64=encode_b64_image(prot_img),
        prompt="增加自然雀斑",
        edit_domain=EditDomain.MAKEUP,
        strength=0.8,
        source_revision="rev_test_1",
    )

    resp = client.post("/v1/appearance/inpaint", json=req.model_dump(mode="json"))
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == JobStatus.SUCCEEDED.value
    assert body["execution_metadata"]["is_mock_test_result"] is True

    out_img = decode_b64_image(body["result_image_b64"], mode="RGBA")
    out_arr = np.array(out_img, dtype=np.uint8)

    # 8. Protected region pixels are 100% unchanged
    prot_pixels = prot_arr > 0.5
    assert np.array_equal(src_arr[prot_pixels], out_arr[prot_pixels])

    # 9. Outside selection pixels are 100% unchanged
    outside_pixels = sel_arr == 0.0
    assert np.array_equal(src_arr[outside_pixels], out_arr[outside_pixels])

    # Editable region pixels actually changed
    editable_pixels = edit_arr > 0.5
    assert not np.array_equal(src_arr[editable_pixels], out_arr[editable_pixels])

    # 10. Unconfigured local GPU backend returns 501 without corrupting source
    fail_resp = client.post(
        "/v1/appearance/inpaint",
        params={"backend": "local-inpaint-v1"},
        json=req.model_dump(mode="json"),
    )
    assert fail_resp.status_code == 501


def test_11_12_creator_multi_round_ai_undo_and_save_reload(tmp_path: Path) -> None:
    app_qt = _get_app()
    win = MainWindow()
    win.show()
    win.open_creator_workspace()
    app_qt.processEvents()

    ws = win.creator_ws
    base_before = ws._session.get_preview_texture(SkinUVDomain.HEAD).copy()

    # Select a region via 3D mesh
    cx, cy = ws.viewport.width() / 2, ws.viewport.height() / 2
    faces = ws.viewport.select_3d_at(cx, cy, radius=0.35)
    assert len(faces) > 0
    ws._on_3d_surface_selected(faces)

    # Round 1 AI inpaint
    ws._on_ai_inpaint_requested("增加自然雀斑", ws.ai_panel.current_protections(), 0.8)
    assert ws._pending_inpaint_image is not None
    ws._on_ai_plan_confirmed()

    # Round 2 AI inpaint
    ws._on_ai_inpaint_requested("让皮肤更细腻", ws.ai_panel.current_protections(), 0.6)
    ws._on_ai_plan_confirmed()
    assert len(ws._session.texture_doc.paint_layers) == 3

    # 12. Save and reload project preserves AI layers and selection mask
    ws._session.save_to_dir(tmp_path)

    # 11. Undo multi-round AI revisions in active session
    assert ws._session.history.can_undo
    ws._session.history.undo()
    ws._session.history.undo()
    assert len(ws._session.texture_doc.paint_layers) == 1
    assert np.array_equal(
        np.array(ws._session.get_base_texture(SkinUVDomain.HEAD)),
        np.array(base_before),
    )
    win.close()

    # Verify reloaded project has all 3 layers & mask PNG
    win2 = MainWindow()
    win2.show()
    win2.open_creator_workspace()
    win2.creator_ws._session.load_from_dir(tmp_path)
    win2.creator_ws.refresh_from_session()
    assert len(win2.creator_ws._session.texture_doc.paint_layers) == 3
    assert (tmp_path / "masks").exists()

    win2.close()
    app_qt.processEvents()
