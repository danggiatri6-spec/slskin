"""UI integration tests for M1 dual workspaces (Photo2Skin + Creator)."""

from __future__ import annotations

import sys

from PySide6.QtWidgets import QApplication

from slskin_client.ui.main_window import MainWindow
from slskin_core.assets import TextureResolution


def _get_app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv[:1])
    return app


def test_m1_dual_workspaces_and_creator_features() -> None:
    app = _get_app()
    win = MainWindow()
    win.show()
    app.processEvents()

    # 1. Main window can enter Photo2Skin and Creator
    win.open_photo2skin_workspace()
    app.processEvents()
    assert win.tabs.currentWidget() is win.photo2skin_ws

    win.open_creator_workspace()
    app.processEvents()
    assert win.tabs.currentWidget() is win.creator_ws

    # 2. Creator can create an independent blank project
    win.creator_ws.create_blank_project()
    app.processEvents()
    assert win.session.state.workflow_origin == "creator"
    blank_id = win.session.state.project_id

    # 3. Photo2Skin generates a project that opens directly in Creator
    win.open_photo2skin_workspace()
    win.photo2skin_ws.res_combo.setCurrentIndex(1)  # 2048
    win.photo2skin_ws._on_prepare_project()
    p2s_id = win.session.state.project_id
    assert p2s_id != blank_id
    assert win.session.state.workflow_origin == "photo2skin"
    assert win.session.state.skin.resolution == TextureResolution.RES_2048

    win.photo2skin_ws.open_in_creator_requested.emit()
    app.processEvents()
    assert win.tabs.currentWidget() is win.creator_ws
    assert win.session.state.project_id == p2s_id

    # 4. 2D Texture editor displays a real loaded test texture
    assert win.creator_ws.texture_editor.has_loaded_texture() is True

    # 5. Layer panel can add, toggle visibility, reorder, and delete PaintLayers
    lp = win.creator_ws.layer_panel
    initial_count = len(win.session.texture_doc.paint_layers)
    new_layer = lp.add_layer("Test Stroke Layer")
    assert new_layer is not None
    assert len(win.session.texture_doc.paint_layers) == initial_count + 1

    lp.visible_cb.setChecked(False)
    assert new_layer.visible is False

    assert lp.move_selected_layer(-1) is True
    assert win.session.texture_doc.paint_layers[0].layer_id == new_layer.layer_id

    assert lp.delete_selected_layer() is True
    assert len(win.session.texture_doc.paint_layers) == initial_count

    # 6. 3D viewport loaded the procedural test model
    assert win.creator_ws.viewport.mesh_loaded is True

    win.close()
    app.processEvents()
