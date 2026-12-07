"""Creator workspace: 3D view, 2D UV Texture editor, PaintLayer compositing, and AI panel."""

from __future__ import annotations

import asyncio

import numpy as np
from PIL import Image
from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from slskin_client.api_client import CloudAPIClient
from slskin_client.session import ProjectSession
from slskin_client.ui.ai_panel import AIEditPanel
from slskin_client.ui.head_mesh_calibration import HeadMeshCalibrationWidget
from slskin_client.ui.layer_panel import LayerPanel
from slskin_client.ui.sl_export_panel import SLExportPanel
from slskin_client.ui.texture_editor import TextureEditorView
from slskin_client.ui.uv_calibration_panel import UVCalibrationWidget
from slskin_client.ui.viewport3d import Viewport3D
from slskin_cloud.engine.inpaint import (
    InpaintingBackend,
    LocalInpaintingBackend,
    MockInpaintingBackend,
    OpenAIImageInpaintingBackend,
    RemoteInpaintingBackend,
    encode_b64_image,
)
from slskin_cloud.engine.llm_router import ConversationContext, LLMIntentRouter
from slskin_cloud.engine.providers import CostLedger
from slskin_cloud.engine.router import IntentRouter
from slskin_core.assets import EditDomain, ProtectionRegion, SkinUVDomain
from slskin_core.creator import (
    AIEditPlan,
    BrushSettings,
    BrushToolType,
    PaintStroke,
    SelectionMask,
    SurfacePoint3D,
    UVCoordinate2D,
)
from slskin_core.mask_engine import (
    apply_masked_inpaint,
    compute_editable_mask,
    rasterize_protection_regions,
    rasterize_selection,
)
from slskin_core.protocol import InpaintRequest
from slskin_core.sl_export.dae_exporter import export_bento_dae
from slskin_core.sl_export.export_profile import TextureExportProfile
from slskin_core.sl_export.texture_exporter import export_sl_texture


class CreatorWorkspace(QWidget):
    """Full Creator studio workspace operating on the shared ProjectSession."""

    def __init__(
        self,
        session: ProjectSession,
        api_client: CloudAPIClient | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._session = session
        self._api = api_client or CloudAPIClient()
        self._local_router = IntentRouter()
        self._ai_ledger = CostLedger()
        self._llm_router = LLMIntentRouter()
        self._ai_context = ConversationContext()
        self._inpaint_backends: dict[str, InpaintingBackend] = {
            "mock-inpaint-v0": MockInpaintingBackend(),
            "gpt-image-1": OpenAIImageInpaintingBackend(ledger=self._ai_ledger),
            "remote-inpaint-v1": RemoteInpaintingBackend(),
            "local-inpaint-v1": LocalInpaintingBackend(),
        }
        self._inpaint_backend: InpaintingBackend = self._inpaint_backends["mock-inpaint-v0"]
        self._pending_plan: AIEditPlan | None = None
        self._pending_inpaint_image: Image.Image | None = None
        self._pending_source_image: Image.Image | None = None
        self._sliders: dict[str, QSlider] = {}

        # Active 2D/3D stroke state
        self._active_points_2d: list[UVCoordinate2D] = []
        self._active_points_3d: list[SurfacePoint3D] = []
        self._last_uv: UVCoordinate2D | None = None

        root = QVBoxLayout(self)

        # Top workspace toolbar
        top_bar = QHBoxLayout()
        self.new_blank_btn = QPushButton("新建空白项目")
        self.new_tpl_btn = QPushButton("新建模板项目(9图层)")
        self.save_btn = QPushButton("保存项目")
        self.load_btn = QPushButton("打开项目")
        self.undo_btn = QPushButton("撤销笔画")
        self.redo_btn = QPushButton("重做笔画")
        self.select3d_btn = QPushButton("3D 选区")
        self.select3d_btn.setCheckable(True)
        self.select3d_btn.toggled.connect(self._on_3d_selection_toggled)

        self.new_blank_btn.clicked.connect(self.create_blank_project)
        self.new_tpl_btn.clicked.connect(self.create_template_project)
        self.save_btn.clicked.connect(self._on_save_project)
        self.load_btn.clicked.connect(self._on_load_project)
        self.undo_btn.clicked.connect(self._on_undo_stroke)
        self.redo_btn.clicked.connect(self._on_redo_stroke)

        self.project_info_label = QLabel()
        self.region_combo = QComboBox()
        self.region_combo.addItem("3D 选中部位：头部 (Head)", "head")
        self.region_combo.addItem("3D 选中部位：身体 (Body)", "body")
        self.region_combo.currentIndexChanged.connect(self._on_3d_region_changed)

        self.body_preset_combo = QComboBox()
        self.body_preset_combo.addItem("SL 原生模型：Female (女)", "female")
        self.body_preset_combo.addItem("SL 原生模型：Male (男)", "male")
        self.body_preset_combo.currentIndexChanged.connect(self._on_body_preset_changed)

        for w in (
            self.new_blank_btn,
            self.new_tpl_btn,
            self.save_btn,
            self.load_btn,
            self.undo_btn,
            self.redo_btn,
            self.select3d_btn,
        ):
            top_bar.addWidget(w)
        top_bar.addWidget(self.project_info_label, stretch=1)
        top_bar.addWidget(self.body_preset_combo)
        top_bar.addWidget(self.region_combo)
        root.addLayout(top_bar)

        # Main 3-pane splitter: 3D View | 2D Texture View | Right Inspector Tabs
        splitter = QSplitter(Qt.Orientation.Horizontal, self)
        root.addWidget(splitter, stretch=1)

        # Pane 1: 3D Edit View
        view3d_box = QWidget(self)
        view3d_layout = QVBoxLayout(view3d_box)
        view3d_label = QLabel("<b>3D 编辑视图 (选工具后左键绘画 | Alt+左键旋转 | 右键平移)</b>")
        view3d_label.setWordWrap(True)
        view3d_layout.addWidget(view3d_label)
        self.viewport = Viewport3D(self)
        self.viewport.set_paint_tool(self._session.brush.tool)
        self.viewport.stroke_started_3d.connect(self._on_3d_stroke_started)
        self.viewport.stroke_moved_3d.connect(self._on_3d_stroke_moved)
        self.viewport.stroke_ended_3d.connect(self._on_stroke_ended)
        self.viewport.surface_selected_3d.connect(self._on_3d_surface_selected)
        view3d_layout.addWidget(self.viewport, stretch=1)
        splitter.addWidget(view3d_box)

        # Pane 2: 2D Texture Edit View
        self.texture_editor = TextureEditorView(self)
        self.texture_editor.domain_changed.connect(self._on_uv_domain_changed)
        self.texture_editor.tool_selected.connect(self._on_paint_tool_selected)
        self.texture_editor.brush_changed.connect(self._on_brush_changed)
        self.texture_editor.preset_selected.connect(self._on_preset_selected)
        self.texture_editor.mirror_toggled.connect(self._on_mirror_toggled)
        self.texture_editor.selection_action.connect(self._on_selection_action)
        self.texture_editor.import_skin_requested.connect(self._on_import_domain_skin)
        self.texture_editor.canvas.stroke_started.connect(self._on_2d_stroke_started)
        self.texture_editor.canvas.stroke_moved.connect(self._on_2d_stroke_moved)
        self.texture_editor.canvas.stroke_ended.connect(self._on_stroke_ended)
        self.texture_editor.canvas.color_picked.connect(self._on_2d_color_picked)
        splitter.addWidget(self.texture_editor)

        # Pane 3: Right Inspector (Layers + Morphs + AI Edit Panel)
        inspector = QTabWidget(self)
        self.layer_panel = LayerPanel(self)
        self.layer_panel.layers_changed.connect(self._refresh_composited_textures)
        self.layer_panel.active_layer_changed.connect(self._on_active_layer_changed)
        self.layer_panel.layer_duplicated.connect(self._on_layer_duplicated)
        inspector.addTab(self.layer_panel, "图层")

        morph_tab = QWidget(self)
        morph_layout = QVBoxLayout(morph_tab)
        morph_layout.addWidget(QLabel("<b>五官与脸型 Morph 滑轨</b>"))
        for name, target in self._session.state.morphs.targets.items():
            row = QHBoxLayout()
            slider = QSlider(Qt.Orientation.Horizontal)
            slider.setRange(-100, 100)
            slider.setValue(int(target.value * 100))
            slider.valueChanged.connect(lambda val, n=name: self._on_slider_changed(n, val / 100.0))
            self._sliders[name] = slider
            row.addWidget(QLabel(target.label), stretch=1)
            row.addWidget(slider, stretch=2)
            morph_layout.addLayout(row)
        morph_layout.addStretch(1)
        inspector.addTab(morph_tab, "五官 Morph")

        self.ai_panel = AIEditPanel(self)
        self.ai_panel.inpaint_requested.connect(self._on_ai_inpaint_requested)
        self.ai_panel.plan_confirmed.connect(self._on_ai_plan_confirmed)
        self.ai_panel.plan_rejected.connect(self._on_ai_plan_rejected)
        self.ai_panel.undo_requested.connect(self._on_undo_stroke)
        self.ai_panel.compare_toggled.connect(self._on_ai_compare_toggled)
        self.ai_panel.mask_params_changed.connect(self._on_mask_params_changed)
        self.ai_panel.connection_test_requested.connect(self._on_ai_connection_test)
        inspector.addTab(self.ai_panel, "AI 编辑")

        self.uv_cal_panel = UVCalibrationWidget(self)
        self.uv_cal_panel.mesh_imported.connect(self._on_sl_mesh_imported)
        inspector.addTab(self.uv_cal_panel, "UV 区域")

        self.head_mesh_calibration = HeadMeshCalibrationWidget(self)
        self.head_mesh_calibration.profile_changed.connect(
            self._on_head_mesh_calibration_changed
        )
        self.head_mesh_calibration.bind_mesh(self._session.active_mesh)
        inspector.addTab(self.head_mesh_calibration, "头部锚点校准")

        self.sl_export_panel = SLExportPanel(self)
        self.sl_export_panel.export_texture_requested.connect(self._on_export_sl_texture)
        self.sl_export_panel.export_dae_requested.connect(self._on_export_bento_dae)
        self.sl_export_panel.inspect_mesh(self._session.active_mesh)
        inspector.addTab(self.sl_export_panel, "SL 导出")

        splitter.addWidget(inspector)
        splitter.setSizes([410, 470, 360])
        self._setup_shortcuts()
        self.texture_editor.update_brush_preview(self._session.active_preset)
        self._sync_3d_morphs()
        self.uv_cal_panel.bind_mesh(
            self._session.active_mesh, self._session.texture_doc.active_domain.value
        )

        self.refresh_from_session()

    def _setup_shortcuts(self) -> None:
        QShortcut(QKeySequence("B"), self).activated.connect(
            lambda: self.texture_editor._select_tool(BrushToolType.BRUSH)
        )
        QShortcut(QKeySequence("E"), self).activated.connect(
            lambda: self.texture_editor._select_tool(BrushToolType.ERASER)
        )
        QShortcut(QKeySequence("I"), self).activated.connect(
            lambda: self.texture_editor._select_tool(BrushToolType.EYEDROPPER)
        )
        QShortcut(QKeySequence("["), self).activated.connect(
            lambda: self.texture_editor.size_slider.setValue(
                max(2, self.texture_editor.size_slider.value() - 4)
            )
        )
        QShortcut(QKeySequence("]"), self).activated.connect(
            lambda: self.texture_editor.size_slider.setValue(
                min(128, self.texture_editor.size_slider.value() + 4)
            )
        )
        QShortcut(QKeySequence("Ctrl+Z"), self).activated.connect(self._on_undo_stroke)
        QShortcut(QKeySequence("Ctrl+Y"), self).activated.connect(self._on_redo_stroke)

    def create_blank_project(self) -> None:
        self._session.create_blank_creator_project("Blank Creator Project")
        self._pending_plan = None
        self.ai_panel.clear_pending_plan("已创建独立空白 Creator 项目。")
        self.refresh_from_session()

    def create_template_project(self) -> None:
        self._session.create_template_creator_project("Creator Template Project")
        self._pending_plan = None
        self.ai_panel.clear_pending_plan("已创建 9 图层专业模板 Creator 项目。")
        self.refresh_from_session()

    def _on_save_project(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "选择保存项目的文件夹")
        if folder:
            self._session.save_to_dir(folder)

    def _on_load_project(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "选择要打开的 slskin 项目文件夹")
        if folder:
            self._session.load_from_dir(folder)
            self.refresh_from_session()

    def refresh_from_session(self) -> None:
        state = self._session.state
        self.project_info_label.setText(
            f"当前项目：{state.project_name} | ID: {state.project_id} "
            f"| 来源: {state.workflow_origin}"
        )
        self.layer_panel.bind_document(self._session.texture_doc)
        self.texture_editor.canvas.set_selection_overlay(self._session.texture_doc.active_selection)
        self._refresh_composited_textures()

        for name, slider in self._sliders.items():
            if name in state.morphs.targets:
                slider.blockSignals(True)
                slider.setValue(int(state.morphs.targets[name].value * 100))
                slider.blockSignals(False)
        self._sync_3d_morphs()

    def _refresh_composited_textures(self) -> None:
        domain = self._session.texture_doc.active_domain
        composited = self._session.get_preview_texture(domain)
        self.texture_editor.set_texture(composited)
        self.viewport.set_texture_image(composited)
        self.viewport.set_domain_textures(
            {
                d.value: self._session.get_preview_texture(d)
                for d in (SkinUVDomain.HEAD, SkinUVDomain.UPPER_BODY, SkinUVDomain.LOWER_BODY)
            }
        )

    def _active_selection_mask(self):
        doc = self._session.texture_doc
        if doc.active_selection is None:
            return None
        mask = rasterize_selection(
            doc.active_selection,
            self._session.paint_engine.width,
            self._session.paint_engine.height,
            vertices=self.viewport._mesh_vertices,
            indices=self.viewport._mesh_indices,
        )
        return mask > 0.5

    def _on_2d_stroke_started(self, uv: UVCoordinate2D) -> None:
        layer = self._session.get_active_paint_layer()
        if layer is None or layer.is_group:
            return
        self._session.paint_engine.begin_stroke(layer.layer_id)
        self._active_points_2d = [uv]
        self._active_points_3d = []
        self._last_uv = uv
        self._session.brush_engine.apply_stroke_segment(
            layer,
            uv,
            uv,
            self._session.active_preset,
            pressure=self.texture_editor.canvas._current_pressure,
            selection_mask=self._active_selection_mask(),
        )
        self._refresh_composited_textures()

    def _on_2d_stroke_moved(self, uv: UVCoordinate2D) -> None:
        layer = self._session.get_active_paint_layer()
        if layer is None or layer.is_group or self._last_uv is None:
            return
        self._active_points_2d.append(uv)
        self._session.brush_engine.apply_stroke_segment(
            layer,
            self._last_uv,
            uv,
            self._session.active_preset,
            pressure=self.texture_editor.canvas._current_pressure,
            selection_mask=self._active_selection_mask(),
        )
        self._last_uv = uv
        self._refresh_composited_textures()

    def _on_3d_stroke_started(self, hit: SurfacePoint3D) -> None:
        if hit.uv is None:
            return
        if self._session.brush.tool == BrushToolType.EYEDROPPER:
            self._on_2d_color_picked(hit.uv)
            return
        layer = self._session.get_active_paint_layer()
        if layer is None or layer.is_group:
            return
        self._session.paint_engine.begin_stroke(layer.layer_id)
        self._active_points_2d = [hit.uv]
        self._active_points_3d = [hit]
        self._last_uv = hit.uv
        self._session.brush_engine.apply_stroke_segment(
            layer,
            hit.uv,
            hit.uv,
            self._session.active_preset,
            selection_mask=self._active_selection_mask(),
        )
        self._refresh_composited_textures()

    def _on_3d_stroke_moved(self, hit: SurfacePoint3D) -> None:
        if hit.uv is None or self._last_uv is None:
            return
        layer = self._session.get_active_paint_layer()
        if layer is None or layer.is_group:
            return
        self._active_points_2d.append(hit.uv)
        self._active_points_3d.append(hit)
        self._session.brush_engine.apply_stroke_segment(
            layer,
            self._last_uv,
            hit.uv,
            self._session.active_preset,
            selection_mask=self._active_selection_mask(),
        )
        self._last_uv = hit.uv
        self._refresh_composited_textures()

    def _on_stroke_ended(self) -> None:
        layer = self._session.get_active_paint_layer()
        if layer is None or not self._active_points_2d:
            return
        stroke = PaintStroke(
            layer_id=layer.layer_id,
            uv_domain=self._session.texture_doc.active_domain,
            brush=self._session.brush.model_copy(deep=True),
            points_2d=list(self._active_points_2d),
            points_3d=list(self._active_points_3d),
        )
        self._session.paint_engine.end_stroke(layer, stroke)
        self._active_points_2d.clear()
        self._active_points_3d.clear()
        self._last_uv = None

    def _on_2d_color_picked(self, uv: UVCoordinate2D) -> None:
        domain = self._session.texture_doc.active_domain
        base = self._session.get_base_texture(domain)
        rgba = self._session.paint_engine.pick_color(base, self._session.texture_doc, domain, uv)
        self.texture_editor.set_brush_color((rgba[0], rgba[1], rgba[2], 255))

    def _sync_selection_overlays(self) -> None:
        doc = self._session.texture_doc
        w, h = self._session.paint_engine.width, self._session.paint_engine.height
        protections = self.ai_panel.current_protections()
        prot_arr = rasterize_protection_regions(protections, w, h)
        if doc.active_selection is not None:
            sel_arr = rasterize_selection(
                doc.active_selection,
                w,
                h,
                vertices=self.viewport._mesh_vertices,
                indices=self.viewport._mesh_indices,
            )
            edit_arr = compute_editable_mask(sel_arr, prot_arr)
        else:
            edit_arr = None
        self.texture_editor.canvas.set_selection_overlay(
            doc.active_selection,
            editable_mask_arr=edit_arr,
            protection_mask_arr=prot_arr if np.any(prot_arr > 0) else None,
        )

    def _on_3d_selection_toggled(self, enabled: bool) -> None:
        self.viewport.set_selection_mode_3d(enabled)

    def _on_3d_surface_selected(self, face_indices: list[int]) -> None:
        doc = self._session.texture_doc
        doc.active_selection = SelectionMask(
            name="3D Surface Selection",
            mode="surface_3d",
            uv_domain=doc.active_domain,
            face_indices_3d=face_indices,
            dilate_erode_px=self.ai_panel.dilate_slider.value(),
            feather_px=self.ai_panel.feather_slider.value(),
        )
        self.ai_panel.selection_label.setText(f"选区状态：3D 表面选区 ({len(face_indices)} 三角面)")
        self._sync_selection_overlays()

    def _on_ai_connection_test(self, backend_id: str, env_name: str) -> None:
        import os

        if backend_id == "mock-inpaint-v0":
            self.ai_panel.set_connection_status(True, "Mock 测试后端就绪（非真实生成 AI）")
            return
        if backend_id == "local-inpaint-v1":
            self.ai_panel.set_connection_status(False, "本地 GPU 权重未部署")
            return
        has_key = bool(os.environ.get(env_name, "").strip())
        if has_key:
            self.ai_panel.set_connection_status(True, f"{backend_id} 环境变量 {env_name} 已配置")
        else:
            self.ai_panel.set_connection_status(False, f"未检测到环境变量 {env_name}")

    def _on_mask_params_changed(self, dilate_px: int, feather_px: int) -> None:
        doc = self._session.texture_doc
        if doc.active_selection is not None:
            doc.active_selection.dilate_erode_px = dilate_px
            doc.active_selection.feather_px = feather_px
        self._sync_selection_overlays()

    def _on_selection_action(self, action: str, payload: object) -> None:
        doc = self._session.texture_doc
        if action == "polygon" and isinstance(payload, list):
            doc.active_selection = SelectionMask(
                name="2D Selection",
                mode="polygon",
                uv_domain=doc.active_domain,
                polygon_uv=payload,
                dilate_erode_px=self.ai_panel.dilate_slider.value(),
                feather_px=self.ai_panel.feather_slider.value(),
            )
            self.ai_panel.selection_label.setText(f"选区状态：2D 多边形 ({len(payload)} 顶点)")
        elif action == "brush" and isinstance(payload, list):
            doc.active_selection = SelectionMask(
                name="2D Brush Mask",
                mode="brush",
                uv_domain=doc.active_domain,
                brush_points_uv=payload,
                brush_radius_px=self._session.brush.size_px,
                dilate_erode_px=self.ai_panel.dilate_slider.value(),
                feather_px=self.ai_panel.feather_slider.value(),
            )
            self.ai_panel.selection_label.setText(f"选区状态：2D 画笔选区 ({len(payload)} 点)")
        elif action == "clear":
            doc.active_selection = None
            self.ai_panel.selection_label.setText("选区状态：未设置选区")
        elif action == "invert" and doc.active_selection is not None:
            doc.active_selection.inverted = not doc.active_selection.inverted
            state_txt = "已反转" if doc.active_selection.inverted else "正常"
            self.ai_panel.selection_label.setText(f"选区状态：{state_txt}")
        self._sync_selection_overlays()

    def _on_undo_stroke(self) -> None:
        if self._session.paint_engine.can_undo_stroke:
            self._session.paint_engine.undo_stroke(self._session.texture_doc)
            self._refresh_composited_textures()
        elif self._session.history.can_undo:
            self._session.history.undo()
            self.refresh_from_session()

    def _on_redo_stroke(self) -> None:
        if self._session.paint_engine.can_redo_stroke:
            self._session.paint_engine.redo_stroke(self._session.texture_doc)
            self._refresh_composited_textures()

    def _on_active_layer_changed(self, layer_id: str) -> None:
        self._session.active_paint_layer_id = layer_id

    def _on_head_mesh_calibration_changed(self, profile) -> None:
        self._session.head_mesh_calibration_profile = profile

    def _on_body_preset_changed(self) -> None:
        gender = self.body_preset_combo.currentData()
        if gender not in ("female", "male"):
            return
        mesh = self._session.set_builtin_avatar(gender)
        self.sl_export_panel.inspect_mesh(mesh)
        self.uv_cal_panel.bind_mesh(mesh, self._session.texture_doc.active_domain.value)
        self.head_mesh_calibration.bind_mesh(mesh)
        self._sync_3d_morphs()

    def _on_3d_region_changed(self) -> None:
        region = self.region_combo.currentData()
        if isinstance(region, str):
            self.viewport.set_selected_region(region)

    def _on_uv_domain_changed(self, domain: SkinUVDomain) -> None:
        self._session.texture_doc.active_domain = domain
        self.uv_cal_panel.bind_mesh(self._session.active_mesh, domain.value)
        self._refresh_composited_textures()

    def _on_paint_tool_selected(self, tool: BrushToolType) -> None:
        self._session.brush.tool = tool
        self._session.active_preset.tool = tool
        self.viewport.set_paint_tool(tool)

    def _on_brush_changed(self, brush: BrushSettings) -> None:
        self._session.brush = brush.model_copy(deep=True)
        self._session.active_preset.tool = brush.tool
        self._session.active_preset.size_px = brush.size_px
        self._session.active_preset.opacity = brush.opacity
        self._session.active_preset.hardness = brush.hardness
        self._session.active_preset.color_rgba = brush.color_rgba
        self.texture_editor.update_brush_preview(self._session.active_preset)

    def _on_preset_selected(self, brush_id: str) -> None:
        preset = self._session.brush_registry.get(brush_id)
        preset.dynamics.mirror_x = self.texture_editor.mirror_cb.isChecked()
        self._session.active_preset = preset
        self._session.brush.tool = preset.tool
        self.viewport.set_paint_tool(preset.tool)
        self.texture_editor.update_brush_preview(preset)

    def _on_mirror_toggled(self, enabled: bool) -> None:
        self._session.active_preset.dynamics.mirror_x = enabled

    def _on_layer_duplicated(self, src_id: str, dst_id: str) -> None:
        self._session.paint_engine.duplicate_layer_buffer(src_id, dst_id)

    def _on_slider_changed(self, morph_name: str, value: float) -> None:
        state = self._session.state.model_copy(deep=True)
        state.morphs.set_value(morph_name, value)
        self._session.history.commit(
            state, summary=f"Morph {morph_name}={value:.2f}", source="local"
        )
        if morph_name in self._session.morph_engine.registry.all_targets():
            self._session.morph_engine.set_weight(morph_name, value)
        self._sync_3d_morphs()

    def _sync_3d_morphs(self) -> None:
        pos, norms = self._session.morph_engine.compute_positions_and_normals()
        mesh = self._session.active_mesh
        self.viewport.set_mesh_geometry(
            pos, norms, mesh.uvs, mesh.faces, domain_face_ranges=mesh.domain_face_ranges
        )

    def _on_sl_mesh_imported(self, imported_mesh) -> None:
        self._session.set_active_mesh(imported_mesh)
        self.sl_export_panel.inspect_mesh(imported_mesh)
        self.head_mesh_calibration.bind_mesh(imported_mesh)
        self.viewport.set_mesh_geometry(
            imported_mesh.positions,
            imported_mesh.normals,
            imported_mesh.uvs,
            imported_mesh.faces,
            domain_face_ranges=imported_mesh.domain_face_ranges,
        )

    def _on_export_sl_texture(self, opts: dict) -> None:
        domain_sel = str(opts.get("domain", "active"))
        if domain_sel == "all":
            targets = [SkinUVDomain.HEAD, SkinUVDomain.UPPER_BODY, SkinUVDomain.LOWER_BODY]
        elif domain_sel == "active":
            targets = [self._session.texture_doc.active_domain]
        else:
            targets = [SkinUVDomain(domain_sel)]

        for domain in targets:
            img = self._session.get_preview_texture(domain)
            prof = TextureExportProfile(
                texture_region=domain.value,
                resolution=int(opts["resolution"]),
                format=str(opts["format"]),
                color_mode=str(opts["color_mode"]),
                padding_px=int(opts["padding_px"]),
            )
            out_path, manifest = export_sl_texture(
                img,
                opts["output_dir"],
                prof,
                project_id=self._session.state.project_id,
                mesh_profile_id=self._session.active_mesh.profile.profile_id,
                source_revision=self._session.state.revision_id,
            )
            self.sl_export_panel.export_log.append(
                f"[贴图导出成功] {out_path.name} ({domain.value}) | "
                f"SHA256={manifest.sha256[:12]}..."
            )

    def _on_export_bento_dae(self, out_path: str) -> None:
        pos, norms = self._session.morph_engine.compute_positions_and_normals()
        mesh = self._session.active_mesh
        mesh.positions = pos
        mesh.normals = norms
        out, report = export_bento_dae(mesh, out_path)
        self.sl_export_panel.export_log.append(
            f"[DAE 导出] {out.name} | 自检={report.dae_self_check_passed} | "
            f"SL Viewer 实测={report.sl_viewer_import_verified}"
        )

    def _on_import_domain_skin(self, domain: object) -> None:
        target = (
            domain
            if isinstance(domain, SkinUVDomain)
            else self._session.texture_doc.active_domain
        )
        path, _ = QFileDialog.getOpenFileName(
            self,
            f"为 {target.value} 导入皮肤贴图",
            "",
            "Images (*.png *.jpg *.jpeg *.tga *.bmp)",
        )
        if path:
            self.import_skin_texture(path, domain=target)

    def import_skin_texture(
        self, path: str, domain: SkinUVDomain | None = None
    ) -> None:
        """Import an external skin texture PNG/TGA into the target UV domain base."""
        target_domain = domain or self._session.texture_doc.active_domain
        self._session.texture_doc.active_domain = target_domain
        idx = self.texture_editor.domain_combo.findData(target_domain)
        if idx >= 0:
            self.texture_editor.domain_combo.blockSignals(True)
            self.texture_editor.domain_combo.setCurrentIndex(idx)
            self.texture_editor.domain_combo.blockSignals(False)
        res = self._session.paint_engine.width
        img = Image.open(path).convert("RGBA").resize((res, res), Image.Resampling.BILINEAR)
        self._session.set_base_texture(target_domain, img)
        self._refresh_composited_textures()

    def _on_ai_inpaint_requested(
        self, prompt: str, protections: list[ProtectionRegion], strength: float
    ) -> None:
        doc = self._session.texture_doc
        domain = doc.active_domain
        w, h = self._session.paint_engine.width, self._session.paint_engine.height
        source_img = self._session.get_preview_texture(domain)
        self.ai_panel.set_error("")

        sel_arr = (
            rasterize_selection(
                doc.active_selection,
                w,
                h,
                vertices=self.viewport._mesh_vertices,
                indices=self.viewport._mesh_indices,
            )
            if doc.active_selection is not None
            else np.ones((h, w), dtype=np.float32)
        )
        prot_arr = rasterize_protection_regions(protections, w, h)
        editable_arr = compute_editable_mask(sel_arr, prot_arr)

        edit_mask_img = Image.fromarray(
            np.clip(editable_arr * 255.0, 0, 255).astype(np.uint8), mode="L"
        )
        prot_mask_img = Image.fromarray(
            np.clip(prot_arr * 255.0, 0, 255).astype(np.uint8), mode="L"
        )

        selected_backend_id = str(self.ai_panel.backend_combo.currentData() or "mock-inpaint-v0")
        selected_model = self.ai_panel.model_combo.currentText().strip()
        effective_model = (
            selected_backend_id if selected_model == "default" else selected_model
        )
        plan, self._ai_context = asyncio.run(
            self._llm_router.route(
                prompt,
                self._session.state,
                self._ai_context,
                selection_mask=doc.active_selection,
                model_id=effective_model,
            )
        )
        plan.protection_mask = list(protections)
        plan.strength = strength

        inpaint_req = InpaintRequest(
            source_image_b64=encode_b64_image(source_img),
            editable_mask_b64=encode_b64_image(edit_mask_img),
            protection_mask_b64=encode_b64_image(prot_mask_img),
            prompt=plan.prompt or prompt,
            edit_domain=EditDomain.SKIN_TEXTURE,
            strength=strength,
            preserve_features=list(plan.preserve_features),
            source_revision=self._session.state.revision_id,
        )

        backend = self._inpaint_backends.get(selected_backend_id, self._inpaint_backend)
        plan.model_id = backend.model_id

        try:
            result_img, meta = asyncio.run(backend.inpaint(inpaint_req))
            # Enforce strict mask clipping locally as well
            strict_result = apply_masked_inpaint(source_img, result_img, editable_arr)
        except Exception as exc:
            self.ai_panel.set_error(str(exc))
            self.ai_panel.clear_pending_plan(f"[失败] AI 局部重绘失败（源贴图未受影响）: {exc}")
            return

        self._pending_plan = plan
        self._pending_source_image = source_img
        self._pending_inpaint_image = strict_result
        self.texture_editor.set_texture(strict_result)
        self.viewport.set_texture_image(strict_result)
        self.ai_panel.set_cost_summary(
            self._ai_ledger.total_calls, self._ai_ledger.total_cost_usd
        )

        ratio = float(np.mean(editable_arr > 0.01)) * 100.0
        tag = (
            "[Mock 测试结果 - 非真实生成式 AI]"
            if meta.get("is_mock_test_result")
            else f"[AI API 结果: {meta.get('backend_type')}]"
        )
        qa = meta.get("quality_metrics", {})
        self.ai_panel.show_inpaint_ready(
            f"{tag}\n"
            f"模型: {meta.get('model_id')} | 后端: {meta.get('backend_type')}\n"
            f"指令: {prompt}\n"
            f"强度: {int(strength * 100)}% | 可编辑区域: {ratio:.1f}%\n"
            f"保护区域: {', '.join(p.region_id for p in protections) or '无'}\n"
            f"QA 校验: passed={qa.get('passed')}, "
            f"non_edit_diff={qa.get('non_editable_max_diff')}, "
            f"prot_diff={qa.get('protected_max_diff')}\n"
            f"来源版本: {self._session.state.revision_id}"
        )

    def _on_ai_compare_toggled(self, show_original: bool) -> None:
        if show_original and self._pending_source_image is not None:
            self.texture_editor.set_texture(self._pending_source_image)
            self.viewport.set_texture_image(self._pending_source_image)
        elif not show_original and self._pending_inpaint_image is not None:
            self.texture_editor.set_texture(self._pending_inpaint_image)
            self.viewport.set_texture_image(self._pending_inpaint_image)

    def _on_ai_plan_confirmed(self) -> None:
        if self._pending_plan is None or self._pending_inpaint_image is None:
            return
        state = self._session.state.model_copy(deep=True)
        if isinstance(state.texture_doc, dict):
            from slskin_core.creator import TextureDocument

            state.texture_doc = TextureDocument.model_validate(state.texture_doc)
        doc = state.texture_doc
        new_layer = doc.add_paint_layer(
            f"AI: {self._pending_plan.original_prompt[:14]}", uv_domain=doc.active_domain
        )
        # Store only the masked diff into the new non-destructive PaintLayer
        src_arr = np.array(self._pending_source_image.convert("RGBA"), dtype=np.uint8)
        res_arr = np.array(self._pending_inpaint_image.convert("RGBA"), dtype=np.uint8)
        diff_mask = np.any(src_arr != res_arr, axis=-1)
        layer_buf = np.zeros_like(res_arr)
        layer_buf[diff_mask] = res_arr[diff_mask]
        self._session.paint_engine.set_layer_buffer(new_layer.layer_id, layer_buf)

        state.active_protections = list(self._pending_plan.protection_mask)
        rev = self._session.history.commit(
            state,
            summary=f"AI Inpaint Accepted: {self._pending_plan.original_prompt}",
            operations=self._pending_plan.operations,
            source="cloud_ai",
            prompt=self._pending_plan.original_prompt,
        )
        self.ai_panel.add_revision_entry(
            rev.revision_id, self._pending_plan.original_prompt[:18]
        )
        self.layer_panel.bind_document(self._session.texture_doc)
        self.layer_panel.refresh(select_id=new_layer.layer_id)
        self._pending_plan = None
        self._pending_inpaint_image = None
        self._pending_source_image = None
        self._refresh_composited_textures()
        self.ai_panel.clear_pending_plan("[已接受] 已生成独立 AI 图层并记录版本（未覆盖底图）。")

    def _on_ai_plan_rejected(self) -> None:
        self._pending_plan = None
        self._pending_inpaint_image = None
        self._pending_source_image = None
        self._refresh_composited_textures()
        self.ai_panel.clear_pending_plan("[已拒绝] 已恢复原始视图，未修改任何图层。")
