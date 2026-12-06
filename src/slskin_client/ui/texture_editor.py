"""2D Texture UV editor view with real pixel painting, brush settings, and 2D selection tools."""

from __future__ import annotations

from PIL import Image
from PySide6.QtCore import QEvent, QPointF, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QImage,
    QMouseEvent,
    QPainter,
    QPen,
    QPixmap,
    QTabletEvent,
    QWheelEvent,
)
from PySide6.QtWidgets import (
    QCheckBox,
    QColorDialog,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from slskin_core.assets import SkinUVDomain
from slskin_core.brush_engine import BrushDefinition, BrushPresetRegistry, render_brush_preview
from slskin_core.creator import BrushSettings, BrushToolType, SelectionMask, UVCoordinate2D


def pil_to_pixmap(image: Image.Image) -> QPixmap:
    rgba = image.convert("RGBA")
    data = rgba.tobytes("raw", "RGBA")
    qimg = QImage(data, rgba.width, rgba.height, QImage.Format.Format_RGBA8888)
    return QPixmap.fromImage(qimg.copy())


class _TextureCanvas(QWidget):
    """Interactive 2D canvas supporting zoom, pan, UV painting, and 2D selection masks."""

    stroke_started = Signal(object)
    stroke_moved = Signal(object)
    stroke_ended = Signal()
    color_picked = Signal(object)
    selection_created = Signal(object)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._pixmap: QPixmap | None = None
        self._zoom = 1.0
        self._offset_x = 0.0
        self._offset_y = 0.0
        self._last_pos: QPointF | None = None
        self._interaction_mode: str = "paint"  # paint | pan | rect_select | poly_select
        self._active_tool: BrushToolType = BrushToolType.BRUSH
        self._is_painting = False
        self._current_pressure: float = 1.0
        self._tablet_active: bool = False
        self._rect_start_uv: UVCoordinate2D | None = None
        self._rect_end_uv: UVCoordinate2D | None = None
        self._poly_points_uv: list[UVCoordinate2D] = []
        self._brush_sel_points_uv: list[UVCoordinate2D] = []
        self._selection_overlay: SelectionMask | None = None
        self._mask_overlay_pixmap: QPixmap | None = None
        self._protection_overlay_pixmap: QPixmap | None = None
        self.setMinimumSize(280, 280)

    def set_image(self, image: Image.Image) -> None:
        self._pixmap = pil_to_pixmap(image)
        self.update()

    def set_selection_overlay(
        self,
        mask: SelectionMask | None,
        editable_mask_arr=None,
        protection_mask_arr=None,
    ) -> None:
        self._selection_overlay = mask
        self._mask_overlay_pixmap = (
            self._float_mask_to_pixmap(editable_mask_arr, (0, 200, 255))
            if editable_mask_arr is not None
            else None
        )
        self._protection_overlay_pixmap = (
            self._float_mask_to_pixmap(protection_mask_arr, (255, 70, 50))
            if protection_mask_arr is not None
            else None
        )
        self.update()

    def _float_mask_to_pixmap(self, arr, rgb: tuple[int, int, int]) -> QPixmap:
        import numpy as np

        h, w = arr.shape
        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        rgba[..., 0] = rgb[0]
        rgba[..., 1] = rgb[1]
        rgba[..., 2] = rgb[2]
        rgba[..., 3] = np.clip(arr * 110.0, 0, 110).astype(np.uint8)
        return pil_to_pixmap(Image.fromarray(rgba, mode="RGBA"))

    def set_mode(self, mode: str, tool: BrushToolType | None = None) -> None:
        self._interaction_mode = mode
        if tool is not None:
            self._active_tool = tool

    def has_image(self) -> bool:
        return self._pixmap is not None and not self._pixmap.isNull()

    def reset_view(self) -> None:
        self._zoom = 1.0
        self._offset_x = 0.0
        self._offset_y = 0.0
        self.update()

    def zoom_by(self, factor: float) -> None:
        self._zoom = max(0.3, min(4.0, self._zoom * factor))
        self.update()

    def _draw_rect(self) -> tuple[int, int, int]:
        base_size = min(self.width(), self.height()) * 0.88
        draw_size = max(int(base_size * self._zoom), 1)
        x = int((self.width() - draw_size) / 2 + self._offset_x)
        y = int((self.height() - draw_size) / 2 + self._offset_y)
        return x, y, draw_size

    def _screen_to_uv(self, pos: QPointF) -> UVCoordinate2D | None:
        x, y, draw_size = self._draw_rect()
        u = (pos.x() - x) / draw_size
        v = 1.0 - (pos.y() - y) / draw_size
        if 0.0 <= u <= 1.0 and 0.0 <= v <= 1.0:
            return UVCoordinate2D(u=u, v=v)
        return UVCoordinate2D(u=max(0.0, min(1.0, u)), v=max(0.0, min(1.0, v)))

    def _uv_to_screen(self, uv: UVCoordinate2D) -> QPointF:
        x, y, draw_size = self._draw_rect()
        return QPointF(x + uv.u * draw_size, y + (1.0 - uv.v) * draw_size)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), Qt.GlobalColor.darkGray)
        if self._pixmap is None or self._pixmap.isNull():
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "No UV Texture Loaded")
            return

        x, y, draw_size = self._draw_rect()
        painter.drawPixmap(x, y, draw_size, draw_size, self._pixmap)

        if self._mask_overlay_pixmap is not None:
            painter.drawPixmap(x, y, draw_size, draw_size, self._mask_overlay_pixmap)
        if self._protection_overlay_pixmap is not None:
            painter.drawPixmap(x, y, draw_size, draw_size, self._protection_overlay_pixmap)

        # Draw active selection overlay
        if self._selection_overlay and len(self._selection_overlay.polygon_uv) >= 3:
            pen = QPen(QColor(0, 220, 255, 220), 2, Qt.PenStyle.DashLine)
            painter.setPen(pen)
            pts = [self._uv_to_screen(pt) for pt in self._selection_overlay.polygon_uv]
            for i in range(len(pts)):
                painter.drawLine(pts[i], pts[(i + 1) % len(pts)])

        # Draw in-progress rectangle selection
        if self._rect_start_uv and self._rect_end_uv:
            p0 = self._uv_to_screen(self._rect_start_uv)
            p1 = self._uv_to_screen(self._rect_end_uv)
            painter.setPen(QPen(QColor(255, 220, 0, 220), 2, Qt.PenStyle.DashLine))
            painter.drawRect(
                int(min(p0.x(), p1.x())),
                int(min(p0.y(), p1.y())),
                int(abs(p1.x() - p0.x())),
                int(abs(p1.y() - p0.y())),
            )

    def wheelEvent(self, event: QWheelEvent) -> None:
        factor = 1.12 if event.angleDelta().y() > 0 else 0.88
        self.zoom_by(factor)

    def tabletEvent(self, event: QTabletEvent) -> None:
        """Handle stylus pressure when a pen tablet is active; falls back to mouse otherwise."""
        uv = self._screen_to_uv(event.position())
        if uv is None or self._interaction_mode != "paint":
            event.ignore()
            return
        self._current_pressure = max(0.05, min(1.0, float(event.pressure())))
        etype = event.type()
        if etype == QEvent.Type.TabletPress:
            self._tablet_active = True
            self._is_painting = True
            self.stroke_started.emit(uv)
            event.accept()
        elif etype == QEvent.Type.TabletMove and self._is_painting:
            self.stroke_moved.emit(uv)
            event.accept()
        elif etype == QEvent.Type.TabletRelease and self._is_painting:
            self._is_painting = False
            self._tablet_active = False
            self._current_pressure = 1.0
            self.stroke_ended.emit()
            event.accept()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if self._tablet_active:
            return
        self._current_pressure = 1.0
        self._last_pos = event.position()
        if event.button() in (Qt.MouseButton.MiddleButton, Qt.MouseButton.RightButton):
            return

        if event.button() == Qt.MouseButton.LeftButton:
            uv = self._screen_to_uv(event.position())
            if uv is None:
                return
            if self._interaction_mode == "paint":
                if self._active_tool == BrushToolType.EYEDROPPER:
                    self.color_picked.emit(uv)
                else:
                    self._is_painting = True
                    self.stroke_started.emit(uv)
            elif self._interaction_mode == "rect_select":
                self._rect_start_uv = uv
                self._rect_end_uv = uv
                self.update()
            elif self._interaction_mode == "poly_select":
                self._poly_points_uv.append(uv)
                if len(self._poly_points_uv) >= 4:
                    self.selection_created.emit(list(self._poly_points_uv))
                    self._poly_points_uv.clear()
            elif self._interaction_mode == "brush_select":
                self._is_painting = True
                self._brush_sel_points_uv = [uv]

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if event.buttons() & (Qt.MouseButton.MiddleButton | Qt.MouseButton.RightButton) or (
            self._interaction_mode == "pan" and event.buttons() & Qt.MouseButton.LeftButton
        ):
            if self._last_pos is not None:
                delta = event.position() - self._last_pos
                self._offset_x += delta.x()
                self._offset_y += delta.y()
                self._last_pos = event.position()
                self.update()
            return

        uv = self._screen_to_uv(event.position())
        if uv is None:
            return
        if self._is_painting and (event.buttons() & Qt.MouseButton.LeftButton):
            if self._interaction_mode == "brush_select":
                self._brush_sel_points_uv.append(uv)
            else:
                self.stroke_moved.emit(uv)
        elif self._interaction_mode == "rect_select" and self._rect_start_uv is not None:
            self._rect_end_uv = uv
            self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self._last_pos = None
        if self._is_painting:
            self._is_painting = False
            if self._interaction_mode == "brush_select" and self._brush_sel_points_uv:
                self.selection_created.emit(("brush", list(self._brush_sel_points_uv)))
                self._brush_sel_points_uv.clear()
            else:
                self.stroke_ended.emit()
        elif (
            self._interaction_mode == "rect_select"
            and self._rect_start_uv is not None
            and self._rect_end_uv is not None
        ):
            u0, v0 = self._rect_start_uv.u, self._rect_start_uv.v
            u1, v1 = self._rect_end_uv.u, self._rect_end_uv.v
            if abs(u1 - u0) > 0.01 and abs(v1 - v0) > 0.01:
                poly = [
                    UVCoordinate2D(u=min(u0, u1), v=min(v0, v1)),
                    UVCoordinate2D(u=max(u0, u1), v=min(v0, v1)),
                    UVCoordinate2D(u=max(u0, u1), v=max(v0, v1)),
                    UVCoordinate2D(u=min(u0, u1), v=max(v0, v1)),
                ]
                self.selection_created.emit(poly)
            self._rect_start_uv = None
            self._rect_end_uv = None
            self.update()


class TextureEditorView(QWidget):
    """2D UV Texture editor panel with Brush, Eraser, Eyedropper, Brush controls, and Selections."""

    domain_changed = Signal(object)
    tool_selected = Signal(object)
    brush_changed = Signal(object)
    preset_selected = Signal(str)
    mirror_toggled = Signal(bool)
    selection_action = Signal(str, object)
    import_skin_requested = Signal(object)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._brush = BrushSettings()
        layout = QVBoxLayout(self)

        bar = QHBoxLayout()
        bar.addWidget(QLabel("<b>2D Texture UV</b>"))
        self.domain_combo = QComboBox()
        self.domain_combo.addItem("头部 (Head)", SkinUVDomain.HEAD)
        self.domain_combo.addItem("上半身 (Upper)", SkinUVDomain.UPPER_BODY)
        self.domain_combo.addItem("下半身 (Lower)", SkinUVDomain.LOWER_BODY)
        self.domain_combo.currentIndexChanged.connect(self._on_domain_changed)
        bar.addWidget(self.domain_combo)

        self.import_head_btn = QPushButton("导入 Head")
        self.import_upper_btn = QPushButton("导入 Upper")
        self.import_lower_btn = QPushButton("导入 Lower")
        self.import_domain_skin_btn = self.import_head_btn
        self.import_head_btn.clicked.connect(
            lambda: self.import_skin_requested.emit(SkinUVDomain.HEAD)
        )
        self.import_upper_btn.clicked.connect(
            lambda: self.import_skin_requested.emit(SkinUVDomain.UPPER_BODY)
        )
        self.import_lower_btn.clicked.connect(
            lambda: self.import_skin_requested.emit(SkinUVDomain.LOWER_BODY)
        )
        bar.addWidget(self.import_head_btn)
        bar.addWidget(self.import_upper_btn)
        bar.addWidget(self.import_lower_btn)

        self.canvas = _TextureCanvas(self)

        self.zoom_in_btn = QPushButton("+")
        self.zoom_out_btn = QPushButton("-")
        self.reset_btn = QPushButton("重置")
        self.zoom_in_btn.clicked.connect(lambda: self.canvas.zoom_by(1.15))
        self.zoom_out_btn.clicked.connect(lambda: self.canvas.zoom_by(0.85))
        self.reset_btn.clicked.connect(self.canvas.reset_view)
        bar.addWidget(self.zoom_in_btn)
        bar.addWidget(self.zoom_out_btn)
        bar.addWidget(self.reset_btn)
        layout.addLayout(bar)

        tool_bar = QHBoxLayout()
        self.brush_btn = QPushButton("画笔")
        self.eraser_btn = QPushButton("橡皮擦")
        self.eyedropper_btn = QPushButton("取色器")
        self.color_btn = QPushButton("颜色")
        self.rect_sel_btn = QPushButton("矩形选区")
        self.brush_sel_btn = QPushButton("画笔选区")
        self.clear_sel_btn = QPushButton("清除选区")
        self.inv_sel_btn = QPushButton("反选")

        self.brush_btn.clicked.connect(lambda: self._select_tool(BrushToolType.BRUSH))
        self.eraser_btn.clicked.connect(lambda: self._select_tool(BrushToolType.ERASER))
        self.eyedropper_btn.clicked.connect(lambda: self._select_tool(BrushToolType.EYEDROPPER))
        self.color_btn.clicked.connect(self._pick_dialog_color)
        self.rect_sel_btn.clicked.connect(lambda: self.canvas.set_mode("rect_select"))
        self.brush_sel_btn.clicked.connect(lambda: self.canvas.set_mode("brush_select"))
        self.clear_sel_btn.clicked.connect(lambda: self.selection_action.emit("clear", None))
        self.inv_sel_btn.clicked.connect(lambda: self.selection_action.emit("invert", None))

        for btn in (
            self.brush_btn,
            self.eraser_btn,
            self.eyedropper_btn,
            self.color_btn,
            self.rect_sel_btn,
            self.brush_sel_btn,
            self.clear_sel_btn,
            self.inv_sel_btn,
        ):
            tool_bar.addWidget(btn)
        layout.addLayout(tool_bar)

        # Brush Size, Opacity, Hardness controls
        slider_bar = QHBoxLayout()
        slider_bar.addWidget(QLabel("尺寸"))
        self.size_slider = QSlider(Qt.Orientation.Horizontal)
        self.size_slider.setRange(2, 128)
        self.size_slider.setValue(int(self._brush.size_px))
        self.size_slider.valueChanged.connect(self._on_brush_param_changed)
        slider_bar.addWidget(self.size_slider)

        slider_bar.addWidget(QLabel("透明"))
        self.opacity_slider = QSlider(Qt.Orientation.Horizontal)
        self.opacity_slider.setRange(5, 100)
        self.opacity_slider.setValue(int(self._brush.opacity * 100))
        self.opacity_slider.valueChanged.connect(self._on_brush_param_changed)
        slider_bar.addWidget(self.opacity_slider)

        slider_bar.addWidget(QLabel("硬度"))
        self.hardness_slider = QSlider(Qt.Orientation.Horizontal)
        self.hardness_slider.setRange(0, 100)
        self.hardness_slider.setValue(int(self._brush.hardness * 100))
        self.hardness_slider.valueChanged.connect(self._on_brush_param_changed)
        slider_bar.addWidget(self.hardness_slider)
        layout.addLayout(slider_bar)

        preset_bar = QHBoxLayout()
        preset_bar.addWidget(QLabel("专业笔刷:"))
        self.preset_combo = QComboBox()
        for preset in BrushPresetRegistry().list_presets():
            self.preset_combo.addItem(f"[{preset.category}] {preset.name}", preset.brush_id)
        self.preset_combo.currentIndexChanged.connect(
            lambda: self.preset_selected.emit(str(self.preset_combo.currentData()))
        )
        self.mirror_cb = QCheckBox("左右镜像")
        self.mirror_cb.toggled.connect(self.mirror_toggled.emit)
        self.save_preset_btn = QPushButton("存预设")
        self.load_preset_btn = QPushButton("载预设")
        self.save_preset_btn.clicked.connect(self._on_save_preset)
        self.load_preset_btn.clicked.connect(self._on_load_preset)
        preset_bar.addWidget(self.preset_combo, stretch=1)
        preset_bar.addWidget(self.mirror_cb)
        preset_bar.addWidget(self.save_preset_btn)
        preset_bar.addWidget(self.load_preset_btn)
        layout.addLayout(preset_bar)

        # Color swatches + live brush/hair stroke preview
        swatch_bar = QHBoxLayout()
        swatch_bar.addWidget(QLabel("色板:"))
        swatches = (
            ("浅肤", (236, 198, 174, 255)),
            ("自然", (218, 172, 146, 255)),
            ("深眉", (52, 36, 28, 255)),
            ("棕眉", (96, 62, 44, 255)),
            ("黑睫", (20, 16, 16, 255)),
            ("唇红", (168, 72, 78, 255)),
            ("雀斑", (158, 102, 72, 255)),
        )
        for label, rgba in swatches:
            sbtn = QPushButton(label)
            sbtn.setMaximumWidth(42)
            sbtn.setStyleSheet(
                f"background-color: rgb({rgba[0]}, {rgba[1]}, {rgba[2]}); "
                f"color: {'#fff' if sum(rgba[:3]) < 360 else '#000'};"
            )
            sbtn.clicked.connect(lambda _=False, c=rgba: self.set_brush_color(c))
            swatch_bar.addWidget(sbtn)

        self.brush_preview_label = QLabel()
        self.brush_preview_label.setFixedSize(120, 36)
        swatch_bar.addWidget(self.brush_preview_label)
        layout.addLayout(swatch_bar)

        self.canvas.selection_created.connect(self._forward_selection)
        layout.addWidget(self.canvas, stretch=1)
        self._update_color_button()

    def update_brush_preview(self, preset: BrushDefinition) -> None:
        img = render_brush_preview(preset, width=120, height=36)
        self.brush_preview_label.setPixmap(pil_to_pixmap(img))

    def _on_save_preset(self) -> None:
        bid = str(self.preset_combo.currentData())
        path, _ = QFileDialog.getSaveFileName(self, "保存笔刷预设", "", "JSON (*.json)")
        if path:
            BrushPresetRegistry().save_preset(bid, path)

    def _on_load_preset(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "加载笔刷预设", "", "JSON (*.json)")
        if path:
            preset = BrushPresetRegistry().load_preset(path)
            self.preset_combo.addItem(f"[{preset.category}] {preset.name}", preset.brush_id)
            self.preset_combo.setCurrentIndex(self.preset_combo.count() - 1)

    def _forward_selection(self, payload: object) -> None:
        if isinstance(payload, tuple) and len(payload) == 2 and payload[0] == "brush":
            self.selection_action.emit("brush", payload[1])
        else:
            self.selection_action.emit("polygon", payload)

    def _select_tool(self, tool: BrushToolType) -> None:
        self._brush.tool = tool
        self.canvas.set_mode("paint", tool=tool)
        self.tool_selected.emit(tool)
        self.brush_changed.emit(self._brush)

    def _on_brush_param_changed(self) -> None:
        self._brush.size_px = float(self.size_slider.value())
        self._brush.opacity = self.opacity_slider.value() / 100.0
        self._brush.hardness = self.hardness_slider.value() / 100.0
        self.brush_changed.emit(self._brush)

    def _pick_dialog_color(self) -> None:
        r, g, b, a = self._brush.color_rgba
        color = QColorDialog.getColor(QColor(r, g, b, a), self, "选择画笔颜色")
        if color.isValid():
            self.set_brush_color((color.red(), color.green(), color.blue(), 255))

    def set_brush_color(self, rgba: tuple[int, int, int, int]) -> None:
        self._brush.color_rgba = rgba
        self._update_color_button()
        self.brush_changed.emit(self._brush)

    def _update_color_button(self) -> None:
        r, g, b, _ = self._brush.color_rgba
        self.color_btn.setStyleSheet(f"background-color: rgb({r}, {g}, {b});")

    def _on_domain_changed(self) -> None:
        domain = self.domain_combo.currentData()
        if isinstance(domain, SkinUVDomain):
            self.domain_changed.emit(domain)

    def set_texture(self, image: Image.Image) -> None:
        self.canvas.set_image(image)

    def has_loaded_texture(self) -> bool:
        return self.canvas.has_image()
