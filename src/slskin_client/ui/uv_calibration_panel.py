"""UV Region Calibration panel with UV Wireframe display, polygon editing, and overlap check."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, Qt, Signal
from PySide6.QtGui import QColor, QMouseEvent, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from slskin_core.mesh_importer import SLMeshProfile, import_sl_mesh
from slskin_core.uv_regions import UVRegionProfile, get_default_uv_profile


class _UVWireframeCanvas(QWidget):
    """Draws mesh UV wireframe, calibrated/unverified regions, and interactive polygon points."""

    polygon_finished = Signal(list)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._uvs: np.ndarray | None = None
        self._faces: np.ndarray | None = None
        self._profile: UVRegionProfile = get_default_uv_profile("sl_standard_v1")
        self._selected_region_id: str | None = None
        self._drawing_points: list[tuple[float, float]] = []
        self.setMinimumSize(240, 240)

    def set_mesh_uvs(self, uvs: np.ndarray, faces: np.ndarray) -> None:
        self._uvs = uvs
        self._faces = faces
        self.update()

    def set_profile(self, profile: UVRegionProfile, selected_id: str | None = None) -> None:
        self._profile = profile
        self._selected_region_id = selected_id
        self.update()

    def clear_drawing(self) -> None:
        self._drawing_points.clear()
        self.update()

    def _uv_to_screen(self, u: float, v: float) -> QPointF:
        pad = 12.0
        size = max(min(self.width(), self.height()) - 2 * pad, 1.0)
        ox = (self.width() - size) / 2.0
        oy = (self.height() - size) / 2.0
        return QPointF(ox + u * size, oy + (1.0 - v) * size)

    def _screen_to_uv(self, pos: QPointF) -> tuple[float, float]:
        pad = 12.0
        size = max(min(self.width(), self.height()) - 2 * pad, 1.0)
        ox = (self.width() - size) / 2.0
        oy = (self.height() - size) / 2.0
        u = max(0.0, min(1.0, (pos.x() - ox) / size))
        v = max(0.0, min(1.0, 1.0 - (pos.y() - oy) / size))
        return float(u), float(v)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(28, 30, 36))

        # UV square border
        tl = self._uv_to_screen(0.0, 1.0)
        br = self._uv_to_screen(1.0, 0.0)
        painter.setPen(QPen(QColor(90, 95, 110), 1))
        painter.drawRect(int(tl.x()), int(tl.y()), int(br.x() - tl.x()), int(br.y() - tl.y()))

        # UV Wireframe
        if self._uvs is not None and self._faces is not None and len(self._uvs) > 0:
            painter.setPen(QPen(QColor(110, 175, 210, 140), 1))
            for tri in self._faces[:4000]:
                p0 = self._uv_to_screen(float(self._uvs[tri[0], 0]), float(self._uvs[tri[0], 1]))
                p1 = self._uv_to_screen(float(self._uvs[tri[1], 0]), float(self._uvs[tri[1], 1]))
                p2 = self._uv_to_screen(float(self._uvs[tri[2], 0]), float(self._uvs[tri[2], 1]))
                painter.drawLine(p0, p1)
                painter.drawLine(p1, p2)
                painter.drawLine(p2, p0)

        # Regions overlay
        for rid, reg in self._profile.regions.items():
            is_sel = rid == self._selected_region_id
            if reg.calibration_status == "CALIBRATED":
                color = QColor(40, 220, 130, 210 if is_sel else 120)
            else:
                color = QColor(240, 165, 50, 210 if is_sel else 100)
            painter.setPen(QPen(color, 2 if is_sel else 1))
            if len(reg.polygon_uv) >= 3:
                poly = QPolygonF([self._uv_to_screen(u, v) for u, v in reg.polygon_uv])
                painter.drawPolygon(poly)
            else:
                u0, v0, u1, v1 = reg.uv_bounds
                a = self._uv_to_screen(u0, v1)
                b = self._uv_to_screen(u1, v0)
                painter.drawRect(int(a.x()), int(a.y()), int(b.x() - a.x()), int(b.y() - a.y()))

        # Active polygon draft
        if self._drawing_points:
            painter.setPen(QPen(QColor(0, 240, 255), 2))
            pts = [self._uv_to_screen(u, v) for u, v in self._drawing_points]
            for i in range(len(pts) - 1):
                painter.drawLine(pts[i], pts[i + 1])

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            uv = self._screen_to_uv(event.position())
            self._drawing_points.append(uv)
            if len(self._drawing_points) >= 4:
                poly = list(self._drawing_points)
                self._drawing_points.clear()
                self.polygon_finished.emit(poly)
            self.update()


class UVCalibrationWidget(QWidget):
    """UV Region Calibration tab for imported SL .dae/.obj Mesh Profiles."""

    mesh_imported = Signal(object)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._mesh_profile: SLMeshProfile | None = None
        self._profiles: dict[str, UVRegionProfile] = {
            "sl_standard_v1": get_default_uv_profile("sl_standard_v1"),
            "sl_bento_alt_v1": get_default_uv_profile("sl_bento_alt_v1"),
        }
        self._active_profile_key = "sl_standard_v1"

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("<b>SL Mesh & UV 区域校准</b>"))

        top_row = QHBoxLayout()
        self.import_mesh_btn = QPushButton("导入 SL Mesh (.dae/.obj)")
        self.import_mesh_btn.clicked.connect(self._on_import_mesh_dialog)
        self.profile_combo = QComboBox()
        self.profile_combo.addItems(["sl_standard_v1", "sl_bento_alt_v1"])
        self.profile_combo.currentTextChanged.connect(self._on_profile_changed)
        top_row.addWidget(self.import_mesh_btn)
        top_row.addWidget(self.profile_combo)
        layout.addLayout(top_row)

        self.mesh_status_label = QLabel("当前网格：程序化测试网格 (非真实 SL 头部)")
        layout.addWidget(self.mesh_status_label)

        self.wireframe_canvas = _UVWireframeCanvas(self)
        self.wireframe_canvas.polygon_finished.connect(self._on_polygon_calibrated)
        layout.addWidget(self.wireframe_canvas, stretch=1)

        self.region_list = QListWidget()
        self.region_list.currentRowChanged.connect(self._on_region_selected)
        layout.addWidget(self.region_list, stretch=1)

        btn_row = QHBoxLayout()
        self.save_profile_btn = QPushButton("保存 Profile")
        self.load_profile_btn = QPushButton("加载 Profile")
        self.save_profile_btn.clicked.connect(self._on_save_profile)
        self.load_profile_btn.clicked.connect(self._on_load_profile)
        btn_row.addWidget(self.save_profile_btn)
        btn_row.addWidget(self.load_profile_btn)
        layout.addLayout(btn_row)

        self.overlap_label = QLabel("重叠检测：未检测")
        layout.addWidget(self.overlap_label)
        self.refresh_ui()

    def bind_mesh(self, mesh, domain_name: str | None = None) -> None:
        """Bind an active SLMeshData (e.g. native SL .llm) and render its UV wireframe."""
        self._mesh_profile = mesh.profile
        faces = mesh.faces
        if domain_name and getattr(mesh, "domain_face_ranges", None):
            rng = mesh.domain_face_ranges.get(domain_name)
            if rng is not None:
                faces = mesh.faces[rng[0] : rng[1]]
        self.wireframe_canvas.set_mesh_uvs(mesh.uvs, faces)
        kind = "程序化测试网格" if mesh.profile.is_procedural_proxy else "SL 原生网格"
        self.mesh_status_label.setText(
            f"{kind}: {mesh.profile.name} "
            f"({mesh.profile.source_format.upper()}, "
            f"{len(mesh.positions)} 顶点, {len(faces)} 面)"
        )
        self.refresh_ui()

    @property
    def active_profile(self) -> UVRegionProfile:
        return self._profiles[self._active_profile_key]

    def load_mesh_file(self, path: str) -> SLMeshProfile:
        imported = import_sl_mesh(path)
        self._mesh_profile = imported.profile
        prof_key = imported.profile.name
        if prof_key not in self._profiles:
            self._profiles[prof_key] = get_default_uv_profile(prof_key)
            self.profile_combo.addItem(prof_key)
        self.profile_combo.setCurrentText(prof_key)
        self._active_profile_key = prof_key
        self.wireframe_canvas.set_mesh_uvs(imported.uvs, imported.faces)
        self.mesh_status_label.setText(
            f"已导入 SL Mesh: {imported.profile.name} "
            f"({imported.profile.source_format.upper()}, "
            f"{imported.profile.validation.face_count} 面)"
        )
        self.refresh_ui()
        self.mesh_imported.emit(imported)
        return imported.profile

    def _on_import_mesh_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "导入 SL Mesh (.dae / .obj)", "", "3D Mesh (*.dae *.obj)"
        )
        if path:
            self.load_mesh_file(path)

    def _on_profile_changed(self, key: str) -> None:
        if key in self._profiles:
            self._active_profile_key = key
            self.refresh_ui()

    def _on_region_selected(self, _row: int) -> None:
        item = self.region_list.currentItem()
        rid = item.data(Qt.ItemDataRole.UserRole) if item else None
        self.wireframe_canvas.set_profile(self.active_profile, rid)

    def _on_polygon_calibrated(self, poly: list[tuple[float, float]]) -> None:
        item = self.region_list.currentItem()
        if item is None:
            return
        rid = item.data(Qt.ItemDataRole.UserRole)
        if rid:
            self.active_profile.set_region_polygon(rid, poly)
            self.refresh_ui(select_id=rid)

    def _on_save_profile(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "保存 UV Profile", "", "JSON (*.json)")
        if path:
            self.active_profile.save_profile(path)

    def _on_load_profile(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "加载 UV Profile", "", "JSON (*.json)")
        if path:
            loaded = UVRegionProfile.load_profile(path)
            self._profiles[loaded.mesh_profile] = loaded
            if self.profile_combo.findText(loaded.mesh_profile) < 0:
                self.profile_combo.addItem(loaded.mesh_profile)
            self.profile_combo.setCurrentText(loaded.mesh_profile)
            self._active_profile_key = loaded.mesh_profile
            self.refresh_ui()

    def refresh_ui(self, select_id: str | None = None) -> None:
        self.region_list.blockSignals(True)
        self.region_list.clear()
        target_row = 0
        for idx, (rid, reg) in enumerate(self.active_profile.regions.items()):
            item = QListWidgetItem(f"[{reg.calibration_status}] {rid}")
            item.setData(Qt.ItemDataRole.UserRole, rid)
            self.region_list.addItem(item)
            if select_id == rid:
                target_row = idx
        self.region_list.blockSignals(False)
        if self.region_list.count() > 0:
            self.region_list.setCurrentRow(target_row)

        overlaps = self.active_profile.detect_region_overlaps()
        if overlaps:
            self.overlap_label.setText(f"重叠检测：发现 {len(overlaps)} 组区域重叠")
        else:
            self.overlap_label.setText("重叠检测：无重叠")
        self.wireframe_canvas.set_profile(self.active_profile, select_id)
