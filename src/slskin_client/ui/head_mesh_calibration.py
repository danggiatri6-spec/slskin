"""Interactive per-head mesh UV calibration using clicked UV triangle anchors."""

# Ruff 0.9.9 reports a false-positive import-order violation for the Qt/PySide block.
# Keep the explicit, conventional grouping until the linter configuration is normalized.
# ruff: noqa: I001

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import QPointF, Qt, Signal
from PySide6.QtGui import QColor, QMouseEvent, QPainter, QPen
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from slskin_core.photo2skin.photo_alignment import (
    MESH_ALIGNMENT_ANCHOR_NAMES,
    MeshUVCalibrationProfile,
    locate_uv_triangle_barycentric,
    mesh_uv_fingerprint,
)


_REQUIRED_ANCHORS = (
    "eye_center_left",
    "eye_center_right",
    "nose_tip",
    "mouth_corner_left",
    "mouth_corner_right",
    "chin",
)


class _HeadUVCanvas(QWidget):
    uv_clicked = Signal(float, float)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._uvs: np.ndarray | None = None
        self._faces: np.ndarray | None = None
        self._anchors: dict[str, tuple[float, float]] = {}
        self._pick_mode = False
        self.setMinimumSize(240, 240)

    def set_mesh(self, uvs: np.ndarray, faces: np.ndarray) -> None:
        self._uvs = np.asarray(uvs, dtype=np.float32)
        self._faces = np.asarray(faces, dtype=np.int32)
        self.update()

    def set_anchors(self, anchors: dict[str, tuple[float, float]]) -> None:
        self._anchors = dict(anchors)
        self.update()

    def set_pick_mode(self, enabled: bool) -> None:
        self._pick_mode = enabled
        self.setCursor(
            Qt.CursorShape.CrossCursor if enabled else Qt.CursorShape.ArrowCursor
        )
        self.update()

    def _screen(self, u: float, v: float) -> QPointF:
        pad = 12.0
        size = max(1.0, min(self.width(), self.height()) - 2 * pad)
        ox = (self.width() - size) / 2.0
        oy = (self.height() - size) / 2.0
        return QPointF(ox + u * size, oy + (1.0 - v) * size)

    def _uv(self, point: QPointF) -> tuple[float, float] | None:
        pad = 12.0
        size = max(1.0, min(self.width(), self.height()) - 2 * pad)
        ox = (self.width() - size) / 2.0
        oy = (self.height() - size) / 2.0
        u = (point.x() - ox) / size
        v = 1.0 - (point.y() - oy) / size
        if not (0.0 <= u <= 1.0 and 0.0 <= v <= 1.0):
            return None
        return float(u), float(v)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(25, 28, 34))
        top_left = self._screen(0.0, 1.0)
        bottom_right = self._screen(1.0, 0.0)
        painter.setPen(QPen(QColor(100, 108, 120), 1))
        painter.drawRect(
            int(top_left.x()),
            int(top_left.y()),
            int(bottom_right.x() - top_left.x()),
            int(bottom_right.y() - top_left.y()),
        )
        if self._uvs is not None and self._faces is not None:
            painter.setPen(QPen(QColor(105, 170, 205, 150), 1))
            for tri in self._faces[:12000]:
                a, b, c = (self._screen(*self._uvs[i]) for i in tri)
                painter.drawLine(a, b)
                painter.drawLine(b, c)
                painter.drawLine(c, a)
        for name, uv in self._anchors.items():
            point = self._screen(*uv)
            painter.setPen(QPen(QColor(255, 220, 80), 2))
            painter.setBrush(QColor(235, 80, 75))
            painter.drawEllipse(point, 4.5, 4.5)
            painter.drawText(point + QPointF(6, -5), name)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() != Qt.MouseButton.LeftButton or not self._pick_mode:
            return
        uv = self._uv(event.position())
        if uv is not None:
            self.uv_clicked.emit(*uv)


class HeadMeshCalibrationWidget(QWidget):
    """Click anatomical positions on a real head UV atlas and save mesh-bound anchors."""

    profile_changed = Signal(object)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._mesh = None
        self._pick_mesh = None
        self._face_offset = 0
        self._profile: MeshUVCalibrationProfile | None = None
        self._anchor_uvs: dict[str, tuple[float, float]] = {}

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("<b>头部网格解剖锚点校准</b>"))
        layout.addWidget(
            QLabel(
                "选择一个五官锚点，然后在真实 Head UV 网格上点击对应位置。"
                "保存后会绑定当前网格指纹，网格拓扑或 UV 改变时自动失效。"
            )
        )

        row = QHBoxLayout()
        self.anchor_combo = QComboBox()
        self.anchor_combo.addItems(MESH_ALIGNMENT_ANCHOR_NAMES)
        self.pick_btn = QPushButton("在 UV 上拾取锚点")
        self.pick_btn.setCheckable(True)
        self.pick_btn.toggled.connect(self.canvas_pick_mode)
        row.addWidget(self.anchor_combo, stretch=1)
        row.addWidget(self.pick_btn)
        layout.addLayout(row)

        self.canvas = _HeadUVCanvas(self)
        self.canvas.uv_clicked.connect(self._on_uv_clicked)
        layout.addWidget(self.canvas, stretch=1)

        self.status_label = QLabel("尚未绑定 Head 网格")
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)

        buttons = QHBoxLayout()
        self.remove_btn = QPushButton("删除当前锚点")
        self.load_btn = QPushButton("加载校准 JSON")
        self.save_btn = QPushButton("保存网格校准 JSON")
        self.remove_btn.clicked.connect(self._remove_anchor)
        self.load_btn.clicked.connect(self._load_profile)
        self.save_btn.clicked.connect(self._save_profile)
        buttons.addWidget(self.remove_btn)
        buttons.addWidget(self.load_btn)
        buttons.addWidget(self.save_btn)
        layout.addLayout(buttons)

    def canvas_pick_mode(self, enabled: bool) -> None:
        self.canvas.set_pick_mode(enabled)
        self.pick_btn.setText("点击 UV 位置…" if enabled else "在 UV 上拾取锚点")

    def bind_mesh(self, mesh) -> None:
        self._mesh = mesh
        self._profile = None
        self._anchor_uvs.clear()
        self.profile_changed.emit(None)
        self._face_offset = 0
        faces = np.asarray(mesh.faces, dtype=np.int32)
        ranges = getattr(mesh, "domain_face_ranges", {}) or {}
        head_range = ranges.get("head")
        if head_range is not None:
            self._face_offset = int(head_range[0])
            faces = faces[head_range[0] : head_range[1]]
        self._pick_mesh = type(
            "HeadUVPickMesh",
            (),
            {"faces": faces, "uvs": np.asarray(mesh.uvs)},
        )()
        self.canvas.set_mesh(mesh.uvs, faces)
        self._refresh_status()

    def _on_uv_clicked(self, u: float, v: float) -> None:
        if self._mesh is None or self._pick_mesh is None:
            self.status_label.setText("请先绑定一个 Head 网格")
            return
        name = self.anchor_combo.currentText()
        try:
            face_index, barycentric = locate_uv_triangle_barycentric(
                self._pick_mesh, (u, v)
            )
        except ValueError as exc:
            self.status_label.setText(str(exc))
            return

        if self._profile is None:
            self._profile = MeshUVCalibrationProfile(
                mesh_fingerprint=mesh_uv_fingerprint(self._mesh),
                anchor_faces={},
            )
        self._profile.anchor_faces[name] = (
            face_index + self._face_offset,
            barycentric,
        )
        self._anchor_uvs[name] = (u, v)
        self.pick_btn.setChecked(False)
        self.canvas.set_anchors(self._anchor_uvs)
        self._refresh_status(f"已记录 {name}")
        self.profile_changed.emit(self._profile)

    def _remove_anchor(self) -> None:
        name = self.anchor_combo.currentText()
        self._anchor_uvs.pop(name, None)
        if self._profile is not None:
            self._profile.anchor_faces.pop(name, None)
        self.canvas.set_anchors(self._anchor_uvs)
        self._refresh_status(f"已删除 {name}")
        self.profile_changed.emit(self._profile)

    def _refresh_status(self, prefix: str = "") -> None:
        if self._mesh is None:
            self.status_label.setText("尚未绑定 Head 网格")
            return
        anchors = self._profile.anchor_faces if self._profile is not None else {}
        missing = [name for name in _REQUIRED_ANCHORS if name not in anchors]
        text = (
            f"{prefix} | " if prefix else ""
        ) + f"已校准 {len(anchors)}/{len(MESH_ALIGNMENT_ANCHOR_NAMES)} 个锚点"
        if missing:
            text += "；核心锚点尚缺：" + "、".join(missing)
        else:
            text += "；核心锚点完整，可用于 Photo2Skin"
        self.status_label.setText(text)

    def _load_profile(self) -> None:
        if self._mesh is None:
            self.status_label.setText("请先绑定一个 Head 网格")
            return
        path, _ = QFileDialog.getOpenFileName(self, "加载 Head 网格校准", "", "JSON (*.json)")
        if not path:
            return
        try:
            profile = MeshUVCalibrationProfile.model_validate_json(
                Path(path).read_text(encoding="utf-8")
            )
            if profile.mesh_fingerprint != mesh_uv_fingerprint(self._mesh):
                raise ValueError("校准文件对应的网格指纹与当前 Head 网格不一致")
            faces = np.asarray(self._mesh.faces, dtype=np.int64)
            uvs = np.asarray(self._mesh.uvs, dtype=np.float64)
            restored: dict[str, tuple[float, float]] = {}
            for name, (face_index, barycentric) in profile.anchor_faces.items():
                if face_index < 0 or face_index >= len(faces):
                    raise ValueError(f"锚点 {name} 引用了无效三角面")
                weights = np.asarray(barycentric, dtype=np.float64)
                if weights.shape != (3,) or not np.isclose(weights.sum(), 1.0):
                    raise ValueError(f"锚点 {name} 的重心坐标无效")
                uv = weights @ uvs[faces[face_index]]
                restored[name] = (float(uv[0]), float(uv[1]))
            self._profile = profile
            self._anchor_uvs = restored
            self.canvas.set_anchors(restored)
            self._refresh_status(f"已加载 {Path(path).name}")
            self.profile_changed.emit(self._profile)
        except (OSError, ValueError) as exc:
            self.status_label.setText(f"加载失败：{exc}")

    def _save_profile(self) -> None:
        if self._profile is None or not self._profile.anchor_faces:
            self.status_label.setText("请先至少拾取一个网格锚点")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "保存 Head 网格校准", "head_uv_calibration.json", "JSON (*.json)"
        )
        if not path:
            return
        Path(path).write_text(
            self._profile.model_dump_json(indent=2),
            encoding="utf-8",
        )
        self.status_label.setText(f"校准已保存：{path}")
