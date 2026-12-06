"""SL Asset Export, Skeleton Viewer, and Skin Weight Inspector panel in Creator."""

from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSpinBox,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from slskin_core.bento.skeleton_validator import validate_skeleton
from slskin_core.bento.weight_processor import process_skin_weights
from slskin_core.mesh.mesh_model import SLMeshData


class SLExportPanel(QWidget):
    """Inspector tab for Skeleton, Skin Weights, SL Texture Export, and Bento DAE Export."""

    export_texture_requested = Signal(dict)
    export_dae_requested = Signal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("<b>SL 资产导出与骨骼权重检查</b>"))

        self.skel_summary = QTextEdit()
        self.skel_summary.setReadOnly(True)
        self.skel_summary.setMaximumHeight(130)
        layout.addWidget(self.skel_summary)

        # Texture export controls
        layout.addWidget(QLabel("<b>SL 皮肤贴图导出</b>"))
        dom_row = QHBoxLayout()
        dom_row.addWidget(QLabel("导出区域:"))
        self.domain_combo = QComboBox()
        self.domain_combo.addItem("当前激活域", "active")
        self.domain_combo.addItem("Head (头部)", "head")
        self.domain_combo.addItem("Upper Body (上半身)", "upper_body")
        self.domain_combo.addItem("Lower Body (下半身)", "lower_body")
        self.domain_combo.addItem("全部三域 (All)", "all")
        dom_row.addWidget(self.domain_combo)
        layout.addLayout(dom_row)
        row1 = QHBoxLayout()
        self.fmt_combo = QComboBox()
        self.fmt_combo.addItems(["PNG", "TGA"])
        self.res_combo = QComboBox()
        self.res_combo.addItem("1024", 1024)
        self.res_combo.addItem("2048", 2048)
        self.mode_combo = QComboBox()
        self.mode_combo.addItems(["RGBA", "RGB"])
        self.pad_spin = QSpinBox()
        self.pad_spin.setRange(0, 64)
        self.pad_spin.setValue(16)
        row1.addWidget(self.fmt_combo)
        row1.addWidget(self.res_combo)
        row1.addWidget(self.mode_combo)
        row1.addWidget(QLabel("Pad"))
        row1.addWidget(self.pad_spin)
        layout.addLayout(row1)

        btn_row = QHBoxLayout()
        self.export_tex_btn = QPushButton("导出 SL 贴图")
        self.export_dae_btn = QPushButton("导出 Bento DAE")
        self.export_tex_btn.clicked.connect(self._on_export_texture)
        self.export_dae_btn.clicked.connect(self._on_export_dae)
        btn_row.addWidget(self.export_tex_btn)
        btn_row.addWidget(self.export_dae_btn)
        layout.addLayout(btn_row)

        self.export_log = QTextEdit()
        self.export_log.setReadOnly(True)
        layout.addWidget(self.export_log, stretch=1)

    def inspect_mesh(self, mesh: SLMeshData) -> None:
        skel_rep = validate_skeleton(mesh.skeleton)
        _, w_rep = process_skin_weights(
            mesh.skin_weights, mesh.skeleton, zero_weight_policy="assign_root"
        )
        self.skel_summary.setPlainText(
            f"Mesh: {mesh.profile.name} ({len(mesh.positions)} 顶点, {len(mesh.faces)} 面)\n"
            f"Skeleton: {skel_rep.skeleton_type} | 关节={skel_rep.joint_count} "
            f"| 有效={skel_rep.is_valid}\n"
            f"Weights: 截断(>4骨)={w_rep.truncated_vertices}, "
            f"零权重={w_rep.zero_weight_vertices}\n"
            f"非流形边={mesh.profile.validation.non_manifold_edge_count} | "
            f"退化面={mesh.profile.validation.invalid_triangle_count}"
        )

    def _on_export_texture(self) -> None:
        out_dir = QFileDialog.getExistingDirectory(self, "选择 SL 贴图导出目录")
        if not out_dir:
            return
        self.export_texture_requested.emit(
            {
                "output_dir": out_dir,
                "domain": str(self.domain_combo.currentData() or "active"),
                "format": self.fmt_combo.currentText(),
                "resolution": int(self.res_combo.currentData()),
                "color_mode": self.mode_combo.currentText(),
                "padding_px": int(self.pad_spin.value()),
            }
        )

    def _on_export_dae(self) -> None:
        out_path, _ = QFileDialog.getSaveFileName(self, "导出 Bento DAE", "", "COLLADA (*.dae)")
        if out_path:
            self.export_dae_requested.emit(out_path)
