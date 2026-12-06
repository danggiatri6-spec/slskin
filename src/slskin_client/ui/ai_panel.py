"""AI Edit Panel in Creator workspace for M3 masked local inpainting."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QSlider,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from slskin_core.assets import ProtectionRegion, SkinUVDomain


class AIEditPanel(QWidget):
    """Natural-language AI edit panel with strength, protection, progress, and A/B compare."""

    inpaint_requested = Signal(str, list, float)
    plan_confirmed = Signal()
    plan_rejected = Signal()
    undo_requested = Signal()
    compare_toggled = Signal(bool)
    mask_params_changed = Signal(int, int)
    connection_test_requested = Signal(str, str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("<b>AI 局部重绘与自然语言创作面板 (M6)</b>"))

        # Backend & Model selectors
        backend_row = QHBoxLayout()
        backend_row.addWidget(QLabel("后端"))
        self.backend_combo = QComboBox()
        self.backend_combo.addItem("Mock 测试 (mock-inpaint-v0)", "mock-inpaint-v0")
        self.backend_combo.addItem("OpenAI Images (gpt-image-1)", "gpt-image-1")
        self.backend_combo.addItem("Remote AI API (remote-inpaint-v1)", "remote-inpaint-v1")
        self.backend_combo.addItem("Local GPU (local-inpaint-v1)", "local-inpaint-v1")
        backend_row.addWidget(self.backend_combo, stretch=1)

        backend_row.addWidget(QLabel("模型"))
        self.model_combo = QComboBox()
        self.model_combo.addItems(
            ["default", "gpt-image-1", "gpt-4o-mini", "sdxl-inpaint", "flux-fill"]
        )
        backend_row.addWidget(self.model_combo)
        layout.addLayout(backend_row)

        # Provider settings & API connection test
        prov_row = QHBoxLayout()
        prov_row.addWidget(QLabel("Key环境变量"))
        self.api_key_env_input = QLineEdit("SLSKIN_OPENAI_API_KEY")
        prov_row.addWidget(self.api_key_env_input, stretch=1)
        self.test_conn_btn = QPushButton("测试连接")
        self.test_conn_btn.clicked.connect(self._on_test_connection)
        prov_row.addWidget(self.test_conn_btn)
        layout.addLayout(prov_row)

        self.conn_status_label = QLabel("连接状态：未测试（无 Key 时本地功能正常运行）")
        layout.addWidget(self.conn_status_label)

        self.prompt_input = QLineEdit()
        self.prompt_input.setPlaceholderText("例如：增加自然雀斑 / 让皮肤更细腻")
        self.prompt_input.returnPressed.connect(self._on_request_inpaint)
        layout.addWidget(self.prompt_input)

        self.selection_label = QLabel("选区状态：未设置选区")
        layout.addWidget(self.selection_label)

        # Mask Dilate/Erode & Feather sliders
        mask_row = QHBoxLayout()
        mask_row.addWidget(QLabel("扩张/收缩"))
        self.dilate_slider = QSlider(Qt.Orientation.Horizontal)
        self.dilate_slider.setRange(-24, 24)
        self.dilate_slider.setValue(0)
        self.dilate_slider.valueChanged.connect(self._on_mask_param_changed)
        mask_row.addWidget(self.dilate_slider)

        mask_row.addWidget(QLabel("羽化"))
        self.feather_slider = QSlider(Qt.Orientation.Horizontal)
        self.feather_slider.setRange(0, 32)
        self.feather_slider.setValue(8)
        self.feather_slider.valueChanged.connect(self._on_mask_param_changed)
        mask_row.addWidget(self.feather_slider)
        layout.addLayout(mask_row)

        # Strength slider
        str_row = QHBoxLayout()
        self.strength_label = QLabel("重绘强度: 65%")
        self.strength_slider = QSlider(Qt.Orientation.Horizontal)
        self.strength_slider.setRange(10, 100)
        self.strength_slider.setValue(65)
        self.strength_slider.valueChanged.connect(
            lambda v: self.strength_label.setText(f"重绘强度: {v}%")
        )
        str_row.addWidget(self.strength_label)
        str_row.addWidget(self.strength_slider, stretch=1)
        layout.addLayout(str_row)

        layout.addWidget(QLabel("保护区域与保留特征设置（最高优先级）："))
        prot_row = QHBoxLayout()
        self.prot_landmarks = QCheckBox("保护五官轮廓")
        self.prot_nose_ala = QCheckBox("保护鼻翼")
        self.preserve_tone = QCheckBox("保留原有肤色")
        self.preserve_pores = QCheckBox("保留毛孔")
        self.prot_landmarks.setChecked(True)
        self.preserve_tone.setChecked(True)
        self.preserve_pores.setChecked(True)
        self.prot_landmarks.toggled.connect(self._on_mask_param_changed)
        self.prot_nose_ala.toggled.connect(self._on_mask_param_changed)
        prot_row.addWidget(self.prot_landmarks)
        prot_row.addWidget(self.prot_nose_ala)
        prot_row.addWidget(self.preserve_tone)
        prot_row.addWidget(self.preserve_pores)
        layout.addLayout(prot_row)

        req_row = QHBoxLayout()
        self.submit_btn = QPushButton("提交局部重绘")
        self.regen_btn = QPushButton("重新生成")
        self.submit_btn.clicked.connect(self._on_request_inpaint)
        self.regen_btn.clicked.connect(self._on_request_inpaint)
        req_row.addWidget(self.submit_btn)
        req_row.addWidget(self.regen_btn)
        layout.addLayout(req_row)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        layout.addWidget(self.progress_bar)

        self.compare_btn = QPushButton("前后对比：当前显示修改后")
        self.compare_btn.setCheckable(True)
        self.compare_btn.setEnabled(False)
        self.compare_btn.toggled.connect(self._on_compare_toggled)
        layout.addWidget(self.compare_btn)

        self.preview_box = QTextEdit()
        self.preview_box.setReadOnly(True)
        self.preview_box.setPlaceholderText(
            "此处展示 AI 局部重绘元数据与 Editable Mask 覆盖率（Mock 后端明确标注为测试结果）。"
        )
        layout.addWidget(self.preview_box, stretch=1)

        action_row = QHBoxLayout()
        self.confirm_btn = QPushButton("接受修改")
        self.reject_btn = QPushButton("拒绝修改")
        self.undo_btn = QPushButton("撤销")
        self.confirm_btn.setEnabled(False)
        self.reject_btn.setEnabled(False)
        self.confirm_btn.clicked.connect(self.plan_confirmed.emit)
        self.reject_btn.clicked.connect(self.plan_rejected.emit)
        self.undo_btn.clicked.connect(self.undo_requested.emit)
        action_row.addWidget(self.confirm_btn)
        action_row.addWidget(self.reject_btn)
        action_row.addWidget(self.undo_btn)
        layout.addLayout(action_row)

        # History, Cost & Error status
        meta_row = QHBoxLayout()
        meta_row.addWidget(QLabel("历史版本"))
        self.history_combo = QComboBox()
        meta_row.addWidget(self.history_combo, stretch=1)
        self.cost_label = QLabel("成本: $0.0000 | 调用: 0")
        meta_row.addWidget(self.cost_label)
        layout.addLayout(meta_row)

        self.error_label = QLabel("")
        self.error_label.setStyleSheet("color: #cc3333;")
        layout.addWidget(self.error_label)

    def _on_test_connection(self) -> None:
        backend_id = str(self.backend_combo.currentData() or "mock-inpaint-v0")
        env_name = self.api_key_env_input.text().strip() or "SLSKIN_OPENAI_API_KEY"
        self.connection_test_requested.emit(backend_id, env_name)

    def set_connection_status(self, ok: bool, message: str) -> None:
        prefix = "连接就绪" if ok else "未就绪"
        self.conn_status_label.setText(f"连接状态：{prefix} — {message}")

    def set_cost_summary(self, calls: int, cost_usd: float) -> None:
        self.cost_label.setText(f"成本: ${cost_usd:.4f} | 调用: {calls}")

    def add_revision_entry(self, revision_id: str, label: str) -> None:
        self.history_combo.addItem(f"{revision_id}: {label}", revision_id)
        self.history_combo.setCurrentIndex(self.history_combo.count() - 1)

    def set_error(self, message: str) -> None:
        self.error_label.setText(message)

    def current_protections(self) -> list[ProtectionRegion]:
        protections: list[ProtectionRegion] = []
        if self.prot_landmarks.isChecked():
            protections.append(
                ProtectionRegion(
                    region_id="facial_landmarks",
                    name="Facial Landmarks",
                    domain=SkinUVDomain.HEAD,
                )
            )
        if self.prot_nose_ala.isChecked():
            protections.append(
                ProtectionRegion(
                    region_id="nose_ala",
                    name="Nose Wings / Ala",
                    domain=SkinUVDomain.HEAD,
                )
            )
        return protections

    def _on_mask_param_changed(self) -> None:
        self.mask_params_changed.emit(self.dilate_slider.value(), self.feather_slider.value())

    def _on_request_inpaint(self) -> None:
        prompt = self.prompt_input.text().strip()
        if not prompt:
            self.set_error("请输入自然语言编辑指令")
            return
        self.set_error("")
        self.progress_bar.setValue(25)
        self.inpaint_requested.emit(
            prompt, self.current_protections(), self.strength_slider.value() / 100.0
        )

    def _on_compare_toggled(self, show_original: bool) -> None:
        self.compare_btn.setText(
            "前后对比：当前显示原图" if show_original else "前后对比：当前显示修改后"
        )
        self.compare_toggled.emit(show_original)

    def show_inpaint_ready(self, summary_text: str) -> None:
        self.progress_bar.setValue(100)
        self.preview_box.setPlainText(summary_text)
        self.confirm_btn.setEnabled(True)
        self.reject_btn.setEnabled(True)
        self.compare_btn.setEnabled(True)
        self.compare_btn.setChecked(False)

    def clear_pending_plan(self, message: str = "") -> None:
        if message:
            self.preview_box.setPlainText(message)
        self.progress_bar.setValue(0)
        self.confirm_btn.setEnabled(False)
        self.reject_btn.setEnabled(False)
        self.compare_btn.setEnabled(False)
        self.compare_btn.setChecked(False)
