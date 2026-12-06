"""Professional Layer panel managing PaintLayers, groups, blend modes, locks, and order."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from slskin_core.creator import PaintLayer, TextureDocument


class LayerPanel(QWidget):
    """UI panel for creating, duplicating, grouping, blending, and reordering PaintLayers."""

    layers_changed = Signal()
    active_layer_changed = Signal(str)
    layer_duplicated = Signal(str, str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._doc: TextureDocument | None = None

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("<b>绘画图层 (PaintLayers)</b>"))

        btn_row = QHBoxLayout()
        self.add_btn = QPushButton("新建")
        self.dup_btn = QPushButton("复制")
        self.group_btn = QPushButton("建组")
        self.rename_btn = QPushButton("重命名")
        self.del_btn = QPushButton("删除")
        self.up_btn = QPushButton("上移")
        self.down_btn = QPushButton("下移")

        self.add_btn.clicked.connect(lambda: self.add_layer())
        self.dup_btn.clicked.connect(self.duplicate_selected_layer)
        self.group_btn.clicked.connect(self.create_group_layer)
        self.rename_btn.clicked.connect(self.rename_selected_layer)
        self.del_btn.clicked.connect(self.delete_selected_layer)
        self.up_btn.clicked.connect(lambda: self.move_selected_layer(-1))
        self.down_btn.clicked.connect(lambda: self.move_selected_layer(1))

        for b in (self.add_btn, self.dup_btn, self.group_btn, self.rename_btn, self.del_btn):
            btn_row.addWidget(b)
        layout.addLayout(btn_row)

        order_row = QHBoxLayout()
        order_row.addWidget(self.up_btn)
        order_row.addWidget(self.down_btn)
        order_row.addWidget(QLabel("混合:"))
        self.blend_combo = QComboBox()
        self.blend_combo.addItems(["normal", "multiply", "screen", "overlay"])
        self.blend_combo.currentTextChanged.connect(self._on_blend_changed)
        order_row.addWidget(self.blend_combo, stretch=1)
        layout.addLayout(order_row)

        self.list_widget = QListWidget()
        self.list_widget.setDragDropMode(QAbstractItemView.DragDropMode.InternalMove)
        self.list_widget.model().rowsMoved.connect(self._on_rows_reordered)
        self.list_widget.currentRowChanged.connect(self._on_selection_changed)
        layout.addWidget(self.list_widget, stretch=1)

        prop_row = QHBoxLayout()
        self.visible_cb = QCheckBox("显示")
        self.visible_cb.setChecked(True)
        self.visible_cb.toggled.connect(self._on_visibility_toggled)
        self.lock_cb = QCheckBox("锁定")
        self.lock_cb.toggled.connect(self._on_lock_toggled)
        self.lock_alpha_cb = QCheckBox("锁透明")
        self.lock_alpha_cb.toggled.connect(self._on_lock_alpha_toggled)
        prop_row.addWidget(self.visible_cb)
        prop_row.addWidget(self.lock_cb)
        prop_row.addWidget(self.lock_alpha_cb)
        layout.addLayout(prop_row)

        op_row = QHBoxLayout()
        op_row.addWidget(QLabel("透明度"))
        self.opacity_slider = QSlider(Qt.Orientation.Horizontal)
        self.opacity_slider.setRange(0, 100)
        self.opacity_slider.setValue(100)
        self.opacity_slider.valueChanged.connect(self._on_opacity_changed)
        op_row.addWidget(self.opacity_slider, stretch=1)
        layout.addLayout(op_row)

    def bind_document(self, doc: TextureDocument) -> None:
        self._doc = doc
        self.refresh()

    def refresh(self, select_id: str | None = None) -> None:
        self.list_widget.blockSignals(True)
        self.list_widget.clear()
        if self._doc is None:
            self.list_widget.blockSignals(False)
            return

        target_row = 0
        for idx, layer in enumerate(self._doc.paint_layers):
            vis_tag = "👁" if layer.visible else "🚫"
            grp_tag = "[组] " if layer.is_group else ("  ↳ " if layer.parent_group_id else "")
            lock_tag = "🔒" if layer.locked else ""
            text = (
                f"{vis_tag} {grp_tag}{layer.name} "
                f"({int(layer.opacity * 100)}%, {layer.blend_mode}){lock_tag}"
            )
            item = QListWidgetItem(text)
            item.setData(Qt.ItemDataRole.UserRole, layer.layer_id)
            self.list_widget.addItem(item)
            if select_id and layer.layer_id == select_id:
                target_row = idx

        self.list_widget.blockSignals(False)
        if self.list_widget.count() > 0:
            self.list_widget.setCurrentRow(target_row)
            self._sync_controls_for_selected()

    def _selected_layer(self) -> PaintLayer | None:
        if self._doc is None:
            return None
        item = self.list_widget.currentItem()
        if item is None:
            return None
        layer_id = item.data(Qt.ItemDataRole.UserRole)
        return next((lyr for lyr in self._doc.paint_layers if lyr.layer_id == layer_id), None)

    def _on_selection_changed(self, _row: int) -> None:
        self._sync_controls_for_selected()
        layer = self._selected_layer()
        if layer is not None:
            self.active_layer_changed.emit(layer.layer_id)

    def _sync_controls_for_selected(self) -> None:
        layer = self._selected_layer()
        if layer is None:
            return
        for w in (
            self.visible_cb,
            self.opacity_slider,
            self.blend_combo,
            self.lock_cb,
            self.lock_alpha_cb,
        ):
            w.blockSignals(True)
        self.visible_cb.setChecked(layer.visible)
        self.opacity_slider.setValue(int(layer.opacity * 100))
        self.blend_combo.setCurrentText(layer.blend_mode)
        self.lock_cb.setChecked(layer.locked)
        self.lock_alpha_cb.setChecked(layer.lock_alpha)
        for w in (
            self.visible_cb,
            self.opacity_slider,
            self.blend_combo,
            self.lock_cb,
            self.lock_alpha_cb,
        ):
            w.blockSignals(False)

    def add_layer(self, name: str | None = None) -> PaintLayer | None:
        if self._doc is None:
            return None
        layer_name = name or f"Paint Layer {len(self._doc.paint_layers) + 1}"
        layer = self._doc.add_paint_layer(layer_name)
        self.refresh(select_id=layer.layer_id)
        self.layers_changed.emit()
        return layer

    def duplicate_selected_layer(self) -> PaintLayer | None:
        layer = self._selected_layer()
        if self._doc is None or layer is None:
            return None
        copy = self._doc.duplicate_layer(layer.layer_id)
        self.layer_duplicated.emit(layer.layer_id, copy.layer_id)
        self.refresh(select_id=copy.layer_id)
        self.layers_changed.emit()
        return copy

    def create_group_layer(self) -> PaintLayer | None:
        if self._doc is None:
            return None
        grp = self._doc.create_group(f"Group {len(self._doc.paint_layers) + 1}")
        self.refresh(select_id=grp.layer_id)
        self.layers_changed.emit()
        return grp

    def rename_selected_layer(self) -> None:
        layer = self._selected_layer()
        if self._doc is None or layer is None:
            return
        text, ok = QInputDialog.getText(self, "重命名图层", "图层名称：", text=layer.name)
        if ok and text.strip():
            self._doc.rename_layer(layer.layer_id, text.strip())
            self.refresh(select_id=layer.layer_id)

    def delete_selected_layer(self) -> bool:
        layer = self._selected_layer()
        if self._doc is None or layer is None:
            return False
        removed = self._doc.remove_paint_layer(layer.layer_id)
        if removed:
            self.refresh()
            self.layers_changed.emit()
        return removed

    def move_selected_layer(self, direction: int) -> bool:
        layer = self._selected_layer()
        if self._doc is None or layer is None:
            return False
        moved = self._doc.move_layer(layer.layer_id, direction)
        if moved:
            self.refresh(select_id=layer.layer_id)
            self.layers_changed.emit()
        return moved

    def _on_rows_reordered(self, *_args) -> None:
        if self._doc is None:
            return
        ordered_ids = [
            self.list_widget.item(i).data(Qt.ItemDataRole.UserRole)
            for i in range(self.list_widget.count())
        ]
        id_to_layer = {lyr.layer_id: lyr for lyr in self._doc.paint_layers}
        self._doc.paint_layers = [id_to_layer[lid] for lid in ordered_ids if lid in id_to_layer]
        for idx, lyr in enumerate(self._doc.paint_layers):
            lyr.order = idx
        self.layers_changed.emit()

    def _on_blend_changed(self, mode: str) -> None:
        layer = self._selected_layer()
        if self._doc is None or layer is None:
            return
        self._doc.set_layer_blend_mode(layer.layer_id, mode)
        self.refresh(select_id=layer.layer_id)
        self.layers_changed.emit()

    def _on_visibility_toggled(self, checked: bool) -> None:
        layer = self._selected_layer()
        if self._doc is None or layer is None:
            return
        self._doc.set_layer_visibility(layer.layer_id, checked)
        self.refresh(select_id=layer.layer_id)
        self.layers_changed.emit()

    def _on_lock_toggled(self, checked: bool) -> None:
        layer = self._selected_layer()
        if self._doc is None or layer is None:
            return
        self._doc.set_layer_lock(layer.layer_id, checked)
        self.refresh(select_id=layer.layer_id)

    def _on_lock_alpha_toggled(self, checked: bool) -> None:
        layer = self._selected_layer()
        if self._doc is None or layer is None:
            return
        self._doc.set_layer_lock_alpha(layer.layer_id, checked)

    def _on_opacity_changed(self, value: int) -> None:
        layer = self._selected_layer()
        if self._doc is None or layer is None:
            return
        self._doc.set_layer_opacity(layer.layer_id, value / 100.0)
        self.refresh(select_id=layer.layer_id)
        self.layers_changed.emit()
