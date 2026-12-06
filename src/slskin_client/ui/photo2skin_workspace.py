"""Photo2Skin workspace: multi-photo import, landmark/skin parsing, UV projection, and handoff."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from slskin_client.session import ProjectSession
from slskin_client.ui.texture_editor import pil_to_pixmap
from slskin_client.ui.viewport3d import Viewport3D
from slskin_core.assets import SkinUVDomain, TextureResolution
from slskin_core.photo2skin.photo_parser import PhotoViewAngle, load_photo_input
from slskin_core.uv import UVIslandDetector


class Photo2SkinWorkspace(QWidget):
    """Photo2Skin workspace connected to Photo2SkinPipeline and shared ProjectSession."""

    open_in_creator_requested = Signal()

    def __init__(self, session: ProjectSession, parent=None) -> None:
        super().__init__(parent)
        self._session = session

        root = QHBoxLayout(self)

        left = QWidget(self)
        left_layout = QVBoxLayout(left)
        root.addWidget(left, stretch=2)

        left_layout.addWidget(QLabel("<b>Photo2Skin — 照片转换引擎</b>"))

        angle_row = QHBoxLayout()
        angle_row.addWidget(QLabel("照片视角:"))
        self.angle_combo = QComboBox()
        for ang in PhotoViewAngle:
            self.angle_combo.addItem(ang.value, ang)
        self.domain_combo = QComboBox()
        self.domain_combo.addItem("Head", "head")
        self.domain_combo.addItem("Upper Body", "upper_body")
        self.domain_combo.addItem("Lower Body", "lower_body")
        angle_row.addWidget(self.angle_combo)
        angle_row.addWidget(self.domain_combo)
        left_layout.addLayout(angle_row)

        photo_row = QHBoxLayout()
        self.import_photo_btn = QPushButton("导入照片 (JPG/PNG)")
        self.clear_photos_btn = QPushButton("清空照片")
        self.import_photo_btn.clicked.connect(self._import_photo_dialog)
        self.clear_photos_btn.clicked.connect(self._clear_photos)
        photo_row.addWidget(self.import_photo_btn)
        photo_row.addWidget(self.clear_photos_btn)
        left_layout.addLayout(photo_row)

        self.photo_summary_label = QLabel("已导入照片: 0 张")
        left_layout.addWidget(self.photo_summary_label)

        spec_row = QHBoxLayout()
        spec_row.addWidget(QLabel("目标贴图规格："))
        self.res_combo = QComboBox()
        self.res_combo.addItem("1024 x 1024 (SL 标准)", TextureResolution.RES_1024)
        self.res_combo.addItem("2048 x 2048 (高清)", TextureResolution.RES_2048)
        self.res_combo.currentIndexChanged.connect(self._on_resolution_changed)
        spec_row.addWidget(self.res_combo)
        left_layout.addLayout(spec_row)

        action_row = QHBoxLayout()
        self.convert_btn = QPushButton("生成 UV 皮肤贴图")
        self.accept_btn = QPushButton("接受并转入 Creator")
        self.prepare_btn = self.convert_btn  # Backward compatibility alias
        self.open_creator_btn = self.accept_btn
        self.convert_btn.clicked.connect(self._on_prepare_project)
        self.accept_btn.clicked.connect(self._on_accept_to_creator)
        action_row.addWidget(self.convert_btn)
        action_row.addWidget(self.accept_btn)
        left_layout.addLayout(action_row)

        export_row = QHBoxLayout()
        self.export_tex_btn = QPushButton("导出合成贴图 (PNG/TGA)")
        self.export_all_btn = QPushButton("导出全部三域 (Head/Upper/Lower)")
        self.export_tex_btn.clicked.connect(self._on_export_texture)
        self.export_all_btn.clicked.connect(self._on_export_all_textures)
        export_row.addWidget(self.export_tex_btn)
        export_row.addWidget(self.export_all_btn)
        left_layout.addLayout(export_row)

        left_layout.addWidget(QLabel("<b>头部 / 上半身 / 下半身资产预览</b>"))
        preview_row = QHBoxLayout()
        self.head_preview = self._make_preview_card("Head UV")
        self.upper_preview = self._make_preview_card("Upper Body UV")
        self.lower_preview = self._make_preview_card("Lower Body UV")
        preview_row.addWidget(self.head_preview)
        preview_row.addWidget(self.upper_preview)
        preview_row.addWidget(self.lower_preview)
        left_layout.addLayout(preview_row)

        left_layout.addWidget(QLabel("<b>Photo2Skin 管线状态</b>"))
        self.status_box = QTextEdit()
        self.status_box.setReadOnly(True)
        self.status_box.setPlainText(
            "[就绪] 此处仅用于导入人像照片（正/侧面）生成 UV 皮肤贴图。\n"
            "如需导入现成的 Head / Upper / Lower 皮肤 Texture，"
            "请切换到顶部「2. Creator」标签页。"
        )
        left_layout.addWidget(self.status_box, stretch=1)

        right = QWidget(self)
        right_layout = QVBoxLayout(right)
        right_layout.addWidget(QLabel("<b>3D 预览区域</b>"))
        self.viewport = Viewport3D(self)
        mesh = self._session.active_mesh
        self.viewport.set_mesh_geometry(
            mesh.positions,
            mesh.normals,
            mesh.uvs,
            mesh.faces,
            domain_face_ranges=mesh.domain_face_ranges,
        )
        right_layout.addWidget(self.viewport, stretch=1)
        root.addWidget(right, stretch=3)

        self.refresh_from_session()

    def _make_preview_card(self, title: str) -> QLabel:
        lbl = QLabel(title)
        lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lbl.setFixedSize(128, 128)
        lbl.setStyleSheet("border: 1px solid #555; background: #222; color: #ddd;")
        return lbl

    def add_photo_file(self, path: str) -> None:
        angle = self.angle_combo.currentData()
        domain = str(self.domain_combo.currentData() or "head")
        meta, img = load_photo_input(path, view_angle=angle, target_domain=domain)
        self._session.photo_inputs.append((meta, img))
        self.photo_summary_label.setText(f"已导入照片: {len(self._session.photo_inputs)} 张")
        self.status_box.append(
            f"[导入] {meta.format} ({meta.width}x{meta.height}, "
            f"{meta.view_angle.value}, {meta.target_domain})"
        )

    def _import_photo_dialog(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(self, "选择照片", "", "Images (*.png *.jpg *.jpeg)")
        for f in files:
            self.add_photo_file(f)

    def _clear_photos(self) -> None:
        self._session.photo_inputs.clear()
        self.photo_summary_label.setText("已导入照片: 0 张")

    def _on_resolution_changed(self) -> None:
        res = self.res_combo.currentData()
        if isinstance(res, TextureResolution):
            self._session.state.skin.resolution = res
            self.status_box.append(f"[规格] 目标贴图规格切换为 {res.value}x{res.value}。")

    def _on_prepare_project(self) -> None:
        res = self.res_combo.currentData()
        resolution = res if isinstance(res, TextureResolution) else TextureResolution.RES_1024
        res_int = int(resolution.value)
        if not self._session.photo_inputs or self._session.paint_engine.width != res_int:
            self._session.create_photo2skin_project(
                name=f"Photo2Skin ({resolution.value})",
                resolution=resolution,
            )
        if self._session.photo_inputs:
            mesh = self._session.active_mesh
            seams = UVIslandDetector.detect_seams(mesh.positions, mesh.uvs, mesh.faces)
            dom_str = str(self.domain_combo.currentData() or "head")
            target_domain = SkinUVDomain(dom_str)
            base_img = self._session.get_base_texture(target_domain)
            domain_photos = [
                item for item in self._session.photo_inputs
                if item[0].target_domain == target_domain.value
            ]
            if not domain_photos:
                self.status_box.append(
                    f"[提示] 当前没有导入 {target_domain.value} 域照片，请先选择对应目标域再导入。"
                )
                return
            result = self._session.photo2skin_pipeline.run(
                domain_photos,
                base_img,
                target_size=res_int,
                seams=seams,
            )
            self._session.last_photo2skin_result = result
            doc = self._session.texture_doc
            existing = next(
                (
                    lyr
                    for lyr in doc.paint_layers
                    if lyr.name == "Photo2Skin Result" and lyr.uv_domain == target_domain
                ),
                None,
            )
            layer = existing or doc.add_paint_layer("Photo2Skin Result", uv_domain=target_domain)
            result_pixels = np.array(result.texture_rgba.convert("RGBA"), dtype=np.uint8)
            feature_union = np.zeros(result_pixels.shape[:2], dtype=np.float32)
            for feature_mask in result.feature_masks_uv.values():
                feature_union = np.maximum(feature_union, np.clip(feature_mask, 0.0, 1.0))

            # Remove feature pixels from the skin base so each facial feature can
            # genuinely be hidden, recolored, or painted independently.
            base_pixels = result_pixels.copy()
            base_pixels[..., 3] = (
                base_pixels[..., 3].astype(np.float32) * (1.0 - feature_union)
            ).astype(np.uint8)
            self._session.paint_engine.set_layer_buffer(layer.layer_id, base_pixels)

            # Each semantic feature is a separate RGBA layer with its own alpha.
            for feature_name, feature_mask in result.feature_masks_uv.items():
                feature_layer_name = f"Photo2Skin {feature_name.replace('_', ' ').title()}"
                feature_layer = next(
                    (
                        item for item in doc.paint_layers
                        if item.name == feature_layer_name and item.uv_domain == target_domain
                    ),
                    None,
                )
                feature_layer = feature_layer or doc.add_paint_layer(
                    feature_layer_name, uv_domain=target_domain
                )
                feature_pixels = result_pixels.copy()
                feature_alpha = np.clip(feature_mask, 0.0, 1.0)
                feature_pixels[..., 3] = (
                    feature_alpha * result_pixels[..., 3].astype(np.float32)
                ).astype(np.uint8)
                self._session.paint_engine.set_layer_buffer(feature_layer.layer_id, feature_pixels)

            self.status_box.append(
                f"[完成] 域={target_domain.value}, 畸变矫正={result.quality.distortion_corrected}, "
                f"对齐={result.quality.warp_mode}, 覆盖率={result.quality.coverage_ratio:.2%}, "
                f"平均亮度={result.quality.mean_luminance}, 接缝={len(seams)}"
            )
        else:
            self.status_box.append(
                f"[任务] 已生成 Photo2Skin 项目 ({self._session.state.project_id}, "
                f"{resolution.value}px)。"
            )
        self.refresh_from_session()

    def _on_accept_to_creator(self) -> None:
        self.open_in_creator_requested.emit()

    def export_composited_texture(
        self, output_path: str | Path, domain: SkinUVDomain | None = None
    ) -> Path:
        """Export the composited RGBA UV texture for the target domain to PNG or TGA."""
        target = domain or SkinUVDomain(str(self.domain_combo.currentData() or "head"))
        out = Path(output_path)
        if not out.suffix:
            out = out.with_suffix(".png")
        out.parent.mkdir(parents=True, exist_ok=True)
        img = self._session.get_preview_texture(target).convert("RGBA")
        fmt = "TGA" if out.suffix.lower() == ".tga" else "PNG"
        img.save(out, format=fmt)
        return out

    def export_composited_all(
        self, output_dir: str | Path, fmt: str = "PNG"
    ) -> dict[SkinUVDomain, Path]:
        """Export all 3 composited SL skin domains (head/upper/lower) to `output_dir`."""
        out_root = Path(output_dir)
        out_root.mkdir(parents=True, exist_ok=True)
        ext = "tga" if fmt.strip().upper() == "TGA" else "png"
        paths: dict[SkinUVDomain, Path] = {}
        for dom in (SkinUVDomain.HEAD, SkinUVDomain.UPPER_BODY, SkinUVDomain.LOWER_BODY):
            paths[dom] = self.export_composited_texture(out_root / f"sl_{dom.value}.{ext}", dom)
        return paths

    def _on_export_texture(self) -> None:
        dom_str = str(self.domain_combo.currentData() or "head")
        out_path, selected_filter = QFileDialog.getSaveFileName(
            self,
            "导出合成 UV 皮肤贴图",
            f"sl_{dom_str}.png",
            "PNG Texture (*.png);;TGA Texture (*.tga)",
        )
        if not out_path:
            return
        if "TGA" in selected_filter and not out_path.lower().endswith(".tga"):
            out_path = str(Path(out_path).with_suffix(".tga"))
        saved = self.export_composited_texture(out_path)
        self.status_box.append(f"[导出成功] 已导出合成贴图: {saved}")

    def _on_export_all_textures(self) -> None:
        out_dir = QFileDialog.getExistingDirectory(self, "选择全部三域贴图导出目录")
        if not out_dir:
            return
        paths = self.export_composited_all(out_dir)
        summary = ", ".join(p.name for p in paths.values())
        self.status_box.append(f"[导出成功] 已导出三域合成贴图至 {out_dir}: {summary}")

    def refresh_from_session(self) -> None:
        for lbl, domain in (
            (self.head_preview, SkinUVDomain.HEAD),
            (self.upper_preview, SkinUVDomain.UPPER_BODY),
            (self.lower_preview, SkinUVDomain.LOWER_BODY),
        ):
            pix = pil_to_pixmap(self._session.get_preview_texture(domain)).scaled(
                124,
                124,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            lbl.setPixmap(pix)
        self.viewport.set_texture_image(self._session.get_preview_texture(SkinUVDomain.HEAD))
        self.viewport.set_domain_textures(
            {
                d.value: self._session.get_preview_texture(d)
                for d in (SkinUVDomain.HEAD, SkinUVDomain.UPPER_BODY, SkinUVDomain.LOWER_BODY)
            }
        )
