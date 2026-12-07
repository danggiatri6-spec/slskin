"""Photo2Skin workspace: multi-photo import, landmark/skin parsing, UV projection, and handoff."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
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
from slskin_core.photo2skin.photo2skin_pipeline import Photo2SkinPipeline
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
        self.import_base_btn = QPushButton("导入当前域 SL 底图")
        self.import_base_btn.clicked.connect(self._import_base_texture)
        self.import_photo_btn.clicked.connect(self._import_photo_dialog)
        self.clear_photos_btn.clicked.connect(self._clear_photos)
        photo_row.addWidget(self.import_photo_btn)
        photo_row.addWidget(self.clear_photos_btn)
        photo_row.addWidget(self.import_base_btn)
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
        self.prepare_btn = self.convert_btn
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
            "[就绪] 导入整张人脸照片，保留连续的额头、眼睛、鼻子、嘴唇和脸颊纹理。\n"
            "如需导入现成的 Head / Upper / Lower 皮肤 Texture，"
            "请切换到顶部「2. Creator」标签页。"
        )
        left_layout.addWidget(self.status_box, stretch=1)

        right = QWidget(self)
        right_layout = QVBoxLayout(right)
        right_layout.addWidget(QLabel("<b>3D 预览区域</b>"))
        self.viewport = Viewport3D(self)
        self.mesh_status_label = QLabel()
        self.mesh_status_label.setWordWrap(True)
        right_layout.addWidget(self.mesh_status_label)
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

    def _import_base_texture(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "导入 SL 皮肤底图",
            "",
            "Texture images (*.png *.tga *.jpg *.jpeg)",
        )
        if not path:
            return
        try:
            domain = SkinUVDomain(str(self.domain_combo.currentData() or "head"))
            with Image.open(path) as source:
                image = source.convert("RGBA").resize(
                    (self._session.paint_engine.width, self._session.paint_engine.height),
                    Image.Resampling.LANCZOS,
                )
            self._session.set_base_texture(domain, image)
            self.refresh_from_session()
            self.status_box.append(
                f"[底图已导入] {Path(path).name} → {domain.value} "
                f"({image.width}×{image.height})"
            )
        except (OSError, ValueError) as exc:
            self.status_box.append(f"[底图导入失败] {exc}")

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
            if target_domain != SkinUVDomain.HEAD:
                self.status_box.append(
                    "[MVP范围] 当前照片自动投射仅支持 Head 正面照。"
                    "Upper/Lower 可导入已有 SL 底图并导出，身体照片投射尚未完成 UV 校准。"
                )
                return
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
            if any(item[0].view_angle != PhotoViewAngle.FRONT for item in domain_photos):
                self.status_box.append(
                    "[MVP范围] 当前仅支持 Head 正面照；请将照片视角设为 front 后重新导入。"
                )
                return
            detector_pipeline = self._session.photo2skin_pipeline
            calibration = (
                self._session.head_mesh_calibration_profile
                if target_domain == SkinUVDomain.HEAD
                else None
            )
            uses_official_sl_uv = (
                mesh.profile.source_format == "llm"
                and mesh.profile.name.startswith("sl_native_")
            )
            requires_mesh_calibration = (
                target_domain == SkinUVDomain.HEAD
                and not mesh.profile.is_procedural_proxy
                and not uses_official_sl_uv
            )
            if requires_mesh_calibration and calibration is None:
                self.status_box.append(
                    "[缺少网格校准] 当前 Head 是导入网格，不能套用经典 SL UV 模板。"
                    "请先在 Creator → 头部锚点校准中完成该网格的六个核心锚点。"
                )
                return
            if calibration is not None:
                required_anchors = {
                    "eye_center_left", "eye_center_right", "nose_tip",
                    "mouth_corner_left", "mouth_corner_right", "chin",
                }
                missing = sorted(required_anchors - set(calibration.anchor_faces))
                if missing:
                    self.status_box.append("[校准未完成] 缺少核心锚点：" + "、".join(missing))
                    return
            try:
                pipeline = Photo2SkinPipeline(
                    face_detector=detector_pipeline.face_detector,
                    landmark_detector=detector_pipeline.landmark_detector,
                    head_mesh=mesh if (calibration is not None or uses_official_sl_uv) else None,
                    mesh_calibration=calibration,
                )
                result = pipeline.run(
                    domain_photos,
                    base_img,
                    target_size=res_int,
                    seams=seams,
                )
            except ValueError as exc:
                self.status_box.append(f"[校准错误] {exc}")
                return
            if not result.quality.passed:
                reason = result.quality.rejection_reason or "照片质量或人脸检测未通过"
                self.status_box.append(
                    f"[未生成贴图] {reason}；请使用清晰、正面、无遮挡的人脸照片后重试。"
                )
                self._session.last_photo2skin_result = result
                self.refresh_from_session()
                return
            self._session.last_photo2skin_result = result
            doc = self._session.texture_doc

            # One continuous photograph layer: keep the complete warped face together.
            # Do not subtract eye/nose/lip masks or stack feathered feature cut-outs.
            legacy_names = {
                "Photo2Skin Left Eye",
                "Photo2Skin Right Eye",
                "Photo2Skin Eyebrows",
                "Photo2Skin Nose",
                "Photo2Skin Lips",
            }
            for old_layer in list(doc.paint_layers):
                if old_layer.uv_domain == target_domain and old_layer.name in legacy_names:
                    doc.remove_paint_layer(old_layer.layer_id)
                    self._session.paint_engine.remove_layer_buffer(old_layer.layer_id)

            layer = next(
                (
                    lyr for lyr in doc.paint_layers
                    if lyr.name == "Photo2Skin Result" and lyr.uv_domain == target_domain
                ),
                None,
            )
            layer = layer or doc.add_paint_layer("Photo2Skin Result", uv_domain=target_domain)
            result_pixels = np.array(result.texture_rgba.convert("RGBA"), dtype=np.uint8)
            confidence = np.clip(result.confidence_mask, 0.0, 1.0)
            result_pixels[..., 3] = np.clip(confidence * 255.0, 0, 255).astype(np.uint8)
            self._session.paint_engine.set_layer_buffer(layer.layer_id, result_pixels)

            self.status_box.append(
                f"[完成] 连续整脸投射；域={target_domain.value}, "
                f"畸变矫正={result.quality.distortion_corrected}, "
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
        mesh = self._session.active_mesh
        if mesh.profile.is_procedural_proxy:
            self.mesh_status_label.setText(
                "当前为简化代理模型：不代表 Second Life 原生 UV，"
                "不能用于照片贴合和最终视觉验收。请切换/导入官方 SL 原生网格。"
            )
        else:
            self.mesh_status_label.setText(
                f"当前为导入网格：{mesh.profile.name}；三域贴图按原生面片范围预览。"
            )
        self.viewport.set_mesh_geometry(
            mesh.positions,
            mesh.normals,
            mesh.uvs,
            mesh.faces,
            domain_face_ranges=mesh.domain_face_ranges,
        )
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
