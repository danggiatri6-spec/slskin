"""Project persistence: save & reload AppearanceState, TextureDocument, and RGBA PaintLayers."""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from uuid import uuid4

import numpy as np
from PIL import Image

from slskin_core.assets import AppearanceState
from slskin_core.creator import TextureDocument
from slskin_core.mask_engine import rasterize_selection, save_mask_png
from slskin_core.paint_engine import PaintEngine


class ProjectRecoveryError(RuntimeError):
    """Raised when project data cannot be safely recovered."""


def _resolve_project_resource(root: Path, relative_path: str) -> Path:
    """Resolve a manifest resource while preventing absolute paths and traversal."""
    candidate = (root / relative_path).resolve()
    resolved_root = root.resolve()
    if not candidate.is_relative_to(resolved_root):
        raise ProjectRecoveryError(
            f"项目资源路径超出项目目录，已拒绝加载：{relative_path}"
        )
    return candidate


def save_project(
    project_dir: str | Path,
    state: AppearanceState,
    paint_engine: PaintEngine,
) -> Path:
    """Save project manifest and all PaintLayer RGBA PNG buffers to `project_dir`."""
    root = Path(project_dir)
    layers_dir = root / "layers"
    layers_dir.mkdir(parents=True, exist_ok=True)

    saved_state = state.model_copy(deep=True)
    if isinstance(saved_state.texture_doc, dict):
        saved_state.texture_doc = TextureDocument.model_validate(saved_state.texture_doc)

    # Write each snapshot to generation-specific resource names. The previous
    # manifest therefore continues to reference untouched files until commit.
    generation = uuid4().hex
    if isinstance(saved_state.texture_doc, TextureDocument):
        for layer in saved_state.texture_doc.paint_layers:
            buf = paint_engine.get_layer_buffer(layer.layer_id)
            rel_path = f"layers/{layer.layer_id}.{generation}.png"
            resource_path = _resolve_project_resource(root, rel_path)
            resource_path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(buf, mode="RGBA").save(resource_path, format="PNG")
            layer.raster_ref = rel_path
        if saved_state.texture_doc.active_selection is not None:
            sel = saved_state.texture_doc.active_selection
            mask_arr = rasterize_selection(sel, paint_engine.width, paint_engine.height)
            rel_mask = f"masks/{sel.mask_id}.{generation}.png"
            mask_path = _resolve_project_resource(root, rel_mask)
            mask_path.parent.mkdir(parents=True, exist_ok=True)
            save_mask_png(mask_arr, mask_path)
            sel.raster_mask_ref = rel_mask

    manifest_path = root / "project.json"
    backup_path = root / "project.json.bak"
    tmp_path = root / "project.json.tmp"
    tmp_path.write_text(saved_state.model_dump_json(indent=2), encoding="utf-8")
    if manifest_path.exists():
        shutil.copy2(manifest_path, backup_path)
    os.replace(tmp_path, manifest_path)
    return manifest_path


def load_project(project_dir: str | Path) -> tuple[AppearanceState, PaintEngine]:
    """Load `project.json` (falling back to `project.json.bak` on crash corruption)."""
    root = Path(project_dir)
    manifest_path = root / "project.json"
    backup_path = root / "project.json.bak"
    stale_tmp = root / "project.json.tmp"
    if stale_tmp.exists():
        try:
            stale_tmp.unlink()
        except OSError:
            pass
    try:
        state = AppearanceState.model_validate_json(manifest_path.read_text(encoding="utf-8"))
    except Exception as primary_exc:
        if backup_path.exists():
            try:
                state = AppearanceState.model_validate_json(
                    backup_path.read_text(encoding="utf-8")
                )
            except Exception as backup_exc:
                raise ProjectRecoveryError(
                    "项目文件与备份均已损坏，无法恢复（已保留原始文件未覆盖）："
                    f"{backup_exc}"
                ) from backup_exc
        else:
            raise ProjectRecoveryError(
                f"项目文件损坏且无可用备份（已保留原始文件未覆盖）：{primary_exc}"
            ) from primary_exc

    if isinstance(state.texture_doc, dict):
        state.texture_doc = TextureDocument.model_validate(state.texture_doc)
    elif state.texture_doc is None:
        state.texture_doc = TextureDocument()

    res = int(state.texture_doc.resolution.value)
    engine = PaintEngine(width=res, height=res)

    for layer in state.texture_doc.paint_layers:
        if layer.raster_ref:
            img_path = _resolve_project_resource(root, layer.raster_ref)
            if not img_path.is_file():
                raise ProjectRecoveryError(
                    f"项目图层资源缺失：{layer.raster_ref}（为避免静默丢失绘画内容，已停止加载）"
                )
            try:
                with Image.open(img_path) as image:
                    rgba = np.array(image.convert("RGBA"), dtype=np.uint8)
            except (OSError, ValueError) as exc:
                raise ProjectRecoveryError(
                    f"项目图层资源损坏：{layer.raster_ref}: {exc}"
                ) from exc
            # Paint layers may legitimately be stored at a lower resolution than
            # the document (for example, a 512px working layer in a 1024px
            # document). PaintEngine.set_layer_buffer performs the established
            # bilinear up/down-sampling. Image.open + convert above still
            # validates that the resource is a readable image.
            engine.set_layer_buffer(layer.layer_id, rgba)
        else:
            engine.ensure_layer_buffer(layer.layer_id)

    selection = state.texture_doc.active_selection
    if selection is not None and selection.raster_mask_ref:
        mask_path = _resolve_project_resource(root, selection.raster_mask_ref)
        if not mask_path.is_file():
            raise ProjectRecoveryError(
                f"项目选区蒙版资源缺失：{selection.raster_mask_ref}"
            )
        try:
            with Image.open(mask_path) as image:
                if image.size != (engine.width, engine.height):
                    raise ProjectRecoveryError(
                        f"项目选区蒙版尺寸不匹配：{selection.raster_mask_ref}"
                    )
                image.verify()
        except (OSError, ValueError) as exc:
            raise ProjectRecoveryError(
                f"项目选区蒙版损坏：{selection.raster_mask_ref}: {exc}"
            ) from exc

    return state, engine
