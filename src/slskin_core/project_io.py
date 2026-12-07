"""Project persistence: save & reload AppearanceState, TextureDocument, and RGBA PaintLayers."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

from slskin_core.assets import AppearanceState, SkinUVDomain
from slskin_core.creator import TextureDocument
from slskin_core.mask_engine import rasterize_selection, save_mask_png
from slskin_core.paint_engine import PaintEngine


class ProjectRecoveryError(RuntimeError):
    """Raised when both primary project.json and backup project.json.bak fail recovery."""


def save_project(
    project_dir: str | Path,
    state: AppearanceState,
    paint_engine: PaintEngine,
    base_textures: dict[SkinUVDomain, Image.Image] | None = None,
) -> Path:
    """Save project manifest, base UV textures, and all PaintLayer RGBA PNG buffers."""
    root = Path(project_dir)
    layers_dir = root / "layers"
    layers_dir.mkdir(parents=True, exist_ok=True)
    if base_textures:
        textures_dir = root / "base_textures"
        textures_dir.mkdir(parents=True, exist_ok=True)
        for domain, image in base_textures.items():
            if domain not in {
                SkinUVDomain.HEAD,
                SkinUVDomain.UPPER_BODY,
                SkinUVDomain.LOWER_BODY,
            }:
                continue
            image.convert("RGBA").save(textures_dir / f"{domain.value}.png")

    saved_state = state.model_copy(deep=True)
    if isinstance(saved_state.texture_doc, dict):
        saved_state.texture_doc = TextureDocument.model_validate(saved_state.texture_doc)

    if isinstance(saved_state.texture_doc, TextureDocument):
        for layer in saved_state.texture_doc.paint_layers:
            buf = paint_engine.get_layer_buffer(layer.layer_id)
            rel_path = f"layers/{layer.layer_id}.png"
            Image.fromarray(buf, mode="RGBA").save(root / rel_path)
            layer.raster_ref = rel_path
        if saved_state.texture_doc.active_selection is not None:
            sel = saved_state.texture_doc.active_selection
            mask_arr = rasterize_selection(sel, paint_engine.width, paint_engine.height)
            rel_mask = f"masks/{sel.mask_id}.png"
            save_mask_png(mask_arr, root / rel_mask)
            sel.raster_mask_ref = rel_mask

    manifest_path = root / "project.json"
    backup_path = root / "project.json.bak"
    tmp_path = root / "project.json.tmp"
    if manifest_path.exists():
        shutil.copy2(manifest_path, backup_path)
    tmp_path.write_text(saved_state.model_dump_json(indent=2), encoding="utf-8")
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
            img_path = root / layer.raster_ref
            if img_path.exists():
                rgba = np.array(Image.open(img_path).convert("RGBA"), dtype=np.uint8)
                engine.set_layer_buffer(layer.layer_id, rgba)
                continue
        engine.ensure_layer_buffer(layer.layer_id)

    return state, engine
