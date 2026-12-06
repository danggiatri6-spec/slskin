"""Project persistence: save & reload AppearanceState, TextureDocument, and RGBA PaintLayers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from slskin_core.assets import AppearanceState
from slskin_core.creator import TextureDocument
from slskin_core.mask_engine import rasterize_selection, save_mask_png
from slskin_core.paint_engine import PaintEngine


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
    manifest_path.write_text(saved_state.model_dump_json(indent=2), encoding="utf-8")
    return manifest_path


def load_project(project_dir: str | Path) -> tuple[AppearanceState, PaintEngine]:
    """Load `project.json` and restore all PaintLayer RGBA pixel buffers into a PaintEngine."""
    root = Path(project_dir)
    manifest_path = root / "project.json"
    state = AppearanceState.model_validate_json(manifest_path.read_text(encoding="utf-8"))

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
