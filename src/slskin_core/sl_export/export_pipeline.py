"""Batch export pipeline for Head, Upper Body, and Lower Body SL textures."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from slskin_core.sl_export.export_profile import ExportManifest, TextureExportProfile
from slskin_core.sl_export.texture_exporter import export_sl_texture


def export_sl_texture_bundle(
    textures: dict[str, Image.Image],
    output_dir: str | Path,
    *,
    resolution: int = 1024,
    fmt: str = "PNG",
    color_mode: str = "RGBA",
    padding_px: int = 16,
    project_id: str = "proj_default",
    mesh_profile_id: str = "mesh_default",
    source_revision: str = "rev_0",
) -> dict[str, tuple[Path, ExportManifest]]:
    results: dict[str, tuple[Path, ExportManifest]] = {}
    for region, img in textures.items():
        prof = TextureExportProfile(
            texture_region=region,
            resolution=resolution,
            format=fmt,
            color_mode=color_mode,
            padding_px=padding_px,
        )
        results[region] = export_sl_texture(
            img,
            output_dir,
            prof,
            project_id=project_id,
            mesh_profile_id=mesh_profile_id,
            source_revision=source_revision,
        )
    return results
