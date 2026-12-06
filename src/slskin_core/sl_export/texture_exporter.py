"""Single-region and batch SL skin texture exporter with Edge Bleed and manifest."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from slskin_core.mesh.mesh_importer import compute_file_sha256
from slskin_core.sl_export.edge_bleed import apply_uv_island_edge_bleed
from slskin_core.sl_export.export_profile import ExportManifest, TextureExportProfile
from slskin_core.sl_export.texture_validator import validate_exported_texture
from slskin_core.sl_export.tga_writer import write_tga


def export_sl_texture(
    image: Image.Image,
    output_dir: str | Path,
    profile: TextureExportProfile,
    *,
    project_id: str = "proj_default",
    mesh_profile_id: str = "mesh_default",
    source_revision: str = "rev_0",
    island_mask: np.ndarray | None = None,
) -> tuple[Path, ExportManifest]:
    """Export a single SL texture (PNG/TGA, 1024/2048) with UV Island Edge Bleed & manifest."""
    if profile.resolution not in (1024, 2048):
        raise ValueError(f"Unsupported SL resolution {profile.resolution}. Expected 1024 or 2048.")

    res = profile.resolution
    resized = image.convert("RGBA").resize((res, res), Image.Resampling.BILINEAR)
    if island_mask is not None:
        mask_img = Image.fromarray((island_mask.astype(np.uint8) * 255), mode="L").resize(
            (res, res), Image.Resampling.NEAREST
        )
        mask_arr = np.array(mask_img, dtype=np.uint8) > 127
    else:
        mask_arr = np.array(resized, dtype=np.uint8)[..., 3] > 0

    bled = apply_uv_island_edge_bleed(
        resized,
        mask_arr,
        padding_px=profile.padding_px,
        flatten_alpha=(profile.flatten_alpha or profile.color_mode.upper() == "RGB"),
    )

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ext = profile.format.lower()
    out_path = out_dir / f"{profile.filename_prefix}_{profile.texture_region}_{res}.{ext}"

    if ext == "png":
        final_img = bled.convert(profile.color_mode.upper())
        final_img.save(out_path, format="PNG")
    elif ext == "tga":
        write_tga(bled, out_path, color_mode=profile.color_mode.upper())
    else:
        raise ValueError(f"Unsupported export format: {profile.format}")

    qa = validate_exported_texture(out_path, res, profile.color_mode)
    if not qa.passed:
        raise ValueError(f"Exported texture failed post-export validation: {qa.model_dump()}")

    manifest = ExportManifest(
        project_id=project_id,
        mesh_profile_id=mesh_profile_id,
        texture_region=profile.texture_region,
        resolution=res,
        format=profile.format.upper(),
        color_mode=profile.color_mode.upper(),
        padding=profile.padding_px,
        sha256=compute_file_sha256(out_path),
        validation_results=qa.model_dump(),
        source_revision=source_revision,
        output_file=out_path.name,
    )
    manifest.save(out_dir / f"{profile.filename_prefix}_{profile.texture_region}_manifest.json")
    return out_path, manifest
