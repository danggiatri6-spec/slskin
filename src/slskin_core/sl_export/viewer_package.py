"""Independent Second Life Viewer / Beta Grid upload-ready package builder."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image
from pydantic import BaseModel, Field

from slskin_core.assets import SkinUVDomain
from slskin_core.mesh.mesh_model import SLMeshData
from slskin_core.sl_export.dae_exporter import export_bento_dae
from slskin_core.sl_export.dae_validator import DAEValidationReport
from slskin_core.sl_export.export_profile import TextureExportProfile
from slskin_core.sl_export.texture_exporter import export_sl_texture


class ViewerPackageManifest(BaseModel):
    """Manifest for an independent SL Viewer / Aditi upload test bundle."""

    package_dir: str
    mesh_name: str
    is_procedural_proxy: bool
    dae_file: str
    dae_report: DAEValidationReport
    texture_files: list[str] = Field(default_factory=list)
    sl_viewer_import_verified: bool = False
    notes: str = (
        "Local COLLADA 1.4.1 + PNG/TGA self-check complete. "
        "Manual upload in Second Life Viewer / Aditi grid is required to verify live rendering."
    )


def export_viewer_upload_package(
    mesh: SLMeshData,
    textures: dict[SkinUVDomain, Image.Image],
    output_dir: str | Path,
    *,
    package_name: str = "sl_viewer_bundle",
    texture_resolution: int = 1024,
) -> ViewerPackageManifest:
    """Export an independent DAE + PNG/TGA + Manifest bundle ready for SL Viewer upload."""
    bundle_dir = Path(output_dir) / package_name
    bundle_dir.mkdir(parents=True, exist_ok=True)

    dae_path, dae_report = export_bento_dae(mesh, bundle_dir / f"{mesh.profile.name}.dae")
    tex_files: list[str] = []

    for domain, img in textures.items():
        for fmt in ("PNG", "TGA"):
            prof = TextureExportProfile(
                texture_region=domain.value,
                resolution=texture_resolution,
                format=fmt,
                color_mode="RGBA",
                padding_px=8,
            )
            out_tex, _ = export_sl_texture(
                img,
                bundle_dir,
                prof,
                mesh_profile_id=mesh.profile.profile_id,
            )
            tex_files.append(out_tex.name)

    manifest = ViewerPackageManifest(
        package_dir=str(bundle_dir),
        mesh_name=mesh.profile.name,
        is_procedural_proxy=mesh.profile.is_procedural_proxy,
        dae_file=dae_path.name,
        dae_report=dae_report,
        texture_files=tex_files,
        sl_viewer_import_verified=False,
    )
    (bundle_dir / "export_manifest.json").write_text(
        json.dumps(manifest.model_dump(), indent=2), encoding="utf-8"
    )
    return manifest
