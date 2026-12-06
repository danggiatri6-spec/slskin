"""Export profile and manifest models for SL texture production."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


class TextureExportProfile(BaseModel):
    texture_region: str = "head"  # head | upper_body | lower_body
    resolution: int = 1024  # 1024 | 2048
    format: str = "PNG"  # PNG | TGA
    color_mode: str = "RGBA"  # RGB | RGBA
    padding_px: int = 16
    flatten_alpha: bool = False
    filename_prefix: str = "sl_skin"


class ExportManifest(BaseModel):
    project_id: str
    mesh_profile_id: str
    texture_region: str
    resolution: int
    format: str
    color_mode: str
    padding: int
    sha256: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    validation_results: dict[str, Any] = Field(default_factory=dict)
    source_revision: str = ""
    output_file: str = ""

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        return out
