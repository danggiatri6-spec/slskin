"""Pre- and post-export SL texture validation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
from pydantic import BaseModel


class TextureValidationResult(BaseModel):
    file_exists: bool
    resolution_valid: bool
    size_matches: bool
    mode_valid: bool
    is_non_blank: bool
    passed: bool


def validate_exported_texture(
    file_path: str | Path,
    expected_resolution: int,
    expected_color_mode: str,
) -> TextureValidationResult:
    p = Path(file_path)
    if not p.exists():
        return TextureValidationResult(
            file_exists=False,
            resolution_valid=False,
            size_matches=False,
            mode_valid=False,
            is_non_blank=False,
            passed=False,
        )
    img = Image.open(p)
    res_ok = expected_resolution in (1024, 2048)
    size_ok = img.size == (expected_resolution, expected_resolution)
    mode_ok = img.mode == expected_color_mode.upper() or (
        expected_color_mode.upper() == "RGB" and img.mode in ("RGB", "RGBA")
    )
    arr = np.array(img.convert("RGB"), dtype=np.float32)
    non_blank = float(np.std(arr)) > 0.5
    return TextureValidationResult(
        file_exists=True,
        resolution_valid=res_ok,
        size_matches=size_ok,
        mode_valid=mode_ok,
        is_non_blank=non_blank,
        passed=(res_ok and size_ok and mode_ok and non_blank),
    )
