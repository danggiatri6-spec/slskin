"""Uncompressed 24-bit RGB / 32-bit RGBA TGA writer."""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
from PIL import Image


def write_tga(image: Image.Image, path: str | Path, *, color_mode: str = "RGBA") -> Path:
    """Write an uncompressed true-color TGA file (24-bit BGR or 32-bit BGRA)."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    mode = color_mode.upper()
    if mode not in ("RGB", "RGBA"):
        raise ValueError(f"Unsupported TGA color_mode: {color_mode}")

    img = image.convert(mode)
    w, h = img.size
    arr = np.array(img, dtype=np.uint8)
    bpp = 32 if mode == "RGBA" else 24
    # Top-left origin descriptor: bit 5 (0x20), plus 8 alpha bits for RGBA
    descriptor = 0x28 if mode == "RGBA" else 0x20

    header = struct.pack(
        "<BBBHHBHHHHBB",
        0,  # id_length
        0,  # color_map_type
        2,  # image_type: uncompressed true-color
        0,  # color_map_first_entry
        0,  # color_map_length
        0,  # color_map_entry_size
        0,  # x_origin
        0,  # y_origin
        w,
        h,
        bpp,
        descriptor,
    )
    if mode == "RGBA":
        bgra = arr[..., [2, 1, 0, 3]]
    else:
        bgra = arr[..., [2, 1, 0]]
    out.write_bytes(header + bgra.tobytes())
    return out
