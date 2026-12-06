"""Photo input loader preserving original photos and recording metadata."""

from __future__ import annotations

import hashlib
from enum import Enum
from pathlib import Path

from PIL import Image
from pydantic import BaseModel


class PhotoViewAngle(str, Enum):
    FRONT = "front"
    LEFT = "left"
    RIGHT = "right"
    BODY_FRONT = "body_front"
    BODY_BACK = "body_back"


class PhotoInput(BaseModel):
    """Immutable metadata record for an imported user photo."""

    source_path: str
    view_angle: PhotoViewAngle = PhotoViewAngle.FRONT
    target_domain: str = "head"  # head | upper_body | lower_body
    width: int
    height: int
    color_space: str
    format: str
    sha256: str


def load_photo_input(
    path: str | Path,
    *,
    view_angle: PhotoViewAngle = PhotoViewAngle.FRONT,
    target_domain: str = "head",
) -> tuple[PhotoInput, Image.Image]:
    """Load JPG/JPEG/PNG photo non-destructively and extract metadata."""
    file_path = Path(path)
    ext = file_path.suffix.lower()
    if ext not in (".jpg", ".jpeg", ".png"):
        raise ValueError(f"Unsupported photo format '{ext}'. Expected JPG, JPEG, or PNG.")

    raw_bytes = file_path.read_bytes()
    sha = hashlib.sha256(raw_bytes).hexdigest()
    img = Image.open(file_path)
    orig_mode = img.mode
    rgba = img.convert("RGBA")

    meta = PhotoInput(
        source_path=str(file_path),
        view_angle=view_angle,
        target_domain=target_domain,
        width=rgba.width,
        height=rgba.height,
        color_space=orig_mode,
        format=ext.lstrip(".").upper(),
        sha256=sha,
    )
    return meta, rgba
