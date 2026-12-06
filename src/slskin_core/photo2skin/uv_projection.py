"""Photo-to-UV projection calibrated to the Robin Wood SL Head UV layout."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from slskin_core.photo2skin.landmark_detector import FacialLandmarks
from slskin_core.photo2skin.photo_alignment import (
    AlignmentPointPair,
    warp_photo_to_uv_landmarks,
)
from slskin_core.photo2skin.photo_parser import PhotoViewAngle


# Outer contour of the large front-face island in the supplied Robin Wood
# SL-Avatar-Head-1024 reference. Coordinates use top-left image origin and
# intentionally exclude the detached ear/neck islands below the face.
_ROBIN_WOOD_FRONT_FACE_POLYGON = (
    (0.018, 0.265), (0.045, 0.165), (0.165, 0.035), (0.315, 0.008),
    (0.685, 0.008), (0.835, 0.035), (0.955, 0.165), (0.982, 0.265),
    (0.982, 0.355), (0.950, 0.455), (0.825, 0.520), (0.690, 0.555),
    (0.585, 0.615), (0.415, 0.615), (0.310, 0.555), (0.175, 0.520),
    (0.050, 0.455), (0.018, 0.355),
)


def robin_wood_front_face_mask(target_size: int = 1024) -> np.ndarray:
    """Return an antialiased mask for the large front-face UV island only.

    The reference contains wireframe and colored island-edge guides. This mask
    describes the usable front-face island silhouette, not those guide pixels.
    Detached ears and neck remain untouched.
    """
    scale = 4
    size = target_size * scale
    points = [
        (round(x * (size - 1)), round(y * (size - 1)))
        for x, y in _ROBIN_WOOD_FRONT_FACE_POLYGON
    ]
    canvas = Image.new("L", (size, size), 0)
    ImageDraw.Draw(canvas).polygon(points, fill=255)
    mask = canvas.resize((target_size, target_size), Image.Resampling.LANCZOS)
    # Only soften the UV island silhouette by a few output pixels; never blur
    # internal eyes/nose/mouth because they are part of the same source photo.
    mask = mask.filter(ImageFilter.GaussianBlur(radius=max(0.6, target_size / 1024 * 0.8)))
    return np.asarray(mask, dtype=np.float32) / 255.0


def project_photo_to_uv(
    photo_rgba: Image.Image,
    skin_mask: np.ndarray,
    landmarks: FacialLandmarks,
    *,
    view_angle: PhotoViewAngle = PhotoViewAngle.FRONT,
    target_size: int = 1024,
    custom_pairs: list[AlignmentPointPair] | None = None,
) -> tuple[Image.Image, np.ndarray]:
    """Warp one continuous portrait into the calibrated front-face UV island."""
    warped_img, warped_mask = warp_photo_to_uv_landmarks(
        photo_rgba, skin_mask, landmarks, target_size=target_size, custom_pairs=custom_pairs
    )

    u_grid = np.linspace(0.0, 1.0, target_size, dtype=np.float32)[None, :]
    if view_angle == PhotoViewAngle.LEFT:
        angle_weight = np.exp(-((u_grid - 0.28) ** 2) / (2.0 * 0.18**2))
    elif view_angle == PhotoViewAngle.RIGHT:
        angle_weight = np.exp(-((u_grid - 0.72) ** 2) / (2.0 * 0.18**2))
    else:
        # A frontal photo must cover the full front-face island. The previous
        # Gaussian centered at U=.5 incorrectly faded both temples/cheeks.
        angle_weight = np.ones_like(u_grid)

    island_mask = robin_wood_front_face_mask(target_size)
    conf = np.clip(
        warped_mask * angle_weight * island_mask,
        0.0,
        1.0,
    ).astype(np.float32)
    return warped_img, conf
