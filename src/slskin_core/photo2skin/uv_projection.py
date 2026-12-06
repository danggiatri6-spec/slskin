"""Photo-to-UV projection using Mesh Profile & view-angle weighting."""

from __future__ import annotations

import numpy as np
from PIL import Image

from slskin_core.photo2skin.landmark_detector import FacialLandmarks
from slskin_core.photo2skin.photo_alignment import AlignmentPointPair, warp_photo_to_uv_landmarks
from slskin_core.photo2skin.photo_parser import PhotoViewAngle


def project_photo_to_uv(
    photo_rgba: Image.Image,
    skin_mask: np.ndarray,
    landmarks: FacialLandmarks,
    *,
    view_angle: PhotoViewAngle = PhotoViewAngle.FRONT,
    target_size: int = 1024,
    custom_pairs: list[AlignmentPointPair] | None = None,
) -> tuple[Image.Image, np.ndarray]:
    """Project aligned photo onto UV space with view-angle confidence weighting."""
    warped_img, warped_mask = warp_photo_to_uv_landmarks(
        photo_rgba, skin_mask, landmarks, target_size=target_size, custom_pairs=custom_pairs
    )
    # Apply view-angle spatial weight (front favors center u~0.5; left/right favor sides)
    u_grid = np.linspace(0.0, 1.0, target_size, dtype=np.float32)[None, :]
    if view_angle == PhotoViewAngle.FRONT:
        angle_weight = np.exp(-((u_grid - 0.5) ** 2) / (2.0 * 0.22**2))
    elif view_angle == PhotoViewAngle.LEFT:
        angle_weight = np.exp(-((u_grid - 0.28) ** 2) / (2.0 * 0.18**2))
    elif view_angle == PhotoViewAngle.RIGHT:
        angle_weight = np.exp(-((u_grid - 0.72) ** 2) / (2.0 * 0.18**2))
    else:
        angle_weight = np.ones_like(u_grid)

    conf = np.clip(warped_mask * angle_weight, 0.0, 1.0).astype(np.float32)
    return warped_img, conf
