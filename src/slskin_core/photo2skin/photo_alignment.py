"""Landmark-to-UV affine alignment (never naive full-rect stretch)."""

from __future__ import annotations

import numpy as np
from PIL import Image
from pydantic import BaseModel

from slskin_core.photo2skin.landmark_detector import FacialLandmarks


class AlignmentPointPair(BaseModel):
    """Correspondence between photo normalized coords and target UV coords."""

    photo_xy: tuple[float, float]
    uv: tuple[float, float]


def _solve_affine_2d(
    src_pts: np.ndarray, dst_pts: np.ndarray
) -> tuple[float, float, float, float, float, float]:
    """Solve least-squares 2D affine transform mapping dst (UV pixel) -> src (photo pixel)."""
    n = len(dst_pts)
    a_mat = np.zeros((2 * n, 6), dtype=np.float64)
    b_vec = np.zeros((2 * n,), dtype=np.float64)
    for i in range(n):
        dx, dy = dst_pts[i]
        sx, sy = src_pts[i]
        a_mat[2 * i] = [dx, dy, 1.0, 0.0, 0.0, 0.0]
        a_mat[2 * i + 1] = [0.0, 0.0, 0.0, dx, dy, 1.0]
        b_vec[2 * i] = sx
        b_vec[2 * i + 1] = sy
    params, _, _, _ = np.linalg.lstsq(a_mat, b_vec, rcond=None)
    return tuple(float(x) for x in params)  # type: ignore[return-value]


def warp_photo_to_uv_landmarks(
    photo_rgba: Image.Image,
    skin_mask: np.ndarray,
    landmarks: FacialLandmarks,
    target_size: int = 1024,
    custom_pairs: list[AlignmentPointPair] | None = None,
) -> tuple[Image.Image, np.ndarray]:
    """Warp photo & skin confidence mask into target UV space using facial landmark alignment."""
    pw, ph = photo_rgba.size
    if custom_pairs and len(custom_pairs) >= 3:
        src_pts = np.array([[p.photo_xy[0] * pw, p.photo_xy[1] * ph] for p in custom_pairs])
        dst_pts = np.array(
            [[p.uv[0] * target_size, (1.0 - p.uv[1]) * target_size] for p in custom_pairs]
        )
    else:
        src_pts = np.array(
            [
                [landmarks.left_eye[0] * pw, landmarks.left_eye[1] * ph],
                [landmarks.right_eye[0] * pw, landmarks.right_eye[1] * ph],
                [landmarks.nose_tip[0] * pw, landmarks.nose_tip[1] * ph],
                [landmarks.mouth_left[0] * pw, landmarks.mouth_left[1] * ph],
                [landmarks.mouth_right[0] * pw, landmarks.mouth_right[1] * ph],
                [landmarks.chin[0] * pw, landmarks.chin[1] * ph],
            ],
            dtype=np.float64,
        )
        # Fallback anchors are approximate only. A calibrated SL head UV profile
        # must supply custom_pairs for production-accurate placement.
        dst_pts = np.array(
            [
                [0.36 * target_size, 0.41 * target_size],
                [0.64 * target_size, 0.41 * target_size],
                [0.50 * target_size, 0.54 * target_size],
                [0.43 * target_size, 0.67 * target_size],
                [0.57 * target_size, 0.67 * target_size],
                [0.50 * target_size, 0.78 * target_size],
            ],
            dtype=np.float64,
        )

    coeffs = _solve_affine_2d(src_pts, dst_pts)
    warped_img = photo_rgba.transform(
        (target_size, target_size),
        Image.Transform.AFFINE,
        coeffs,
        resample=Image.Resampling.BILINEAR,
    )
    mask_img = Image.fromarray(np.clip(skin_mask * 255.0, 0, 255).astype(np.uint8), mode="L")
    warped_mask = mask_img.transform(
        (target_size, target_size),
        Image.Transform.AFFINE,
        coeffs,
        resample=Image.Resampling.BILINEAR,
    )
    return warped_img, np.array(warped_mask, dtype=np.float32) / 255.0
