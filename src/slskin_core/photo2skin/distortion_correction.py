"""Portrait lens barrel, roll tilt, and perspective distortion correction."""

from __future__ import annotations

import math

import numpy as np
from PIL import Image
from pydantic import BaseModel

from slskin_core.photo2skin.face_detector import FaceDetectionResult
from slskin_core.photo2skin.landmark_detector import FacialLandmarks


class DistortionCorrectionReport(BaseModel):
    """Summary of geometric distortion correction applied to a face photo."""

    applied: bool = True
    radial_k1: float = 0.0
    roll_deg: float = 0.0
    yaw_shear: float = 0.0


def _bilinear_sample_rgba(
    arr: np.ndarray, sx: np.ndarray, sy: np.ndarray
) -> np.ndarray:
    """Vectorized bilinear sample of an (H, W, C) float32/uint8 array at (sx, sy)."""
    h, w = arr.shape[:2]
    src = arr.astype(np.float32, copy=False)
    x_clamped = np.clip(sx, 0.0, max(float(w - 1), 0.0))
    y_clamped = np.clip(sy, 0.0, max(float(h - 1), 0.0))

    x0 = np.floor(x_clamped).astype(np.int32)
    y0 = np.floor(y_clamped).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)

    fx = (x_clamped - x0)[..., None]
    fy = (y_clamped - y0)[..., None]

    c00 = src[y0, x0]
    c10 = src[y0, x1]
    c01 = src[y1, x0]
    c11 = src[y1, x1]

    top = c00 * (1.0 - fx) + c10 * fx
    bot = c01 * (1.0 - fx) + c11 * fx
    return top * (1.0 - fy) + bot * fy


def _transform_point_to_rectified(
    pt_norm: tuple[float, float],
    w: int,
    h: int,
    cx: float,
    cy: float,
    r_norm: float,
    cos_t: float,
    sin_t: float,
    k1: float,
    k2: float,
    yaw_shear: float,
) -> tuple[float, float]:
    """Invert pixel map: transform source normalized point into rectified normalized coords."""
    sdx = pt_norm[0] * w - cx
    sdy = pt_norm[1] * h - cy

    # Rotate by -theta to undo roll
    dx_r = sdx * cos_t + sdy * sin_t
    dy_r = -sdx * sin_t + sdy * cos_t

    # Invert Brown-Conrady radial distortion: r_d = r_u * (1 + k1 * r_u^2 + k2 * r_u^4)
    r_d = math.hypot(dx_r, dy_r) / r_norm
    if r_d > 1e-8:
        r_u = r_d
        for _ in range(6):
            r2 = r_u * r_u
            r4 = r2 * r2
            f_val = r_u * (1.0 + k1 * r2 + k2 * r4) - r_d
            df_val = max(1.0 + 3.0 * k1 * r2 + 5.0 * k2 * r4, 0.2)
            r_u = max(0.0, r_u - f_val / df_val)
        inv_scale = r_u / r_d
    else:
        inv_scale = 1.0

    dx_u = dx_r * inv_scale
    dy = dy_r * inv_scale

    # Invert yaw compression: dx_u = dx / (1 + a * dx) -> dx = dx_u / (1 - a * dx_u)
    a_yaw = yaw_shear / r_norm
    denom = max(1.0 - a_yaw * dx_u, 0.5)
    dx = dx_u / denom

    out_x = float(np.clip((cx + dx) / max(w, 1), 0.0, 1.0))
    out_y = float(np.clip((cy + dy) / max(h, 1), 0.0, 1.0))
    return (out_x, out_y)


def correct_face_photo_distortion(
    image: Image.Image,
    face: FaceDetectionResult,
    landmarks: FacialLandmarks,
    *,
    radial_k1: float | None = None,
) -> tuple[Image.Image, FaceDetectionResult, FacialLandmarks, DistortionCorrectionReport]:
    """Correct selfie barrel lens distortion, roll tilt, and mild yaw perspective."""
    rgba = image.convert("RGBA")
    arr = np.array(rgba, dtype=np.float32)
    h, w = arr.shape[:2]

    bx0, by0, bx1, by1 = face.bbox_norm
    bw = max(bx1 - bx0, 0.05)
    bh = max(by1 - by0, 0.05)

    le_x, le_y = landmarks.left_eye
    re_x, re_y = landmarks.right_eye
    nx, ny = landmarks.nose_tip

    eye_mid_x = 0.5 * (le_x + re_x)
    eye_mid_y = 0.5 * (le_y + re_y)
    cx = 0.5 * (eye_mid_x + nx) * w
    cy = 0.5 * (eye_mid_y + ny) * h
    r_norm = max(0.5 * math.hypot(bw * w, bh * h), 0.15 * min(w, h))

    # Roll angle aligning eye line horizontally, clamped to [-35, +35] degrees
    raw_theta = math.atan2((re_y - le_y) * h, max((re_x - le_x) * w, 1e-3))
    max_rad = math.radians(35.0)
    theta = float(np.clip(raw_theta, -max_rad, max_rad))
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)

    # Gentle selfie barrel lens undistortion
    k1 = (
        float(radial_k1)
        if radial_k1 is not None
        else -float(np.clip(0.05 + 0.12 * max(0.0, bw - 0.25), 0.05, 0.14))
    )
    k2 = 0.15 * abs(k1)

    # Mild horizontal yaw perspective balance from nose offset relative to eye midpoint
    eye_dist = max(math.hypot(re_x - le_x, re_y - le_y), 0.05)
    yaw_shear = float(np.clip((nx - eye_mid_x) / eye_dist, -0.10, 0.10)) * 0.35

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dx = xx - cx
    dy = yy - cy

    # Destination -> Source inverse mapping
    yaw_factor = np.maximum(1.0 + (yaw_shear / r_norm) * dx, 0.5)
    dx_u = dx / yaw_factor

    r_u2 = (dx_u * dx_u + dy * dy) / (r_norm * r_norm)
    scale = 1.0 + k1 * r_u2 + k2 * (r_u2 * r_u2)
    dx_r = dx_u * scale
    dy_r = dy * scale

    sdx = dx_r * cos_t - dy_r * sin_t
    sdy = dx_r * sin_t + dy_r * cos_t

    sampled = _bilinear_sample_rgba(arr, cx + sdx, cy + sdy)
    rect_img = Image.fromarray(np.clip(sampled, 0, 255).astype(np.uint8), mode="RGBA")

    def _fwd(pt: tuple[float, float]) -> tuple[float, float]:
        return _transform_point_to_rectified(
            pt, w, h, cx, cy, r_norm, cos_t, sin_t, k1, k2, yaw_shear
        )

    rect_landmarks = FacialLandmarks(
        left_eye=_fwd(landmarks.left_eye),
        right_eye=_fwd(landmarks.right_eye),
        nose_tip=_fwd(landmarks.nose_tip),
        mouth_left=_fwd(landmarks.mouth_left),
        mouth_right=_fwd(landmarks.mouth_right),
        chin=_fwd(landmarks.chin),
        backend_name=f"{landmarks.backend_name}+rectified",
        feature_contours={
            name: [_fwd(point) for point in contour]
            for name, contour in landmarks.feature_contours.items()
        },
    )

    corners = [_fwd((bx0, by0)), _fwd((bx1, by0)), _fwd((bx0, by1)), _fwd((bx1, by1))]
    xs = [c[0] for c in corners]
    ys = [c[1] for c in corners]
    rect_face = face.model_copy(
        update={"bbox_norm": (min(xs), min(ys), max(xs), max(ys))}
    )

    report = DistortionCorrectionReport(
        applied=True,
        radial_k1=round(k1, 5),
        roll_deg=round(math.degrees(theta), 3),
        yaw_shear=round(yaw_shear, 5),
    )
    return rect_img, rect_face, rect_landmarks, report
