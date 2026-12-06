"""Skin probability segmentation excluding hair, eyes, lips, and background."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter

from slskin_core.photo2skin.face_detector import FaceDetectionResult
from slskin_core.photo2skin.landmark_detector import FacialLandmarks


def _ellipse_norm_dist(
    xx: np.ndarray, yy: np.ndarray, cx: float, cy: float, rx: float, ry: float
) -> np.ndarray:
    """Compute normalized elliptical radial distance."""
    safe_rx = max(rx, 1.0)
    safe_ry = max(ry, 1.0)
    return np.sqrt(((xx - cx) / safe_rx) ** 2 + ((yy - cy) / safe_ry) ** 2)


def segment_skin_region(
    image: Image.Image,
    face: FaceDetectionResult,
    landmarks: FacialLandmarks | None = None,
) -> np.ndarray:
    """Extract float32 [0, 1] tight facial-feature mask (eyes, brows, nose, lips + T-zone)."""
    rgb = np.array(image.convert("RGB"), dtype=np.float32)
    h, w = rgb.shape[:2]
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]

    # YCbCr skin chrominance bounds (used only on outer perimeter to exclude hair/background)
    cb = 128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b
    skin_bool = (cb >= 77.0) & (cb <= 135.0) & (cr >= 131.0) & (cr <= 180.0) & (r > 55.0) & (r > b)
    skin_prob = skin_bool.astype(np.float32)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    if landmarks is not None:
        le_x, le_y = landmarks.left_eye[0] * w, landmarks.left_eye[1] * h
        re_x, re_y = landmarks.right_eye[0] * w, landmarks.right_eye[1] * h
        nx, ny = landmarks.nose_tip[0] * w, landmarks.nose_tip[1] * h
        mx = 0.5 * (landmarks.mouth_left[0] + landmarks.mouth_right[0]) * w
        my = 0.5 * (landmarks.mouth_left[1] + landmarks.mouth_right[1]) * h
        cx = 0.5 * (le_x + re_x)
        eye_y = 0.5 * (le_y + re_y)
        ed = max(abs(re_x - le_x), 0.10 * w)
        chin_y = landmarks.chin[1] * h
        fh = max(chin_y - eye_y, 0.16 * h)

        d_le = _ellipse_norm_dist(xx, yy, le_x, le_y - 0.08 * fh, 0.34 * ed, 0.22 * fh)
        d_re = _ellipse_norm_dist(xx, yy, re_x, re_y - 0.08 * fh, 0.34 * ed, 0.22 * fh)
        d_nose = _ellipse_norm_dist(xx, yy, nx, 0.35 * eye_y + 0.65 * ny, 0.27 * ed, 0.30 * fh)
        d_mouth = _ellipse_norm_dist(xx, yy, mx, my, 0.36 * ed, 0.17 * fh)
        min_d = np.minimum.reduce([d_le, d_re, d_nose, d_mouth])

        feature_mask = np.clip(1.0 - np.maximum(0.0, min_d - 0.85) / 0.25, 0.0, 1.0)
        d_bridge = _ellipse_norm_dist(
            xx, yy, cx, 0.48 * eye_y + 0.52 * my, 0.40 * ed, 0.34 * fh
        )
        bridge_mask = 0.65 * np.clip(1.0 - np.maximum(0.0, d_bridge - 0.60) / 0.40, 0.0, 1.0)
        roi_mask = np.maximum(feature_mask, bridge_mask)
        core_mask = (min_d <= 0.85).astype(np.float32)
    else:
        x0, y0, x1, y1 = face.bbox_norm
        bx0, by0, bx1, by1 = x0 * w, y0 * h, x1 * w, y1 * h
        ed = max(0.25 * (bx1 - bx0), 0.10 * w)
        d_oval = _ellipse_norm_dist(
            xx, yy, 0.5 * (bx0 + bx1), 0.5 * (by0 + by1), 0.32 * (bx1 - bx0), 0.36 * (by1 - by0)
        )
        roi_mask = np.clip(1.0 - np.maximum(0.0, d_oval - 0.70) / 0.30, 0.0, 1.0)
        core_mask = (d_oval <= 0.75).astype(np.float32)

    combined = roi_mask * np.where(core_mask > 0.5, 1.0, skin_prob)
    blur_radius = max(5.0, 0.18 * ed)
    soft = Image.fromarray(np.clip(combined * 255.0, 0, 255).astype(np.uint8), mode="L").filter(
        ImageFilter.GaussianBlur(radius=blur_radius)
    )
    return np.array(soft, dtype=np.float32) / 255.0
