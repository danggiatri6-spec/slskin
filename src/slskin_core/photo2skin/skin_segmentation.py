"""Skin probability segmentation excluding hair, eyes, lips, and background."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from slskin_core.photo2skin.face_detector import FaceDetectionResult
from slskin_core.photo2skin.landmark_detector import FacialLandmarks


def segment_skin_region(
    image: Image.Image,
    face: FaceDetectionResult,
    landmarks: FacialLandmarks | None = None,
) -> np.ndarray:
    """Extract float32 [0, 1] valid skin confidence mask, excluding non-skin features."""
    rgb = np.array(image.convert("RGB"), dtype=np.float32)
    h, w = rgb.shape[:2]
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]

    # YCbCr skin chrominance bounds
    cb = 128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b
    skin_bool = (cb >= 77.0) & (cb <= 132.0) & (cr >= 133.0) & (cr <= 178.0) & (r > 65.0) & (r > b)
    mask = skin_bool.astype(np.float32)

    # Restrict to face bbox with soft margin
    x0, y0, x1, y1 = face.bbox_norm
    bx0, by0 = max(0, int(x0 * w)), max(0, int(y0 * h))
    bx1, by1 = min(w, int(x1 * w)), min(h, int(y1 * h))
    bbox_mask = np.zeros((h, w), dtype=np.float32)
    bbox_mask[by0:by1, bx0:bx1] = 1.0
    mask = mask * bbox_mask

    # Exclude eyes and mouth regions around landmarks
    if landmarks is not None:
        excl = Image.new("L", (w, h), 255)
        draw = ImageDraw.Draw(excl)
        eye_r = max(4, int(0.045 * w))
        for ex, ey in (landmarks.left_eye, landmarks.right_eye):
            px, py = int(ex * w), int(ey * h)
            draw.ellipse([px - eye_r, py - eye_r // 2, px + eye_r, py + eye_r // 2], fill=0)
        mx0, my0 = int(landmarks.mouth_left[0] * w), int(landmarks.mouth_left[1] * h)
        mx1, my1 = int(landmarks.mouth_right[0] * w), int(landmarks.mouth_right[1] * h)
        pad_y = max(4, int(0.025 * h))
        draw.ellipse(
            [min(mx0, mx1), min(my0, my1) - pad_y, max(mx0, mx1), max(my0, my1) + pad_y], fill=0
        )
        mask = mask * (np.array(excl, dtype=np.float32) / 255.0)

    # Smooth edges
    soft = Image.fromarray(np.clip(mask * 255.0, 0, 255).astype(np.uint8), mode="L").filter(
        ImageFilter.GaussianBlur(radius=2.0)
    )
    return np.array(soft, dtype=np.float32) / 255.0
