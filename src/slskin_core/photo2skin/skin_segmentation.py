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

    # Preserve the actual facial features in the projected texture. A skin-only
    # chroma mask removes eyes, eyebrows and lips, which creates transparent holes
    # exactly where the face details should be. Restore small landmark-centered
    # regions while keeping the rest of the mask restricted to the detected face.
    if landmarks is not None:
        feature = Image.new("L", (w, h), 0)
        draw = ImageDraw.Draw(feature)
        face_w = max(1.0, (x1 - x0) * w)
        face_h = max(1.0, (y1 - y0) * h)
        eye_rx = max(3, int(0.065 * face_w))
        eye_ry = max(3, int(0.045 * face_h))
        for ex, ey in (landmarks.left_eye, landmarks.right_eye):
            px, py = int(ex * w), int(ey * h)
            draw.ellipse((px - eye_rx, py - eye_ry, px + eye_rx, py + eye_ry), fill=255)

        mouth_points = (
            (int(landmarks.mouth_left[0] * w), int(landmarks.mouth_left[1] * h)),
            (int(landmarks.mouth_right[0] * w), int(landmarks.mouth_right[1] * h)),
        )
        mx0 = min(point[0] for point in mouth_points)
        mx1 = max(point[0] for point in mouth_points)
        my = int(sum(point[1] for point in mouth_points) / 2)
        mouth_pad_x = max(4, int(0.025 * face_w))
        mouth_pad_y = max(4, int(0.045 * face_h))
        draw.ellipse(
            (mx0 - mouth_pad_x, my - mouth_pad_y, mx1 + mouth_pad_x, my + mouth_pad_y),
            fill=255,
        )
        nx, ny = int(landmarks.nose_tip[0] * w), int(landmarks.nose_tip[1] * h)
        nose_r = max(3, int(0.035 * face_w))
        draw.ellipse((nx - nose_r, ny - nose_r, nx + nose_r, ny + nose_r), fill=255)
        feature_arr = np.array(feature, dtype=np.float32) / 255.0
        mask = np.maximum(mask, feature_arr) * bbox_mask

    # Smooth edges
    soft = Image.fromarray(np.clip(mask * 255.0, 0, 255).astype(np.uint8), mode="L").filter(
        ImageFilter.GaussianBlur(radius=2.0)
    )
    return np.array(soft, dtype=np.float32) / 255.0
