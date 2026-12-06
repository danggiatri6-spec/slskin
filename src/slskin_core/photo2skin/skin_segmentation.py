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
    """Extract float32 [0, 1] feathered face-oval mask preserving eyes, eyebrows, nose, and lips."""
    rgb = np.array(image.convert("RGB"), dtype=np.float32)
    h, w = rgb.shape[:2]
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]

    # YCbCr skin chrominance bounds (used only on outer perimeter to exclude hair/background)
    cb = 128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b
    skin_bool = (cb >= 77.0) & (cb <= 135.0) & (cr >= 131.0) & (cr <= 180.0) & (r > 55.0) & (r > b)
    skin_prob = skin_bool.astype(np.float32)

    x0, y0, x1, y1 = face.bbox_norm
    if landmarks is not None:
        cx = 0.5 * (landmarks.left_eye[0] + landmarks.right_eye[0]) * w
        eye_y = 0.5 * (landmarks.left_eye[1] + landmarks.right_eye[1]) * h
        ed = max(abs(landmarks.right_eye[0] - landmarks.left_eye[0]) * w, 0.12 * w)
        chin_y = landmarks.chin[1] * h
        fh = max(chin_y - eye_y, 0.20 * h)
        ex0, ex1 = cx - 1.12 * ed, cx + 1.12 * ed
        ey0, ey1 = eye_y - 0.52 * fh, chin_y + 0.08 * fh
    else:
        bx0, by0 = x0 * w, y0 * h
        bx1, by1 = x1 * w, y1 * h
        ed = max(0.25 * (bx1 - bx0), 0.12 * w)
        ex0, ey0, ex1, ey1 = bx0, by0, bx1, by1

    oval_img = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(oval_img)
    draw.ellipse([int(ex0), int(ey0), int(ex1), int(ey1)], fill=255)

    # Inner core (0.82x oval) protects 100% of dark eyes, eyebrows, lashes, and lips
    ocx, ocy = 0.5 * (ex0 + ex1), 0.5 * (ey0 + ey1)
    orx, ory = max(0.5 * (ex1 - ex0), 1.0), max(0.5 * (ey1 - ey0), 1.0)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    rad_dist = np.sqrt(((xx - ocx) / orx) ** 2 + ((yy - ocy) / ory) ** 2)
    core_mask = (rad_dist <= 0.82).astype(np.float32)

    oval_arr = np.array(oval_img, dtype=np.float32) / 255.0
    combined = oval_arr * np.where(core_mask > 0.5, 1.0, skin_prob)

    blur_radius = max(4.0, 0.20 * ed)
    soft = Image.fromarray(np.clip(combined * 255.0, 0, 255).astype(np.uint8), mode="L").filter(
        ImageFilter.GaussianBlur(radius=blur_radius)
    )
    return np.array(soft, dtype=np.float32) / 255.0
