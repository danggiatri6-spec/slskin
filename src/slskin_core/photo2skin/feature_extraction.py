"""Independent facial-feature masks for editable Photo2Skin UV layers."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from slskin_core.photo2skin.landmark_detector import FacialLandmarks
from slskin_core.photo2skin.photo_alignment import (
    AlignmentPointPair,
    warp_photo_to_uv_landmarks,
)


def build_photo_feature_masks(
    image_size: tuple[int, int], landmarks: FacialLandmarks
) -> dict[str, np.ndarray]:
    """Create feathered eye, brow, nose, and lip masks in normalized photo space."""
    width, height = image_size
    left_eye = np.asarray(landmarks.left_eye, dtype=np.float32)
    right_eye = np.asarray(landmarks.right_eye, dtype=np.float32)
    nose = np.asarray(landmarks.nose_tip, dtype=np.float32)
    mouth_left = np.asarray(landmarks.mouth_left, dtype=np.float32)
    mouth_right = np.asarray(landmarks.mouth_right, dtype=np.float32)
    chin = np.asarray(landmarks.chin, dtype=np.float32)

    eye_distance = max(float(np.linalg.norm(right_eye - left_eye)), 0.04)
    eye_mid = 0.5 * (left_eye + right_eye)
    face_height = max(float(chin[1] - eye_mid[1]), eye_distance * 0.8)
    mouth_mid = 0.5 * (mouth_left + mouth_right)
    specs = {
        "left_eye": (left_eye, 0.19 * eye_distance, 0.105 * face_height),
        "right_eye": (right_eye, 0.19 * eye_distance, 0.105 * face_height),
        "eyebrows": (
            eye_mid + np.array([0.0, -0.16 * face_height]),
            0.70 * eye_distance,
            0.085 * face_height,
        ),
        "nose": (
            0.5 * (eye_mid + nose),
            0.22 * eye_distance,
            0.29 * face_height,
        ),
        "lips": (
            mouth_mid,
            max(0.58 * float(np.linalg.norm(mouth_right - mouth_left)), 0.16 * eye_distance),
            0.115 * face_height,
        ),
    }

    masks: dict[str, np.ndarray] = {}
    for name, (center, radius_x, radius_y) in specs.items():
        mask = Image.new("L", (width, height), 0)
        draw = ImageDraw.Draw(mask)
        cx, cy = float(center[0] * width), float(center[1] * height)
        contours = landmarks.feature_contours.get(name, [])
        if len(contours) >= 3:
            if name == "eyebrows" and len(contours) >= 6:
                split_at = len(contours) // 2
                polygons = (contours[:split_at], contours[split_at:])
            else:
                polygons = (contours,)
            for polygon in polygons:
                draw.polygon(
                    [(point[0] * width, point[1] * height) for point in polygon],
                    fill=255,
                )
        else:
            draw.ellipse(
                (
                    cx - radius_x * width,
                    cy - radius_y * height,
                    cx + radius_x * width,
                    cy + radius_y * height,
                ),
                fill=255,
            )
        blur = max(1.0, min(width, height) * 0.006)
        masks[name] = np.asarray(
            mask.filter(ImageFilter.GaussianBlur(radius=blur)), dtype=np.float32
        ) / 255.0
    return masks


def project_feature_masks_to_uv(
    masks: dict[str, np.ndarray],
    landmarks: FacialLandmarks,
    target_size: int,
    custom_pairs: list[AlignmentPointPair] | None = None,
) -> dict[str, np.ndarray]:
    """Warp each feature mask through the exact same SL Head TPS transform."""
    if not masks:
        return {}
    first_mask = next(iter(masks.values()))
    blank = Image.new("RGBA", (first_mask.shape[1], first_mask.shape[0]), (0, 0, 0, 0))
    projected: dict[str, np.ndarray] = {}
    for name, mask in masks.items():
        _, warped = warp_photo_to_uv_landmarks(
            blank,
            mask,
            landmarks,
            target_size=target_size,
            custom_pairs=custom_pairs,
        )
        projected[name] = np.clip(warped, 0.0, 1.0).astype(np.float32)
    return projected
