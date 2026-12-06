"""Independent facial-feature masks for editable Photo2Skin UV layers."""
from __future__ import annotations
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from slskin_core.photo2skin.landmark_detector import FacialLandmarks
from slskin_core.photo2skin.photo_alignment import AlignmentPointPair, warp_photo_to_uv_landmarks

def build_photo_feature_masks(image_size: tuple[int, int], landmarks: FacialLandmarks) -> dict[str, np.ndarray]:
    width, height = image_size
    le, re = np.asarray(landmarks.left_eye), np.asarray(landmarks.right_eye)
    nose = np.asarray(landmarks.nose_tip)
    ml, mr = np.asarray(landmarks.mouth_left), np.asarray(landmarks.mouth_right)
    chin = np.asarray(landmarks.chin)
    eye_distance = max(float(np.linalg.norm(re - le)), 0.04)
    face_height = max(float(chin[1] - 0.5 * (le[1] + re[1])), eye_distance * 0.8)
    mouth_mid = 0.5 * (ml + mr)
    specs = {
        "left_eye": (le, 0.19 * eye_distance, 0.105 * face_height),
        "right_eye": (re, 0.19 * eye_distance, 0.105 * face_height),
        "eyebrows": (0.5 * (le + re) + np.array([0.0, -0.16 * face_height]), 0.70 * eye_distance, 0.085 * face_height),
        "nose": (0.5 * (0.5 * (le + re) + nose), 0.22 * eye_distance, 0.29 * face_height),
        "lips": (mouth_mid, max(0.58 * float(np.linalg.norm(mr - ml)), 0.16 * eye_distance), 0.115 * face_height),
    }
    result = {}
    for name, (center, rx, ry) in specs.items():
        mask = Image.new("L", (width, height), 0)
        draw = ImageDraw.Draw(mask)
        cx, cy = float(center[0] * width), float(center[1] * height)
        draw.ellipse((cx-rx*width, cy-ry*height, cx+rx*width, cy+ry*height), fill=255)
        mask = mask.filter(ImageFilter.GaussianBlur(radius=max(1.0, min(width, height)*0.006)))
        result[name] = np.asarray(mask, dtype=np.float32) / 255.0
    return result

def project_feature_masks_to_uv(masks: dict[str, np.ndarray], landmarks: FacialLandmarks, target_size: int, custom_pairs: list[AlignmentPointPair] | None = None) -> dict[str, np.ndarray]:
    first = next(iter(masks.values()))
    blank = Image.new("RGBA", (first.shape[1], first.shape[0]), (0, 0, 0, 0))
    projected = {}
    for name, mask in masks.items():
        _, warped = warp_photo_to_uv_landmarks(blank, mask, landmarks, target_size=target_size, custom_pairs=custom_pairs)
        projected[name] = np.clip(warped, 0.0, 1.0).astype(np.float32)
    return projected
