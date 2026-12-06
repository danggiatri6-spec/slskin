"""Continuous full-face mask for photo-to-SL-UV projection."""

from __future__ import annotations

import numpy as np
from PIL import Image

from slskin_core.photo2skin.face_detector import FaceDetectionResult
from slskin_core.photo2skin.landmark_detector import FacialLandmarks


def segment_skin_region(
    image: Image.Image,
    face: FaceDetectionResult,
    landmarks: FacialLandmarks | None = None,
) -> np.ndarray:
    """Return one continuous oval face mask; never punch holes around eyes, nose, or lips.

    Facial features are part of the source photograph and must remain connected to
    the surrounding cheeks/forehead. Only the outer face boundary is feathered.
    """
    w, h = image.size
    if landmarks is not None:
        le = np.asarray(landmarks.left_eye, dtype=np.float32)
        re = np.asarray(landmarks.right_eye, dtype=np.float32)
        chin = np.asarray(landmarks.chin, dtype=np.float32)
        eye_mid = 0.5 * (le + re)
        eye_vec = re - le
        eye_dist = max(float(np.linalg.norm(eye_vec)), 0.04)
        down = np.array([-eye_vec[1], eye_vec[0]], dtype=np.float32)
        if down[1] < 0:
            down = -down
        down_norm = float(np.linalg.norm(down))
        if down_norm > 1e-8:
            down = down / down_norm
        face_height = max(float(np.dot(chin - eye_mid, down)), eye_dist * 1.1)
        center = eye_mid + down * (0.15 * face_height)
        radius_x = 1.05 * eye_dist
        radius_y = 0.90 * face_height
    else:
        x0, y0, x1, y1 = face.bbox_norm
        center = np.array([(x0 + x1) * 0.5, y0 + 0.52 * (y1 - y0)], dtype=np.float32)
        radius_x = max(0.48 * (x1 - x0), 0.05)
        radius_y = max(0.48 * (y1 - y0), 0.05)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dx = (xx / max(w - 1, 1) - float(center[0])) / max(float(radius_x), 1e-4)
    dy = (yy / max(h - 1, 1) - float(center[1])) / max(float(radius_y), 1e-4)
    distance = np.sqrt(dx * dx + dy * dy)

    # A narrow, smooth transition at the outer silhouette; internal facial
    # features are never independently segmented or blurred.
    t = np.clip((1.06 - distance) / 0.12, 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)
