"""Pluggable face detection & pose/quality estimation."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
from PIL import Image
from pydantic import BaseModel


class FaceDetectionResult(BaseModel):
    """Detected face bounding box, pose estimate, and quality score."""

    detected: bool
    bbox_norm: tuple[float, float, float, float]  # (x0, y0, x1, y1) in [0, 1]
    face_count: int = 0
    multi_face_policy: str = "largest_primary"
    yaw_deg: float = 0.0
    pitch_deg: float = 0.0
    extreme_pose_detected: bool = False
    lighting_status: str = "NORMAL"  # NORMAL | UNDEREXPOSED | OVEREXPOSED | HIGH_CONTRAST
    quality_score: float = 0.0
    backend_type: str = "HEURISTIC_BACKEND"
    backend_name: str = "heuristic"
    capability_notice: str = ""


class FaceDetector(ABC):
    """Pluggable interface for face detection."""

    @abstractmethod
    def detect(self, image: Image.Image) -> FaceDetectionResult:
        """Detect primary face region and quality."""


class HeuristicFaceDetector(FaceDetector):
    """Skin-centroid heuristic detector when external ML vision weights are absent."""

    def detect(self, image: Image.Image) -> FaceDetectionResult:
        rgb = np.array(image.convert("RGB"), dtype=np.float32)
        r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
        lum = 0.299 * r + 0.587 * g + 0.114 * b
        mean_lum = float(np.mean(lum))
        std_lum = float(np.std(lum))
        lighting = "NORMAL"
        if mean_lum < 30.0:
            lighting = "UNDEREXPOSED"
        elif mean_lum > 235.0:
            lighting = "OVEREXPOSED"
        elif std_lum > 80.0:
            lighting = "HIGH_CONTRAST"

        skin = (r > 85) & (g > 40) & (b > 20) & (r > g) & (r > b) & ((r - g) > 12)
        ys, xs = np.where(skin)
        h, w = rgb.shape[:2]
        if len(xs) < 25:
            return FaceDetectionResult(
                detected=False,
                bbox_norm=(0.0, 0.0, 0.0, 0.0),
                face_count=0,
                lighting_status=lighting,
                quality_score=0.0,
                backend_type="HEURISTIC_BACKEND",
                backend_name="heuristic-skin-bbox",
                capability_notice="HEURISTIC_BACKEND: No face skin region detected.",
            )
        x0 = max(0.0, float(np.percentile(xs, 5)) / w)
        x1 = min(1.0, float(np.percentile(xs, 95)) / w)
        y0 = max(0.0, float(np.percentile(ys, 5)) / h)
        y1 = min(1.0, float(np.percentile(ys, 95)) / h)

        # Estimate horizontal yaw from left/right skin balance around bbox center
        cx_norm = 0.5 * (x0 + x1)
        left_mass = float(np.sum(xs < cx_norm * w))
        right_mass = float(np.sum(xs >= cx_norm * w))
        yaw_deg = ((right_mass - left_mass) / max(left_mass + right_mass, 1.0)) * 90.0
        extreme_pose = abs(yaw_deg) > 35.0

        # Heuristic multi-face check (left vs right half separation)
        col_hist = np.sum(skin, axis=0) > 0
        gaps = np.sum(np.diff(col_hist.astype(np.int32)) != 0)
        est_faces = 2 if gaps >= 4 else 1

        sharpness = float(np.mean(np.abs(np.diff(rgb, axis=1)))) / 255.0
        quality = min(1.0, 0.5 + sharpness * 2.5)
        return FaceDetectionResult(
            detected=True,
            bbox_norm=(x0, y0, x1, y1),
            face_count=est_faces,
            multi_face_policy="largest_primary",
            yaw_deg=round(yaw_deg, 2),
            extreme_pose_detected=extreme_pose,
            lighting_status=lighting,
            quality_score=round(quality, 3),
            backend_type="HEURISTIC_BACKEND",
            backend_name="heuristic-skin-bbox",
            capability_notice="HEURISTIC_BACKEND: Lightweight heuristic detector (no ML weights).",
        )
