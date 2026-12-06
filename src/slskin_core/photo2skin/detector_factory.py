"""Factories for selecting robust optional photo-analysis backends."""

from __future__ import annotations

from PIL import Image

from slskin_core.photo2skin.face_detector import FaceDetectionResult
from slskin_core.photo2skin.landmark_detector import (
    FacialLandmarks,
    HeuristicLandmarkDetector,
    LandmarkDetector,
)


class FallbackLandmarkDetector(LandmarkDetector):
    """Use the ML detector when possible and fall back per photo on inference errors."""

    def __init__(self, primary: LandmarkDetector, fallback: LandmarkDetector) -> None:
        self.primary = primary
        self.fallback = fallback

    def detect(self, image: Image.Image, face: FaceDetectionResult) -> FacialLandmarks:
        try:
            return self.primary.detect(image, face)
        except Exception:
            return self.fallback.detect(image, face)


def create_landmark_detector(*, prefer_ml: bool = True) -> LandmarkDetector:
    """Prefer MediaPipe, with heuristic fallback both at setup and per-image inference."""
    fallback = HeuristicLandmarkDetector()
    if not prefer_ml:
        return fallback
    try:
        from slskin_core.photo2skin.mediapipe_landmark_detector import (
            MediaPipeLandmarkDetector,
        )

        return FallbackLandmarkDetector(MediaPipeLandmarkDetector(), fallback)
    except (ImportError, RuntimeError, OSError):
        return fallback
