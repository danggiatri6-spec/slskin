"""Factories for selecting robust optional photo-analysis backends."""

from __future__ import annotations

from PIL import Image

from slskin_core.photo2skin.face_detector import (
    FaceDetectionResult,
    FaceDetector,
    HeuristicFaceDetector,
)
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


class FallbackFaceDetector(FaceDetector):
    """Prefer ML face bounds, falling back to the existing skin-color detector."""

    def __init__(self, primary: FaceDetector, fallback: FaceDetector) -> None:
        self.primary = primary
        self.fallback = fallback

    def detect(self, image: Image.Image) -> FaceDetectionResult:
        try:
            result = self.primary.detect(image)
            if result.detected:
                return result
        except Exception:
            pass
        return self.fallback.detect(image)


def create_landmark_detector(*, prefer_ml: bool = True) -> LandmarkDetector:
    """Prefer MediaPipe Tasks, with heuristic fallback on inference errors."""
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


def create_face_detector(landmark_detector: LandmarkDetector) -> FaceDetector:
    """Share MediaPipe inference for face bounds and landmarks when the ML backend exists."""
    if isinstance(landmark_detector, FallbackLandmarkDetector):
        try:
            from slskin_core.photo2skin.mediapipe_landmark_detector import (
                MediaPipeFaceDetector,
            )

            if hasattr(landmark_detector.primary, "detect_face"):
                return FallbackFaceDetector(
                    MediaPipeFaceDetector(landmark_detector.primary),
                    HeuristicFaceDetector(),
                )
        except (ImportError, RuntimeError, OSError):
            pass
    return HeuristicFaceDetector()
