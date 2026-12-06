"""Factories for selecting optional production photo-analysis backends."""

from __future__ import annotations

from slskin_core.photo2skin.landmark_detector import (
    HeuristicLandmarkDetector,
    LandmarkDetector,
)


def create_landmark_detector(*, prefer_ml: bool = True) -> LandmarkDetector:
    """Use MediaPipe when installed; otherwise explicitly fall back to heuristics."""
    if prefer_ml:
        try:
            from slskin_core.photo2skin.mediapipe_landmark_detector import (
                MediaPipeLandmarkDetector,
            )

            return MediaPipeLandmarkDetector()
        except (ImportError, RuntimeError):
            pass
    return HeuristicLandmarkDetector()
