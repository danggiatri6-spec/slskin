"""Pluggable facial landmark detector supporting manual user adjustments."""

from __future__ import annotations

from abc import ABC, abstractmethod

from PIL import Image
from pydantic import BaseModel

from slskin_core.photo2skin.face_detector import FaceDetectionResult


class FacialLandmarks(BaseModel):
    """Normalized [0, 1] image-space facial landmarks (top-left origin)."""

    left_eye: tuple[float, float]
    right_eye: tuple[float, float]
    nose_tip: tuple[float, float]
    mouth_left: tuple[float, float]
    mouth_right: tuple[float, float]
    chin: tuple[float, float]
    backend_name: str = "heuristic"


class LandmarkDetector(ABC):
    @abstractmethod
    def detect(self, image: Image.Image, face: FaceDetectionResult) -> FacialLandmarks:
        """Estimate facial landmarks inside `face.bbox_norm`."""


class HeuristicLandmarkDetector(LandmarkDetector):
    """Proportional landmark estimator within detected face bbox (user-adjustable)."""

    def detect(self, image: Image.Image, face: FaceDetectionResult) -> FacialLandmarks:
        x0, y0, x1, y1 = face.bbox_norm
        bw = max(x1 - x0, 0.05)
        bh = max(y1 - y0, 0.05)
        return FacialLandmarks(
            left_eye=(x0 + 0.34 * bw, y0 + 0.38 * bh),
            right_eye=(x0 + 0.66 * bw, y0 + 0.38 * bh),
            nose_tip=(x0 + 0.50 * bw, y0 + 0.58 * bh),
            mouth_left=(x0 + 0.38 * bw, y0 + 0.74 * bh),
            mouth_right=(x0 + 0.62 * bw, y0 + 0.74 * bh),
            chin=(x0 + 0.50 * bw, y0 + 0.94 * bh),
            backend_name="heuristic-proportional",
        )
