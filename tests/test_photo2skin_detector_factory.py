import pytest
from PIL import Image

from slskin_core.photo2skin.detector_factory import (
    FallbackLandmarkDetector,
    create_landmark_detector,
)
from slskin_core.photo2skin.face_detector import FaceDetectionResult
from slskin_core.photo2skin.landmark_detector import (
    FacialLandmarks,
    HeuristicLandmarkDetector,
    LandmarkDetector,
)


def test_detector_factory_can_force_heuristic_backend():
    detector = create_landmark_detector(prefer_ml=False)
    assert isinstance(detector, HeuristicLandmarkDetector)


class _FailingDetector(LandmarkDetector):
    def detect(self, image, face):
        raise RuntimeError("model unavailable")


class _WorkingDetector(LandmarkDetector):
    def detect(self, image, face):
        return FacialLandmarks(
            left_eye=(0.35, 0.4),
            right_eye=(0.65, 0.4),
            nose_tip=(0.5, 0.55),
            mouth_left=(0.43, 0.68),
            mouth_right=(0.57, 0.68),
            chin=(0.5, 0.85),
            backend_name="test-fallback",
        )


def test_fallback_detector_uses_secondary_backend_after_inference_error():
    detector = FallbackLandmarkDetector(_FailingDetector(), _WorkingDetector())
    face = FaceDetectionResult(detected=True, bbox_norm=(0.1, 0.1, 0.9, 0.9))
    result = detector.detect(Image.new("RGB", (64, 64)), face)
    assert result.backend_name == "test-fallback"



def test_optional_mediapipe_tasks_api_is_available_when_installed():
    pytest.importorskip("mediapipe")
    from mediapipe.tasks.python import vision

    assert hasattr(vision, "FaceLandmarker")
