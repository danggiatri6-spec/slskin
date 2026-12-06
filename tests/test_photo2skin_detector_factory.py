import pytest
from PIL import Image

from slskin_core.photo2skin.detector_factory import (
    FallbackFaceDetector,
    FallbackLandmarkDetector,
    create_face_detector,
    create_landmark_detector,
)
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



class _FailingFaceDetector(FaceDetector):
    def detect(self, image):
        raise RuntimeError("face model unavailable")


class _WorkingFaceDetector(FaceDetector):
    def detect(self, image):
        return FaceDetectionResult(
            detected=True,
            bbox_norm=(0.2, 0.1, 0.8, 0.9),
            backend_name="test-face",
        )


def test_face_detector_falls_back_when_ml_face_detection_fails():
    detector = FallbackFaceDetector(_FailingFaceDetector(), HeuristicFaceDetector())
    image = Image.new("RGB", (64, 64), (220, 160, 130))
    result = detector.detect(image)
    assert result.backend_name == "heuristic-skin-bbox"


def test_face_detector_returns_ml_face_result_when_available():
    detector = FallbackFaceDetector(_WorkingFaceDetector(), HeuristicFaceDetector())
    result = detector.detect(Image.new("RGB", (64, 64)))
    assert result.backend_name == "test-face"


def test_face_detector_factory_uses_heuristic_when_ml_is_disabled():
    landmark_detector = create_landmark_detector(prefer_ml=False)
    assert isinstance(create_face_detector(landmark_detector), HeuristicFaceDetector)
