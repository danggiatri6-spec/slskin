"""Optional MediaPipe FaceMesh landmark backend for Photo2Skin.

Install with: pip install -e ".[photo_ml]"
The backend is optional; callers can retain the deterministic heuristic fallback.
"""

from __future__ import annotations

from PIL import Image

from slskin_core.photo2skin.face_detector import FaceDetectionResult
from slskin_core.photo2skin.landmark_detector import FacialLandmarks, LandmarkDetector


class MediaPipeLandmarkDetector(LandmarkDetector):
    """Detect anatomical anchors using MediaPipe FaceMesh (468-point mesh)."""

    # Stable FaceMesh indices: eye centers, nose tip, mouth corners, chin.
    _INDICES = {
        "left_eye": 33,
        "right_eye": 263,
        "nose_tip": 1,
        "mouth_left": 61,
        "mouth_right": 291,
        "chin": 152,
    }

    def __init__(self, *, min_detection_confidence: float = 0.5) -> None:
        try:
            import mediapipe as mp
        except ImportError as exc:
            raise RuntimeError(
                "MediaPipe is not installed. Install slskin with the photo_ml extra."
            ) from exc

        solutions = getattr(mp, "solutions", None)
        face_mesh = getattr(solutions, "face_mesh", None) if solutions else None
        if face_mesh is None:
            raise RuntimeError("This MediaPipe build does not expose solutions.face_mesh.")

        self._mesh = face_mesh.FaceMesh(
            static_image_mode=True,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=min_detection_confidence,
        )

    def detect(self, image: Image.Image, face: FaceDetectionResult) -> FacialLandmarks:
        import numpy as np

        rgb = np.asarray(image.convert("RGB"))
        result = self._mesh.process(rgb)
        if not result.multi_face_landmarks:
            raise ValueError("MediaPipe could not detect a face in the supplied image.")

        points = result.multi_face_landmarks[0].landmark

        def xy(name: str) -> tuple[float, float]:
            point = points[self._INDICES[name]]
            return (float(min(1.0, max(0.0, point.x))), float(min(1.0, max(0.0, point.y))))

        return FacialLandmarks(
            left_eye=xy("left_eye"),
            right_eye=xy("right_eye"),
            nose_tip=xy("nose_tip"),
            mouth_left=xy("mouth_left"),
            mouth_right=xy("mouth_right"),
            chin=xy("chin"),
            backend_name="mediapipe-facemesh-468",
        )

    def close(self) -> None:
        self._mesh.close()
