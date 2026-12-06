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
        "left_eye": (33, 133, 159, 145),
        "right_eye": (362, 263, 386, 374),
        "nose_tip": 1,
        "mouth_left": 61,
        "mouth_right": 291,
        "chin": 152,
    }
    _CONTOURS = {
        "left_eye": (33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246),
        "right_eye": (362, 398, 384, 385, 386, 387, 388, 466, 263, 249, 390, 373, 374, 380, 381, 382),
        "eyebrows": (70, 63, 105, 66, 107, 55, 65, 52, 53, 46, 300, 293, 334, 296, 336, 285, 295, 282, 283, 276),
        "nose": (168, 6, 197, 195, 5, 4, 1, 19, 94, 2, 98, 97, 326, 327, 294, 278, 344, 440, 275, 45, 220, 115),
        "lips": (61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146),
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
            indices = self._INDICES[name]
            if isinstance(indices, tuple):
                x = sum(points[index].x for index in indices) / len(indices)
                y = sum(points[index].y for index in indices) / len(indices)
            else:
                point = points[indices]
                x, y = point.x, point.y
            return (float(min(1.0, max(0.0, x))), float(min(1.0, max(0.0, y))))

        contours = {
            name: [
                (float(min(1.0, max(0.0, points[index].x))),
                 float(min(1.0, max(0.0, points[index].y))))
                for index in indices
            ]
            for name, indices in self._CONTOURS.items()
        }
        return FacialLandmarks(
            left_eye=xy("left_eye"),
            right_eye=xy("right_eye"),
            nose_tip=xy("nose_tip"),
            mouth_left=xy("mouth_left"),
            mouth_right=xy("mouth_right"),
            chin=xy("chin"),
            backend_name="mediapipe-facemesh-468",
            feature_contours=contours,
        )

    def close(self) -> None:
        self._mesh.close()
