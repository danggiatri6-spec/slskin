"""Optional MediaPipe Tasks FaceLandmarker backend.

The official task model is downloaded on first use and cached per user. If the
model or optional package is unavailable, detector_factory uses the heuristic
backend instead.
"""

from __future__ import annotations

import os
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

from slskin_core.photo2skin.face_detector import FaceDetectionResult, FaceDetector
from slskin_core.photo2skin.landmark_detector import FacialLandmarks, LandmarkDetector
from slskin_core.runtime_paths import get_resource_root

_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/latest/face_landmarker.task"
)


class MediaPipeLandmarkDetector(LandmarkDetector):
    """Detect detailed facial anchors and contours using MediaPipe Tasks."""

    _INDICES = {
        "left_eye": (33, 133, 159, 145),
        "right_eye": (362, 263, 386, 374),
        "nose_tip": 1,
        "mouth_left": 61,
        "mouth_right": 291,
        "chin": 152,
    }
    _CONTOURS = {
        "left_eye": (
            33, 7, 163, 144, 145, 153, 154, 155,
            133, 173, 157, 158, 159, 160, 161, 246,
        ),
        "right_eye": (
            362, 398, 384, 385, 386, 387, 388, 466,
            263, 249, 390, 373, 374, 380, 381, 382,
        ),
        "eyebrows": (
            70, 63, 105, 66, 107, 55, 65, 52, 53, 46,
            300, 293, 334, 296, 336, 285, 295, 282, 283, 276,
        ),
        "nose": (
            168, 6, 197, 195, 5, 4, 1, 19, 94, 2, 98, 97, 326, 327,
            294, 278, 344, 440, 275, 45, 220, 115,
        ),
        "lips": (
            61, 185, 40, 39, 37, 0, 267, 269, 270, 409,
            291, 375, 321, 405, 314, 17, 84, 181, 91, 146,
        ),
    }

    def __init__(self, *, min_detection_confidence: float = 0.5) -> None:
        self.min_detection_confidence = min_detection_confidence
        self._landmarker = None
        self._cached_image: Image.Image | None = None
        self._cached_landmarks: FacialLandmarks | None = None
        self._cached_face: FaceDetectionResult | None = None

    @staticmethod
    def _model_path() -> Path:
        configured = os.environ.get("SLSKIN_FACE_LANDMARKER_MODEL")
        if configured:
            path = Path(configured).expanduser()
            if not path.is_file():
                raise RuntimeError(f"Configured FaceLandmarker model does not exist: {path}")
            return path

        bundled_model = get_resource_root() / "models" / "face_landmarker.task"
        if bundled_model.is_file() and bundled_model.stat().st_size > 100_000:
            return bundled_model

        cache = Path.home() / ".cache" / "slskin" / "models"
        cache.mkdir(parents=True, exist_ok=True)
        model_path = cache / "face_landmarker.task"
        if model_path.is_file() and model_path.stat().st_size > 100_000:
            return model_path

        temporary = model_path.with_suffix(".task.download")
        try:
            request = urllib.request.Request(
                _MODEL_URL, headers={"User-Agent": "slskin-photo2skin/1.0"}
            )
            with urllib.request.urlopen(request, timeout=25) as response:
                data = response.read(40 * 1024 * 1024 + 1)
            if len(data) < 100_000 or len(data) > 40 * 1024 * 1024:
                raise RuntimeError("Downloaded FaceLandmarker model has an invalid size.")
            temporary.write_bytes(data)
            temporary.replace(model_path)
        except Exception as exc:
            temporary.unlink(missing_ok=True)
            raise RuntimeError(
                "FaceLandmarker model unavailable; install it or configure "
                "SLSKIN_FACE_LANDMARKER_MODEL."
            ) from exc
        return model_path

    def warm_up(self) -> None:
        """Load the optional native runtime and model, raising if the backend is unusable."""
        self._ensure_landmarker()

    def _ensure_landmarker(self) -> None:
        if self._landmarker is not None:
            return
        try:
            from mediapipe.tasks import python
            from mediapipe.tasks.python import vision
        except ImportError as exc:
            raise RuntimeError("Install the optional dependency with .[photo_ml].") from exc

        options = vision.FaceLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=str(self._model_path())),
            running_mode=vision.RunningMode.IMAGE,
            num_faces=1,
            min_face_detection_confidence=self.min_detection_confidence,
            min_face_presence_confidence=self.min_detection_confidence,
            min_tracking_confidence=self.min_detection_confidence,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)

    def _run_inference(self, image: Image.Image):
        import mediapipe as mp

        self._ensure_landmarker()
        rgb = np.asarray(image.convert("RGB"))
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        return self._landmarker.detect(mp_image)

    @classmethod
    def _to_landmarks(cls, points) -> FacialLandmarks:
        def xy(name: str) -> tuple[float, float]:
            indices = cls._INDICES[name]
            if isinstance(indices, tuple):
                x = sum(points[index].x for index in indices) / len(indices)
                y = sum(points[index].y for index in indices) / len(indices)
            else:
                point = points[indices]
                x, y = point.x, point.y
            return (float(np.clip(x, 0.0, 1.0)), float(np.clip(y, 0.0, 1.0)))

        contours = {
            name: [
                (float(np.clip(points[index].x, 0.0, 1.0)),
                 float(np.clip(points[index].y, 0.0, 1.0)))
                for index in indices
            ]
            for name, indices in cls._CONTOURS.items()
        }
        return FacialLandmarks(
            left_eye=xy("left_eye"),
            right_eye=xy("right_eye"),
            nose_tip=xy("nose_tip"),
            mouth_left=xy("mouth_left"),
            mouth_right=xy("mouth_right"),
            chin=xy("chin"),
            backend_name="mediapipe-tasks-face-landmarker",
            feature_contours=contours,
        )

    def detect_face(self, image: Image.Image) -> FaceDetectionResult:
        """Run ML face detection and cache landmarks for the following pipeline stage."""
        result = self._run_inference(image)
        if not result.face_landmarks:
            self._cached_image = image
            self._cached_landmarks = None
            face = FaceDetectionResult(
                detected=False,
                bbox_norm=(0.0, 0.0, 0.0, 0.0),
                backend_type="MEDIAPIPE_TASKS",
                backend_name="mediapipe-tasks-face-landmarker",
            )
            self._cached_face = face
            return face

        points = result.face_landmarks[0]
        landmarks = self._to_landmarks(points)
        xs = [float(point.x) for point in points]
        ys = [float(point.y) for point in points]
        pad_x = max((max(xs) - min(xs)) * 0.04, 0.01)
        pad_y = max((max(ys) - min(ys)) * 0.04, 0.01)
        bbox = (
            float(np.clip(min(xs) - pad_x, 0.0, 1.0)),
            float(np.clip(min(ys) - pad_y, 0.0, 1.0)),
            float(np.clip(max(xs) + pad_x, 0.0, 1.0)),
            float(np.clip(max(ys) + pad_y, 0.0, 1.0)),
        )
        face = FaceDetectionResult(
            detected=True,
            bbox_norm=bbox,
            face_count=len(result.face_landmarks),
            backend_type="MEDIAPIPE_TASKS",
            backend_name="mediapipe-tasks-face-landmarker",
            capability_notice="Face box and landmarks detected by MediaPipe Tasks.",
        )
        self._cached_image_id = id(image)
        self._cached_landmarks = landmarks
        self._cached_face = face
        return face

    def detect(self, image: Image.Image, face: FaceDetectionResult) -> FacialLandmarks:
        """Return cached ML landmarks from face detection or run inference if needed."""
        if self._cached_image is image and self._cached_landmarks is not None:
            return self._cached_landmarks
        result = self._run_inference(image)
        if not result.face_landmarks:
            raise ValueError("MediaPipe could not detect a face in the supplied image.")
        landmarks = self._to_landmarks(result.face_landmarks[0])
        self._cached_image_id = id(image)
        self._cached_landmarks = landmarks
        self._cached_face = face
        return landmarks



class MediaPipeFaceDetector(FaceDetector):
    """FaceDetector adapter sharing inference and landmarks with MediaPipeLandmarkDetector."""

    def __init__(self, landmark_detector: MediaPipeLandmarkDetector) -> None:
        self.landmark_detector = landmark_detector

    def detect(self, image: Image.Image) -> FaceDetectionResult:
        return self.landmark_detector.detect_face(image)

    def close(self) -> None:
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None
