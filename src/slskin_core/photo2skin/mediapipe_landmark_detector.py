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

from slskin_core.photo2skin.face_detector import FaceDetectionResult
from slskin_core.photo2skin.landmark_detector import (
    FacialLandmarks,
    LandmarkDetector,
)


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
            168, 6, 197, 195, 5, 4, 1, 19, 94, 2, 98, 97, 326, 327, 294, 278, 344, 440, 275, 45,
            220, 115,
        ),
        "lips": (
            61, 185, 40, 39, 37, 0, 267, 269, 270, 409,
            291, 375, 321, 405, 314, 17, 84, 181, 91, 146,
        ),
    }

    def __init__(self, *, min_detection_confidence: float = 0.5) -> None:
        self.min_detection_confidence = min_detection_confidence
        self._landmarker = None

    @staticmethod
    def _model_path() -> Path:
        configured = os.environ.get("SLSKIN_FACE_LANDMARKER_MODEL")
        if configured:
            path = Path(configured).expanduser()
            if not path.is_file():
                raise RuntimeError(f"Configured FaceLandmarker model does not exist: {path}")
            return path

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

    def detect(self, image: Image.Image, face: FaceDetectionResult) -> FacialLandmarks:
        import mediapipe as mp

        self._ensure_landmarker()
        rgb = np.asarray(image.convert("RGB"))
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect(mp_image)
        if not result.face_landmarks:
            raise ValueError("MediaPipe could not detect a face in the supplied image.")

        points = result.face_landmarks[0]

        def xy(name: str) -> tuple[float, float]:
            indices = self._INDICES[name]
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
            for name, indices in self._CONTOURS.items()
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

    def close(self) -> None:
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None
