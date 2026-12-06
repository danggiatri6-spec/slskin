"""Pluggable facial landmark detector supporting manual user adjustments."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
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
    """Proportional landmark estimator refined by dark-eye and lip-chroma peaks."""

    @staticmethod
    def _refine_eye_center(
        lum: np.ndarray,
        x_start: float,
        x_end: float,
        y_start: float,
        y_end: float,
        fallback: tuple[float, float],
    ) -> tuple[float, float]:
        h, w = lum.shape
        ix0, ix1 = max(0, int(x_start * w)), min(w, int(x_end * w))
        iy0, iy1 = max(0, int(y_start * h)), min(h, int(y_end * h))
        if ix1 - ix0 < 4 or iy1 - iy0 < 4:
            return fallback
        patch = lum[iy0:iy1, ix0:ix1]
        med = float(np.median(patch))
        dys, dxs = np.where(patch < (med - 18.0))
        if len(dxs) < 8:
            return fallback
        det_x = (ix0 + float(np.mean(dxs))) / w
        det_y = (iy0 + float(np.mean(dys))) / h
        return (0.7 * det_x + 0.3 * fallback[0], 0.7 * det_y + 0.3 * fallback[1])

    def detect(self, image: Image.Image, face: FaceDetectionResult) -> FacialLandmarks:
        x0, y0, x1, y1 = face.bbox_norm
        bw = max(x1 - x0, 0.05)
        bh = max(y1 - y0, 0.05)

        prop_le = (x0 + 0.33 * bw, y0 + 0.37 * bh)
        prop_re = (x0 + 0.67 * bw, y0 + 0.37 * bh)
        prop_mouth_y = y0 + 0.74 * bh

        rgb = np.array(image.convert("RGB"), dtype=np.float32)
        h, w = rgb.shape[:2]
        lum = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]

        left_eye = self._refine_eye_center(
            lum, x0 + 0.18 * bw, x0 + 0.46 * bw, y0 + 0.24 * bh, y0 + 0.48 * bh, prop_le
        )
        right_eye = self._refine_eye_center(
            lum, x0 + 0.54 * bw, x0 + 0.82 * bw, y0 + 0.24 * bh, y0 + 0.48 * bh, prop_re
        )

        # Refine mouth vertical position via redness (R - G) or dark lip crease
        mx0, mx1 = max(0, int((x0 + 0.35 * bw) * w)), min(w, int((x0 + 0.65 * bw) * w))
        my0, my1 = max(0, int((y0 + 0.64 * bh) * h)), min(h, int((y0 + 0.84 * bh) * h))
        mouth_y = prop_mouth_y
        if mx1 - mx0 >= 4 and my1 - my0 >= 4:
            m_patch = rgb[my0:my1, mx0:mx1]
            m_lum = lum[my0:my1, mx0:mx1]
            redness = m_patch[..., 0] - m_patch[..., 1]
            red_med = float(np.median(redness))
            lum_med = float(np.median(m_lum))
            lip_ys, _ = np.where((redness > red_med + 14.0) | (m_lum < lum_med - 12.0))
            if len(lip_ys) >= 8:
                det_my = (my0 + float(np.mean(lip_ys))) / h
                mouth_y = 0.7 * det_my + 0.3 * prop_mouth_y

        eye_y = 0.5 * (left_eye[1] + right_eye[1])
        nose_y = 0.5 * (eye_y + mouth_y)
        cx = 0.5 * (left_eye[0] + right_eye[0])
        mouth_half_w = 0.42 * max(right_eye[0] - left_eye[0], 0.12)

        return FacialLandmarks(
            left_eye=left_eye,
            right_eye=right_eye,
            nose_tip=(cx, nose_y),
            mouth_left=(cx - mouth_half_w, mouth_y),
            mouth_right=(cx + mouth_half_w, mouth_y),
            chin=(cx, y0 + 0.93 * bh),
            backend_name="heuristic-eye-lip-refined",
        )
