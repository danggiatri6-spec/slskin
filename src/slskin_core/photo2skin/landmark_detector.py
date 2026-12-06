"""Pluggable facial landmark detector supporting manual user adjustments."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod

import numpy as np
from PIL import Image
from pydantic import BaseModel, Field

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
    feature_contours: dict[str, list[tuple[float, float]]] = Field(default_factory=dict)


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
        return (0.85 * det_x + 0.15 * fallback[0], 0.85 * det_y + 0.15 * fallback[1])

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
        cx = 0.5 * (left_eye[0] + right_eye[0])
        dx_e = right_eye[0] - left_eye[0]
        dy_e = right_eye[1] - left_eye[1]
        ed = max(math.hypot(dx_e, dy_e), 0.10)
        ux, uy = dx_e / ed, dy_e / ed
        vx, vy = -uy, ux
        mouth_dist = max(mouth_y - eye_y, 0.08)
        nose_dist = 0.5 * mouth_dist
        chin_dist = max((y0 + 0.93 * bh) - eye_y, mouth_dist + 0.04)
        mouth_half_w = 0.42 * max(ed, 0.12)
        m_cx, m_cy = cx + mouth_dist * vx, eye_y + mouth_dist * vy

        return FacialLandmarks(
            left_eye=left_eye,
            right_eye=right_eye,
            nose_tip=(cx + nose_dist * vx, eye_y + nose_dist * vy),
            mouth_left=(m_cx - mouth_half_w * ux, m_cy - mouth_half_w * uy),
            mouth_right=(m_cx + mouth_half_w * ux, m_cy + mouth_half_w * uy),
            chin=(cx + chin_dist * vx, eye_y + chin_dist * vy),
            backend_name="heuristic-eye-lip-refined",
        )
