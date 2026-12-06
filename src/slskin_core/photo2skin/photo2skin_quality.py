"""Quality evaluation for Photo2Skin UV texture generation."""

from __future__ import annotations

import numpy as np
from PIL import Image
from pydantic import BaseModel, Field


class Photo2SkinQualityReport(BaseModel):
    backend_type: str = "HEURISTIC_BACKEND"
    coverage_ratio: float
    skin_segmentation_confidence: float = 0.0
    is_non_blank: bool
    mean_luminance: float
    lighting_warnings: list[str] = Field(default_factory=list)
    extreme_pose_detected: bool = False
    multi_view_conflict_delta: float = 0.0
    seam_before_after_diff: float = 0.0
    distortion_corrected: bool = False
    warp_mode: str = "tps_nonlinear"
    low_confidence_warning: bool = False
    rejection_reason: str | None = None
    passed: bool


def evaluate_photo2skin_quality(
    result_rgba: Image.Image,
    confidence_mask: np.ndarray,
    *,
    lighting_warnings: list[str] | None = None,
    extreme_pose_detected: bool = False,
    multi_view_conflict_delta: float = 0.0,
    seam_before_after_diff: float = 0.0,
    distortion_corrected: bool = False,
    warp_mode: str = "tps_nonlinear",
) -> Photo2SkinQualityReport:
    arr = np.array(result_rgba.convert("RGBA"), dtype=np.float32)
    is_non_blank = float(np.std(arr[..., :3])) > 1.0
    coverage = float(np.mean(confidence_mask > 0.05))
    mean_conf = float(np.mean(confidence_mask[confidence_mask > 0.05])) if coverage > 0 else 0.0
    mean_lum = float(np.mean(arr[..., :3]))
    low_conf = coverage < 0.04 or mean_conf < 0.25
    return Photo2SkinQualityReport(
        backend_type="HEURISTIC_BACKEND",
        coverage_ratio=round(coverage, 4),
        skin_segmentation_confidence=round(mean_conf, 4),
        is_non_blank=is_non_blank,
        mean_luminance=round(mean_lum, 2),
        lighting_warnings=list(lighting_warnings or []),
        extreme_pose_detected=extreme_pose_detected,
        multi_view_conflict_delta=round(multi_view_conflict_delta, 2),
        seam_before_after_diff=round(seam_before_after_diff, 3),
        distortion_corrected=distortion_corrected,
        warp_mode=warp_mode,
        low_confidence_warning=low_conf,
        passed=is_non_blank and coverage > 0.01,
    )
