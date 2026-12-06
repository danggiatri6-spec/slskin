"""End-to-end Photo2Skin conversion pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from PIL import Image

from slskin_core.photo2skin.color_matcher import match_lab_skin_tone
from slskin_core.photo2skin.distortion_correction import correct_face_photo_distortion
from slskin_core.photo2skin.face_detector import FaceDetector, HeuristicFaceDetector
from slskin_core.photo2skin.feature_extraction import (
    build_photo_feature_masks,
    project_feature_masks_to_uv,
)
from slskin_core.photo2skin.landmark_detector import (
    FacialLandmarks,
    HeuristicLandmarkDetector,
    LandmarkDetector,
)
from slskin_core.photo2skin.multi_view_fusion import fuse_multi_view_uv
from slskin_core.photo2skin.photo2skin_quality import (
    Photo2SkinQualityReport,
    evaluate_photo2skin_quality,
)
from slskin_core.photo2skin.photo_alignment import AlignmentPointPair
from slskin_core.photo2skin.photo_parser import PhotoInput
from slskin_core.photo2skin.seam_repair import repair_uv_seams
from slskin_core.photo2skin.skin_segmentation import segment_skin_region
from slskin_core.photo2skin.uv_projection import project_photo_to_uv
from slskin_core.uv import UVSeam


@dataclass
class Photo2SkinResult:
    texture_rgba: Image.Image
    confidence_mask: np.ndarray
    landmarks: list[FacialLandmarks]
    quality: Photo2SkinQualityReport
    feature_masks_uv: dict[str, np.ndarray] = field(default_factory=dict)


class Photo2SkinPipeline:
    """Orchestrates face/skin parsing, UV projection, fusion, Lab match, and seam repair."""

    def __init__(
        self,
        face_detector: FaceDetector | None = None,
        landmark_detector: LandmarkDetector | None = None,
    ) -> None:
        self.face_detector = face_detector or HeuristicFaceDetector()
        self.landmark_detector = landmark_detector or HeuristicLandmarkDetector()

    def run(
        self,
        photos: list[tuple[PhotoInput, Image.Image]],
        base_template: Image.Image,
        *,
        target_size: int = 1024,
        custom_landmarks: dict[int, FacialLandmarks] | None = None,
        custom_pairs: list[AlignmentPointPair] | None = None,
        seams: list[UVSeam] | None = None,
        protection_mask: np.ndarray | None = None,
    ) -> Photo2SkinResult:
        views: list[tuple[Image.Image, np.ndarray]] = []
        detected_landmarks: list[FacialLandmarks] = []
        lighting_warnings: list[str] = []
        feature_masks_uv: dict[str, np.ndarray] = {}
        extreme_pose = False

        for idx, (meta, img) in enumerate(photos):
            face = self.face_detector.detect(img)
            if not face.detected:
                return Photo2SkinResult(
                    texture_rgba=base_template.convert("RGBA"),
                    confidence_mask=np.zeros((target_size, target_size), dtype=np.float32),
                    landmarks=detected_landmarks,
                    quality=Photo2SkinQualityReport(
                        backend_type="HEURISTIC_BACKEND",
                        coverage_ratio=0.0,
                        is_non_blank=True,
                        mean_luminance=0.0,
                        rejection_reason="NO_FACE_DETECTED",
                        low_confidence_warning=True,
                        passed=False,
                    ),
                )
            if face.lighting_status != "NORMAL":
                lighting_warnings.append(f"photo_{idx}:{face.lighting_status}")
            if face.extreme_pose_detected:
                extreme_pose = True
            lm = (
                custom_landmarks[idx]
                if custom_landmarks and idx in custom_landmarks
                else self.landmark_detector.detect(img, face)
            )
            rect_img, rect_face, rect_lm, _ = correct_face_photo_distortion(img, face, lm)
            detected_landmarks.append(rect_lm)
            skin_mask = segment_skin_region(rect_img, rect_face, rect_lm)
            if meta.target_domain == "head":
                photo_features = build_photo_feature_masks(rect_img.size, rect_lm)
                projected_features = project_feature_masks_to_uv(
                    photo_features, rect_lm, target_size, custom_pairs
                )
                for feature_name, feature_mask in projected_features.items():
                    previous = feature_masks_uv.get(feature_name)
                    feature_masks_uv[feature_name] = (
                        feature_mask if previous is None else np.maximum(previous, feature_mask)
                    )
            warped_img, conf = project_photo_to_uv(
                rect_img,
                skin_mask,
                rect_lm,
                view_angle=meta.view_angle,
                target_size=target_size,
                custom_pairs=custom_pairs,
            )
            views.append((warped_img, conf))

        conflict_delta = 0.0
        if len(views) >= 2:
            arr0 = np.array(views[0][0].convert("RGB"), dtype=np.float32)
            arr1 = np.array(views[1][0].convert("RGB"), dtype=np.float32)
            overlap = (views[0][1] > 0.1) & (views[1][1] > 0.1)
            if np.any(overlap):
                conflict_delta = float(np.mean(np.abs(arr0[overlap] - arr1[overlap])))

        fused, total_conf = fuse_multi_view_uv(views, base_template)
        harmonized = match_lab_skin_tone(
            fused, base_template, mask=total_conf, protection_mask=protection_mask
        )
        repaired = repair_uv_seams(harmonized, seams or [], protection_mask=protection_mask)
        seam_diff = float(
            np.mean(
                np.abs(
                    np.array(repaired, dtype=np.float32) - np.array(harmonized, dtype=np.float32)
                )
            )
        )
        quality = evaluate_photo2skin_quality(
            repaired,
            total_conf,
            lighting_warnings=lighting_warnings,
            extreme_pose_detected=extreme_pose,
            multi_view_conflict_delta=conflict_delta,
            seam_before_after_diff=seam_diff,
            distortion_corrected=True,
            warp_mode="tps_nonlinear" if (not custom_pairs or len(custom_pairs) >= 6) else "affine",
        )
        return Photo2SkinResult(
            texture_rgba=repaired,
            confidence_mask=total_conf,
            landmarks=detected_landmarks,
            quality=quality,
            feature_masks_uv=feature_masks_uv,
        )
