"""End-to-end Photo2Skin conversion pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from PIL import Image

from slskin_core.photo2skin.color_matcher import match_lab_skin_tone
from slskin_core.photo2skin.distortion_correction import correct_face_photo_distortion
from slskin_core.photo2skin.face_detector import FaceDetector, HeuristicFaceDetector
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
from slskin_core.photo2skin.photo_alignment import (
    AlignmentPointPair,
    MeshUVCalibrationProfile,
    build_mesh_alignment_pairs,
    build_photo_alignment_points,
    mesh_uv_fingerprint,
)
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
        head_mesh: object | None = None,
        mesh_calibration: MeshUVCalibrationProfile | None = None,
    ) -> None:
        self.face_detector = face_detector or HeuristicFaceDetector()
        self.landmark_detector = landmark_detector or HeuristicLandmarkDetector()
        self.head_mesh = head_mesh
        self.mesh_calibration = mesh_calibration
        if mesh_calibration is not None:
            required_anchors = {
                "eye_center_left",
                "eye_center_right",
                "nose_tip",
                "mouth_corner_left",
                "mouth_corner_right",
                "chin",
            }
            missing_anchors = required_anchors - set(mesh_calibration.anchor_faces)
            if missing_anchors:
                raise ValueError(
                    "Mesh calibration is missing required anchors: "
                    + ", ".join(sorted(missing_anchors))
                )
        self.uses_native_sl_uv = bool(
            head_mesh is not None
            and getattr(getattr(head_mesh, "profile", None), "source_format", "") == "llm"
            and str(getattr(getattr(head_mesh, "profile", None), "name", "")).startswith(
                "sl_native_"
            )
        )
        if head_mesh is not None and mesh_calibration is not None:
            actual_fingerprint = mesh_uv_fingerprint(head_mesh)
            if mesh_calibration.mesh_fingerprint != actual_fingerprint:
                raise ValueError(
                    "Mesh UV calibration profile does not match the supplied head mesh."
                )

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
        if (
            self.head_mesh is not None
            and not custom_pairs
            and self.mesh_calibration is None
            and not self.uses_native_sl_uv
        ):
            raise ValueError(
                "A custom head mesh requires a matching mesh calibration profile or "
                "explicit mesh-specific photo-to-UV landmark pairs."
            )

        views: list[tuple[Image.Image, np.ndarray]] = []
        detected_landmarks: list[FacialLandmarks] = []
        lighting_warnings: list[str] = []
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
            per_photo_pairs = custom_pairs
            if self.head_mesh is not None and self.mesh_calibration is not None:
                per_photo_pairs = build_mesh_alignment_pairs(
                    self.head_mesh,
                    build_photo_alignment_points(rect_lm),
                    self.mesh_calibration.anchor_faces,
                )

            warped_img, conf = project_photo_to_uv(
                rect_img,
                skin_mask,
                rect_lm,
                view_angle=meta.view_angle,
                target_size=target_size,
                custom_pairs=per_photo_pairs,
                mesh_data=self.head_mesh,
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
            warp_mode=(
                "tps_nonlinear"
                if (self.mesh_calibration is not None or not custom_pairs or len(custom_pairs) >= 6)
                else "affine"
            ),
        )
        return Photo2SkinResult(
            texture_rgba=repaired,
            confidence_mask=total_conf,
            landmarks=detected_landmarks,
            quality=quality,
        )
