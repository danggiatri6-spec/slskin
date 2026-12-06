"""Photo2Skin conversion engine: parsing, landmarks, skin mask, UV projection, Lab, seams."""

from slskin_core.photo2skin.color_matcher import lab_to_rgb, match_lab_skin_tone, rgb_to_lab
from slskin_core.photo2skin.distortion_correction import (
    DistortionCorrectionReport,
    correct_face_photo_distortion,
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
from slskin_core.photo2skin.multi_view_fusion import fuse_multi_view_uv
from slskin_core.photo2skin.photo2skin_pipeline import Photo2SkinPipeline, Photo2SkinResult
from slskin_core.photo2skin.photo2skin_quality import (
    Photo2SkinQualityReport,
    evaluate_photo2skin_quality,
)
from slskin_core.photo2skin.photo_alignment import AlignmentPointPair, warp_photo_to_uv_landmarks
from slskin_core.photo2skin.photo_parser import PhotoInput, PhotoViewAngle, load_photo_input
from slskin_core.photo2skin.seam_repair import repair_uv_seams
from slskin_core.photo2skin.skin_segmentation import segment_skin_region
from slskin_core.photo2skin.uv_projection import project_photo_to_uv

__all__ = [
    "AlignmentPointPair",
    "DistortionCorrectionReport",
    "FaceDetectionResult",
    "FaceDetector",
    "FacialLandmarks",
    "HeuristicFaceDetector",
    "HeuristicLandmarkDetector",
    "LandmarkDetector",
    "Photo2SkinPipeline",
    "Photo2SkinQualityReport",
    "Photo2SkinResult",
    "PhotoInput",
    "PhotoViewAngle",
    "correct_face_photo_distortion",
    "evaluate_photo2skin_quality",
    "fuse_multi_view_uv",
    "lab_to_rgb",
    "load_photo_input",
    "match_lab_skin_tone",
    "project_photo_to_uv",
    "repair_uv_seams",
    "rgb_to_lab",
    "segment_skin_region",
    "warp_photo_to_uv_landmarks",
]
