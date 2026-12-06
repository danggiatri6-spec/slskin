import numpy as np
from PIL import Image

from slskin_core.photo2skin.distortion_correction import correct_face_photo_distortion
from slskin_core.photo2skin.face_detector import FaceDetectionResult
from slskin_core.photo2skin.feature_extraction import (
    build_photo_feature_masks,
    project_feature_masks_to_uv,
)
from slskin_core.photo2skin.landmark_detector import FacialLandmarks


def _landmarks():
    return FacialLandmarks(
        left_eye=(0.38, 0.38),
        right_eye=(0.62, 0.38),
        nose_tip=(0.50, 0.54),
        mouth_left=(0.43, 0.67),
        mouth_right=(0.57, 0.67),
        chin=(0.50, 0.86),
        backend_name="test",
    )


def test_feature_masks_are_independent_and_nonempty():
    masks = build_photo_feature_masks((512, 512), _landmarks())
    assert set(masks) == {"left_eye", "right_eye", "eyebrows", "nose", "lips"}
    assert all(mask.shape == (512, 512) for mask in masks.values())
    assert all(np.isfinite(mask).all() and mask.max() > 0.5 for mask in masks.values())
    assert not np.array_equal(masks["left_eye"], masks["right_eye"])


def test_feature_masks_project_to_sl_uv_resolution():
    masks = build_photo_feature_masks((256, 256), _landmarks())
    projected = project_feature_masks_to_uv(masks, _landmarks(), target_size=128)
    assert set(projected) == set(masks)
    assert all(mask.shape == (128, 128) for mask in projected.values())
    assert all(np.isfinite(mask).all() for mask in projected.values())



def test_semantic_contours_survive_distortion_rectification():
    landmarks = FacialLandmarks(
        left_eye=(0.38, 0.38),
        right_eye=(0.62, 0.38),
        nose_tip=(0.50, 0.54),
        mouth_left=(0.43, 0.67),
        mouth_right=(0.57, 0.67),
        chin=(0.50, 0.86),
        feature_contours={
            "left_eye": [(0.35, 0.37), (0.38, 0.35), (0.41, 0.37), (0.38, 0.40)],
            "lips": [(0.42, 0.66), (0.50, 0.64), (0.58, 0.66), (0.50, 0.70)],
        },
    )
    face = FaceDetectionResult(detected=True, bbox_norm=(0.2, 0.1, 0.8, 0.9))
    _, _, rectified, _ = correct_face_photo_distortion(
        Image.new("RGB", (256, 256), (180, 120, 100)), face, landmarks
    )
    assert set(rectified.feature_contours) == {"left_eye", "lips"}
    assert len(rectified.feature_contours["left_eye"]) == 4
