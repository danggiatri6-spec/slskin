import numpy as np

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
