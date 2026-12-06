import numpy as np
from PIL import Image

from slskin_core.photo2skin.face_detector import FaceDetectionResult
from slskin_core.photo2skin.landmark_detector import FacialLandmarks
from slskin_core.photo2skin.skin_segmentation import segment_skin_region


def test_face_mask_keeps_all_internal_features_in_one_continuous_region():
    landmarks = FacialLandmarks(
        left_eye=(0.35, 0.40),
        right_eye=(0.65, 0.40),
        nose_tip=(0.50, 0.57),
        mouth_left=(0.43, 0.70),
        mouth_right=(0.57, 0.70),
        chin=(0.50, 0.85),
    )
    face = FaceDetectionResult(detected=True, bbox_norm=(0.2, 0.1, 0.8, 0.9))
    mask = segment_skin_region(Image.new("RGB", (512, 512), (180, 130, 110)), face, landmarks)

    assert mask.shape == (512, 512)
    assert mask[205, 179] > 0.95  # left eye
    assert mask[205, 333] > 0.95  # right eye
    assert mask[292, 256] > 0.95  # nose
    assert mask[358, 256] > 0.95  # mouth
    assert mask[435, 256] > 0.5   # chin
    assert mask[10, 10] == 0.0    # outside the face
    assert np.isfinite(mask).all()
