from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from slskin_client.session import ProjectSession
from slskin_core.assets import SkinUVDomain
from slskin_core.photo2skin.face_detector import FaceDetectionResult
from slskin_core.photo2skin.landmark_detector import FacialLandmarks
from slskin_core.photo2skin.skin_segmentation import segment_skin_region


def test_photo2skin_project_preserves_upper_lower_base_textures_and_layers() -> None:
    session = ProjectSession()
    upper = Image.new("RGBA", (1024, 1024), (12, 80, 140, 255))
    lower = Image.new("RGBA", (1024, 1024), (90, 30, 110, 255))
    session.set_base_texture(SkinUVDomain.UPPER_BODY, upper)
    session.set_base_texture(SkinUVDomain.LOWER_BODY, lower)
    layer = session.texture_doc.add_paint_layer("Existing upper paint", SkinUVDomain.UPPER_BODY)
    buffer = np.zeros((1024, 1024, 4), dtype=np.uint8)
    buffer[10, 10] = (200, 100, 50, 255)
    session.paint_engine.set_layer_buffer(layer.layer_id, buffer)
    original_doc_id = session.texture_doc.doc_id

    session.create_photo2skin_project(resolution=session.texture_doc.resolution)

    assert session.texture_doc.doc_id == original_doc_id
    assert any(item.layer_id == layer.layer_id for item in session.texture_doc.paint_layers)
    upper_pixel = session.get_base_texture(SkinUVDomain.UPPER_BODY).getpixel((0, 0))
    assert tuple(upper_pixel) == (12, 80, 140, 255)
    lower_pixel = session.get_base_texture(SkinUVDomain.LOWER_BODY).getpixel((0, 0))
    assert tuple(lower_pixel) == (90, 30, 110, 255)
    layer_pixel = session.paint_engine.get_layer_buffer(layer.layer_id)[10, 10]
    assert tuple(layer_pixel) == (200, 100, 50, 255)


def test_face_segmentation_keeps_eye_and_lip_pixels_for_texture_projection() -> None:
    image = Image.new("RGB", (200, 200), (40, 120, 40))
    draw = ImageDraw.Draw(image)
    draw.ellipse((30, 20, 170, 180), fill=(190, 130, 100))
    draw.ellipse((42, 42, 58, 58), fill=(20, 15, 15))
    draw.ellipse((142, 42, 158, 58), fill=(20, 15, 15))
    draw.ellipse((78, 120, 122, 132), fill=(120, 25, 45))

    face = FaceDetectionResult(detected=True, bbox_norm=(0.15, 0.10, 0.85, 0.90))
    landmarks = FacialLandmarks(
        left_eye=(0.25, 0.25),
        right_eye=(0.75, 0.25),
        nose_tip=(0.50, 0.45),
        mouth_left=(0.40, 0.63),
        mouth_right=(0.60, 0.63),
        chin=(0.50, 0.82),
    )
    mask = segment_skin_region(image, face, landmarks)

    assert mask[50, 50] > 0.5
    assert mask[50, 150] > 0.5
    assert mask[126, 100] > 0.5
    assert mask[5, 5] == 0.0
