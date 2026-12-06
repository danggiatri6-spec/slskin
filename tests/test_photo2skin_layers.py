import numpy as np
from PIL import Image

from slskin_core.assets import SkinUVDomain
from slskin_core.creator import TextureDocument
from slskin_core.paint_engine import PaintEngine


def test_photo2skin_feature_layer_is_independently_toggleable_and_domain_scoped():
    size = 16
    base = Image.new("RGBA", (size, size), (30, 40, 50, 255))
    document = TextureDocument()
    skin_layer = document.add_paint_layer("Photo2Skin Result", SkinUVDomain.HEAD)
    lips_layer = document.add_paint_layer("Photo2Skin Lips", SkinUVDomain.HEAD)
    upper_layer = document.add_paint_layer("Upper Test", SkinUVDomain.UPPER_BODY)

    engine = PaintEngine(size, size)
    skin_pixels = np.zeros((size, size, 4), dtype=np.uint8)
    skin_pixels[4:12, 4:12] = (180, 130, 110, 0)
    engine.set_layer_buffer(skin_layer.layer_id, skin_pixels)

    lips_pixels = np.zeros((size, size, 4), dtype=np.uint8)
    lips_pixels[7:9, 6:10] = (190, 50, 70, 255)
    engine.set_layer_buffer(lips_layer.layer_id, lips_pixels)

    upper_pixels = np.zeros((size, size, 4), dtype=np.uint8)
    upper_pixels[:, :] = (0, 200, 0, 255)
    engine.set_layer_buffer(upper_layer.layer_id, upper_pixels)

    visible = engine.composite(base, document, SkinUVDomain.HEAD)
    assert visible.getpixel((7, 7)) == (190, 50, 70, 255)

    document.set_layer_visibility(lips_layer.layer_id, False)
    hidden = engine.composite(base, document, SkinUVDomain.HEAD)
    assert hidden.getpixel((7, 7)) == (30, 40, 50, 255)

    upper = engine.composite(base, document, SkinUVDomain.UPPER_BODY)
    assert upper.getpixel((7, 7)) == (0, 200, 0, 255)
