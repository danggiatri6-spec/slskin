from PIL import Image

from slskin_core.assets import SkinUVDomain, create_default_appearance_state
from slskin_core.paint_engine import PaintEngine
from slskin_core.project_io import load_project, save_project


def test_project_roundtrip_preserves_imported_base_uv_textures(tmp_path):
    state = create_default_appearance_state(project_name="Base Texture Roundtrip")
    resolution = int(state.texture_doc.resolution.value)
    engine = PaintEngine(width=resolution, height=resolution)
    colors = {
        SkinUVDomain.HEAD: (211, 91, 73, 255),
        SkinUVDomain.UPPER_BODY: (83, 174, 112, 255),
        SkinUVDomain.LOWER_BODY: (62, 101, 207, 255),
    }
    bases = {
        domain: Image.new("RGBA", (resolution, resolution), color)
        for domain, color in colors.items()
    }

    save_project(tmp_path, state, engine, base_textures=bases)
    _, _loaded_engine = load_project(tmp_path)

    for domain, expected in colors.items():
        restored = Image.open(tmp_path / "base_textures" / f"{domain.value}.png").convert("RGBA")
        assert restored.getpixel((0, 0)) == expected
