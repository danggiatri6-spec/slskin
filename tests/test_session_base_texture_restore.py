from PIL import Image

from slskin_client.session import ProjectSession
from slskin_core.assets import SkinUVDomain, create_default_appearance_state
from slskin_core.paint_engine import PaintEngine
from slskin_core.project_io import save_project


def test_project_session_load_restores_all_imported_base_textures(tmp_path):
    state = create_default_appearance_state(project_name="Session Base Texture Restore")
    resolution = int(state.texture_doc.resolution.value)
    engine = PaintEngine(width=resolution, height=resolution)
    expected = {
        SkinUVDomain.HEAD: (213, 84, 71, 255),
        SkinUVDomain.UPPER_BODY: (76, 169, 108, 255),
        SkinUVDomain.LOWER_BODY: (57, 96, 204, 255),
    }
    bases = {
        domain: Image.new("RGBA", (resolution, resolution), color)
        for domain, color in expected.items()
    }
    save_project(tmp_path, state, engine, base_textures=bases)

    # Bypass detector initialization: loading a saved project does not need ML models.
    session = ProjectSession.__new__(ProjectSession)
    session.load_from_dir(tmp_path)

    for domain, color in expected.items():
        assert session.get_base_texture(domain).getpixel((0, 0)) == color
