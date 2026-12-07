from slskin_core.assets import SkinUVDomain
from slskin_core.mesh.llm_importer import load_native_sl_avatar


def test_official_sl_avatar_loader_exposes_independent_domain_face_ranges():
    mesh = load_native_sl_avatar("female")

    assert not mesh.profile.is_procedural_proxy
    assert set(mesh.domain_face_ranges) == {
        SkinUVDomain.HEAD.value,
        SkinUVDomain.UPPER_BODY.value,
        SkinUVDomain.LOWER_BODY.value,
    }
    ranges = [
        mesh.domain_face_ranges[domain.value]
        for domain in (SkinUVDomain.HEAD, SkinUVDomain.UPPER_BODY, SkinUVDomain.LOWER_BODY)
    ]
    assert ranges[0][0] == 0
    assert ranges[0][1] == ranges[1][0]
    assert ranges[1][1] == ranges[2][0]
    assert ranges[2][1] == len(mesh.faces)
