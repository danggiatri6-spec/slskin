from types import SimpleNamespace

from slskin_core.photo2skin.photo2skin_pipeline import Photo2SkinPipeline


def _mesh(source_format: str, name: str):
    return SimpleNamespace(profile=SimpleNamespace(source_format=source_format, name=name))


def test_official_sl_llm_mesh_uses_standard_native_uv_without_manual_calibration():
    pipeline = Photo2SkinPipeline(head_mesh=_mesh("llm", "sl_native_female"))

    assert pipeline.uses_native_sl_uv is True
    assert pipeline.mesh_calibration is None


def test_custom_imported_mesh_still_requires_mesh_specific_calibration():
    pipeline = Photo2SkinPipeline(head_mesh=_mesh("dae", "custom_head"))

    assert pipeline.uses_native_sl_uv is False
