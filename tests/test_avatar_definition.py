from __future__ import annotations

from pathlib import Path

import pytest

from slskin_core.avatar_definition import parse_avatar_definition


ASSET = (
    Path(__file__).parents[1]
    / "src"
    / "slskin_core"
    / "sl_native_assets"
    / "avatar_lad.xml"
)


def test_bundled_avatar_definition_exposes_real_face_parameters() -> None:
    definition = parse_avatar_definition(ASSET)
    assert len(definition.parameters) > 500
    by_name = definition.by_name()
    assert "Eye_Spread" in by_name
    assert by_name["Eye_Spread"].minimum == -2.0
    assert by_name["Eye_Spread"].maximum == 2.0
    assert "Nose_Big_Out" in by_name
    assert any(
        effect.bone_name.startswith("mFace")
        for effect in by_name["Nose_Big_Out"].bone_effects
    )
    assert len(definition.face_shape_parameters) > 0


def test_avatar_definition_rejects_invalid_ranges(tmp_path: Path) -> None:
    path = tmp_path / "avatar_lad.xml"
    path.write_text(
        '<linden_avatar><param id="1" name="Bad" value_min="2" value_max="1" /></linden_avatar>',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Invalid value range"):
        parse_avatar_definition(path)


def test_avatar_definition_rejects_duplicate_ids(tmp_path: Path) -> None:
    path = tmp_path / "avatar_lad.xml"
    path.write_text(
        '<linden_avatar><param id="1" name="A" /><param id="1" name="B" /></linden_avatar>',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Duplicate avatar parameter id"):
        parse_avatar_definition(path)
