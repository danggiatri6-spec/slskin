from __future__ import annotations

import numpy as np
import pytest

from slskin_core.mesh.llm_importer import LLMMorphData, parse_llm_file
from slskin_core.morph.llm_morph_adapter import (
    build_llm_morph_target,
    sl_zup_deltas_to_viewer_yup,
)


def test_sparse_llm_morph_expands_and_converts_displacements() -> None:
    morph = LLMMorphData(
        name="Eye_Spread",
        vertex_indices=np.array([1, 3], dtype=np.int32),
        coords_delta=np.array([[1, 2, 3], [-1, -2, -3]], dtype=np.float32),
        normals_delta=np.zeros((2, 3), dtype=np.float32),
    )
    target = build_llm_morph_target(
        morph,
        vertex_count=5,
        mesh_profile_id="native-head-hash",
        min_weight=-2.0,
        max_weight=2.0,
    )
    assert target.metadata.is_official_sl_morph is True
    assert target.metadata.morph_id == "sl_llm:Eye_Spread"
    assert target.vertex_mask.tolist() == [0, 1, 0, 1, 0]
    assert np.allclose(target.delta_positions[1], [-2, 3, 1])
    assert np.allclose(target.delta_positions[3], [2, -3, -1])
    assert np.allclose(target.delta_positions[[0, 2, 4]], 0)


def test_sl_displacement_conversion_does_not_add_position_offset() -> None:
    result = sl_zup_deltas_to_viewer_yup(np.array([[0.0, 0.0, 1.0]], dtype=np.float32))
    assert np.allclose(result, [[0.0, 1.0, 0.0]])


@pytest.mark.parametrize(
    "indices,deltas",
    [
        (np.array([0, 0]), np.zeros((2, 3), dtype=np.float32)),
        (np.array([4]), np.zeros((1, 3), dtype=np.float32)),
        (np.array([0]), np.array([[np.nan, 0, 0]], dtype=np.float32)),
    ],
)
def test_sparse_llm_morph_rejects_invalid_records(
    indices: np.ndarray, deltas: np.ndarray
) -> None:
    morph = LLMMorphData("BadMorph", indices, deltas, np.zeros_like(deltas))
    with pytest.raises(ValueError):
        build_llm_morph_target(
            morph,
            vertex_count=4,
            mesh_profile_id="mesh",
            min_weight=-1.0,
            max_weight=1.0,
        )


def test_bundled_head_llm_morph_records_are_convertible() -> None:
    from pathlib import Path

    asset = (
        Path(__file__).parents[1]
        / "src"
        / "slskin_core"
        / "sl_native_assets"
        / "avatar_head.llm"
    )
    raw = parse_llm_file(asset)
    assert len(raw.positions) > 0
    assert raw.morphs
    morph = next(iter(raw.morphs.values()))
    target = build_llm_morph_target(
        morph,
        vertex_count=len(raw.positions),
        mesh_profile_id=raw.sha256,
        min_weight=-1.0,
        max_weight=1.0,
    )
    assert target.delta_positions.shape == raw.positions.shape
    assert target.vertex_mask.shape == (len(raw.positions),)
