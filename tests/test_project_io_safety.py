from __future__ import annotations

import json

import numpy as np
import pytest

from slskin_core.assets import create_default_appearance_state
from slskin_core.paint_engine import PaintEngine
from slskin_core.project_io import ProjectRecoveryError, load_project, save_project


def test_save_project_uses_immutable_generation_resource_paths(tmp_path):
    state = create_default_appearance_state()
    engine = PaintEngine(width=1024, height=1024)
    layer = state.texture_doc.paint_layers[0]
    first = np.zeros((1024, 1024, 4), dtype=np.uint8)
    first[..., 0] = 31
    first[..., 3] = 255
    engine.set_layer_buffer(layer.layer_id, first)

    save_project(tmp_path, state, engine)
    first_manifest = json.loads((tmp_path / "project.json").read_text(encoding="utf-8"))
    first_ref = first_manifest["texture_doc"]["paint_layers"][0]["raster_ref"]
    first_bytes = (tmp_path / first_ref).read_bytes()

    second = first.copy()
    second[..., 0] = 197
    engine.set_layer_buffer(layer.layer_id, second)
    save_project(tmp_path, state, engine)

    second_manifest = json.loads((tmp_path / "project.json").read_text(encoding="utf-8"))
    second_ref = second_manifest["texture_doc"]["paint_layers"][0]["raster_ref"]

    assert first_ref != second_ref
    assert (tmp_path / first_ref).read_bytes() == first_bytes
    assert (tmp_path / second_ref).is_file()


def test_load_project_rejects_resource_path_traversal(tmp_path):
    state = create_default_appearance_state()
    layer = state.texture_doc.paint_layers[0]
    layer.raster_ref = "../../outside.png"
    (tmp_path / "project.json").write_text(
        state.model_dump_json(indent=2), encoding="utf-8"
    )

    with pytest.raises(ProjectRecoveryError, match="超出项目目录"):
        load_project(tmp_path)


def test_load_project_does_not_silently_replace_missing_layer_with_blank(tmp_path):
    state = create_default_appearance_state()
    layer = state.texture_doc.paint_layers[0]
    layer.raster_ref = "layers/missing.png"
    (tmp_path / "project.json").write_text(
        state.model_dump_json(indent=2), encoding="utf-8"
    )

    with pytest.raises(ProjectRecoveryError, match="图层资源缺失"):
        load_project(tmp_path)
