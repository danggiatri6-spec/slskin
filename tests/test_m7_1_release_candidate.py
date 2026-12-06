"""M7.1 Windows Release Candidate tests: runtime paths, security, and crash recovery."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from slskin_core.assets import ProtectionRegion, SkinUVDomain, create_default_appearance_state
from slskin_core.creator import (
    BrushSettings,
    PaintStroke,
    SelectionMask,
    TextureDocument,
    UVCoordinate2D,
)
from slskin_core.history import HistoryDAG
from slskin_core.paint_engine import PaintEngine
from slskin_core.project_io import load_project, save_project
from slskin_core.runtime_paths import (
    get_install_dir,
    get_resource_root,
    get_user_config_dir,
    get_user_data_dir,
    is_frozen,
    is_portable_mode,
    sanitize_log_message,
)


def test_m7_1_runtime_paths_portable_install_and_log_sanitization(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    assert is_frozen() is False
    assert get_install_dir().exists()
    assert get_resource_root().exists()

    # Standard install mode separates user data from install dir
    monkeypatch.delenv("SLSKIN_PORTABLE", raising=False)
    monkeypatch.setenv("SLSKIN_DATA_DIR", str(tmp_path / "appdata_data"))
    monkeypatch.setenv("SLSKIN_CONFIG_DIR", str(tmp_path / "appdata_cfg"))
    assert is_portable_mode() is False
    assert get_user_data_dir() != get_install_dir()
    assert get_user_config_dir() != get_install_dir()

    # Portable mode flag
    monkeypatch.delenv("SLSKIN_DATA_DIR", raising=False)
    monkeypatch.setenv("SLSKIN_PORTABLE", "1")
    assert is_portable_mode() is True

    # Log sanitization strips secret tokens
    redacted = sanitize_log_message("Header Authorization: Bearer sk-live1234567890abcdef")
    assert "sk-live" not in redacted
    assert "[REDACTED_CREDENTIAL]" in redacted


def test_m7_1_project_recovery_layers_masks_brushes_ai_history_and_crash_backup(
    tmp_path: Path,
) -> None:
    state = create_default_appearance_state("M7.1 Recovery Project")
    doc = TextureDocument.with_default_templates()
    doc.active_selection = SelectionMask(
        mode="polygon",
        polygon_uv=[
            UVCoordinate2D(u=0.2, v=0.2),
            UVCoordinate2D(u=0.8, v=0.2),
            UVCoordinate2D(u=0.8, v=0.8),
            UVCoordinate2D(u=0.2, v=0.8),
        ],
    )
    doc.protection_masks.append(
        ProtectionRegion(region_id="nose_ala", name="Nose Ala", domain=SkinUVDomain.HEAD)
    )
    state.texture_doc = doc

    brush = BrushSettings(size_px=36.0, opacity=0.75, hardness=0.5, color_rgba=(180, 120, 95, 255))
    doc.paint_layers[1].strokes.append(
        PaintStroke(
            layer_id=doc.paint_layers[1].layer_id,
            uv_domain=SkinUVDomain.HEAD,
            brush=brush,
            points_2d=[UVCoordinate2D(u=0.5, v=0.5)],
        )
    )

    pe = PaintEngine(width=1024, height=1024)
    pe.set_layer_buffer(
        doc.paint_layers[1].layer_id,
        np.full((1024, 1024, 4), (210, 165, 140, 220), dtype=np.uint8),
    )

    dag = HistoryDAG(state)
    rev = dag.commit(
        state, summary="AI Edit Round 1", source="cloud_ai", prompt="Reduce fine lines"
    )
    state.conversation_context.append(
        {"revision_id": rev.revision_id, "prompt": "Reduce fine lines"}
    )

    proj_dir = tmp_path / "proj"
    save_project(proj_dir, state, pe)
    # Second save creates project.json.bak
    save_project(proj_dir, state, pe)
    assert (proj_dir / "project.json.bak").exists()

    # Verify no API key is persisted in project.json
    raw_json = (proj_dir / "project.json").read_text(encoding="utf-8")
    assert "SLSKIN_OPENAI_API_KEY" not in raw_json
    assert "sk-" not in raw_json

    # Simulate crash corruption of project.json -> fallback to project.json.bak
    (proj_dir / "project.json").write_text("{corrupted_json", encoding="utf-8")
    loaded_state, loaded_pe = load_project(proj_dir)
    assert loaded_state.project_name == "M7.1 Recovery Project"
    assert loaded_state.texture_doc.paint_layers[1].strokes[0].brush.size_px == 36.0
    assert len(loaded_state.conversation_context) == 1
    assert loaded_state.texture_doc.active_selection is not None
    assert len(loaded_state.texture_doc.protection_masks) == 1
    assert np.array_equal(
        loaded_pe.get_layer_buffer(doc.paint_layers[1].layer_id),
        pe.get_layer_buffer(doc.paint_layers[1].layer_id),
    )


def test_m7_1_security_no_env_or_live_keys_in_packaging_and_src() -> None:
    root = Path(__file__).resolve().parents[1]
    assert not (root / ".env").exists()
    spec_text = (root / "packaging" / "slskin_client.spec").read_text(encoding="utf-8")
    assert ".env" not in spec_text or "excludes" in spec_text
    assert os.environ.get("SLSKIN_OPENAI_API_KEY", "") == ""



def test_photo2skin_ml_model_is_included_in_standalone_build() -> None:
    root = Path(__file__).resolve().parents[1]
    pyproject = (root / "pyproject.toml").read_text(encoding="utf-8")
    spec = (root / "packaging" / "slskin_client.spec").read_text(encoding="utf-8")
    workflow = (root / ".github" / "workflows" / "build-windows.yml").read_text(
        encoding="utf-8"
    )
    detector = (
        root / "src" / "slskin_core" / "photo2skin" / "mediapipe_landmark_detector.py"
    ).read_text(encoding="utf-8")

    assert '"mediapipe==1.2.3"' in pyproject
    assert 'collect_all("mediapipe")' in spec
    assert '("assets/face_landmarker.task", "models")' in spec
    assert "face_landmarker.task" in workflow
    assert 'get_resource_root() / "models" / "face_landmarker.task"' in detector
