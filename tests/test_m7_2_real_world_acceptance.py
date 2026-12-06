"""M7.2 Windows Release Candidate Real-World Acceptance Tests."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from PySide6.QtWidgets import QApplication

import slskin_core.runtime_paths as runtime_paths
from slskin_client.ui.main_window import MainWindow
from slskin_core.assets import create_default_appearance_state
from slskin_core.creator import BrushToolType, TextureDocument, UVCoordinate2D
from slskin_core.paint_engine import PaintEngine
from slskin_core.project_io import ProjectRecoveryError, load_project, save_project

ARTIFACT_DIR = Path(
    r"C:\Users\Administrator\.gemini\antigravity\brain\f2b38097-6906-49f6-a4d8-393d89b790ce"
)


def test_m7_2_desktop_full_14_step_workflow_and_screenshots(tmp_path: Path) -> None:
    app = QApplication.instance() or QApplication(sys.argv[:1])

    # 1. Launch SLSkin
    win = MainWindow()
    win.resize(1280, 760)
    win.show()
    app.processEvents()
    ws = win.creator_ws

    # 2. New Creator project
    ws.create_template_project()

    # 3. Import test texture
    tex_path = tmp_path / "skin_import.png"
    Image.new("RGBA", (256, 256), (208, 165, 140, 255)).save(tex_path)
    ws.import_skin_texture(str(tex_path))

    # 4. New layer
    doc = ws._session.texture_doc
    new_layer = doc.add_paint_layer("M7.2 Custom Layer")
    ws.layer_panel.bind_document(doc)
    ws.layer_panel.refresh(select_id=new_layer.layer_id)
    ws._session.active_paint_layer_id = new_layer.layer_id

    # 5. Paint with brush
    ws._on_paint_tool_selected(BrushToolType.BRUSH)
    ws._on_2d_stroke_started(UVCoordinate2D(u=0.35, v=0.35))
    ws._on_2d_stroke_moved(UVCoordinate2D(u=0.65, v=0.35))
    ws._on_stroke_ended()

    # 6. Erase with eraser
    ws._on_paint_tool_selected(BrushToolType.ERASER)
    ws._on_2d_stroke_started(UVCoordinate2D(u=0.50, v=0.35))
    ws._on_stroke_ended()

    # 7. Change layer opacity
    doc.set_layer_opacity(new_layer.layer_id, 0.5)
    ws._refresh_composited_textures()

    # 8. Selection & Protection Mask
    ws._on_selection_action(
        "polygon",
        [
            UVCoordinate2D(u=0.25, v=0.25),
            UVCoordinate2D(u=0.75, v=0.25),
            UVCoordinate2D(u=0.75, v=0.75),
            UVCoordinate2D(u=0.25, v=0.75),
        ],
    )
    ws.ai_panel.prot_landmarks.setChecked(True)
    ws._sync_selection_overlays()

    # 9. Save project + BEFORE screenshot
    proj_dir = tmp_path / "m7_2_project"
    save_project(proj_dir, ws._session.state, ws._session.paint_engine)
    if ARTIFACT_DIR.exists():
        win.grab().save(str(ARTIFACT_DIR / "m7_2_before_save.png"))

    expected_buf = ws._session.paint_engine.get_layer_buffer(new_layer.layer_id).copy()

    # 10. Completely close program
    win.close()
    app.processEvents()

    # 11. Reopen program & reload project
    win2 = MainWindow()
    win2.resize(1280, 760)
    win2.show()
    loaded_state, loaded_pe = load_project(proj_dir)
    win2.session.history.commit(loaded_state, summary="Reloaded M7.2 project")
    win2.session.paint_engine = loaded_pe
    win2.creator_ws.refresh_from_session()
    app.processEvents()

    # 12. Verify texture, layers, opacity, selection, history + AFTER screenshot
    reloaded_layer = next(
        lyr for lyr in win2.session.texture_doc.paint_layers if lyr.layer_id == new_layer.layer_id
    )
    assert reloaded_layer.opacity == 0.5
    assert win2.session.texture_doc.active_selection is not None
    assert np.array_equal(loaded_pe.get_layer_buffer(new_layer.layer_id), expected_buf)
    if ARTIFACT_DIR.exists():
        win2.grab().save(str(ARTIFACT_DIR / "m7_2_after_reload.png"))

    # 13. Export PNG & TGA
    out_dir = tmp_path / "exports"
    for fmt in ("PNG", "TGA"):
        win2.creator_ws._on_export_sl_texture(
            {
                "output_dir": str(out_dir),
                "format": fmt,
                "resolution": 1024,
                "color_mode": "RGBA",
                "padding_px": 8,
            }
        )

    # 14. Verify exported PNG/TGA files
    pngs = list(out_dir.glob("*.png"))
    tgas = list(out_dir.glob("*.tga"))
    assert len(pngs) == 1 and len(tgas) == 1
    assert Image.open(pngs[0]).size == (1024, 1024)
    assert tgas[0].stat().st_size > 1024 * 1024
    win2.close()


def test_m7_2_crash_recovery_leftover_tmp_disk_failure_and_corrupted_backup(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    state = create_default_appearance_state("Crash Recovery Test")
    doc = TextureDocument.with_default_templates()
    state.texture_doc = doc
    pe = PaintEngine(width=256, height=256)

    proj_dir = tmp_path / "crash_proj"
    save_project(proj_dir, state, pe)
    save_project(proj_dir, state, pe)  # creates .bak
    original_content = (proj_dir / "project.json").read_text(encoding="utf-8")

    # Leftover .tmp + corrupted main -> recovers from .bak and cleans .tmp
    (proj_dir / "project.json.tmp").write_text("{partial", encoding="utf-8")
    (proj_dir / "project.json").write_text("{corrupt_main", encoding="utf-8")
    loaded_state, _ = load_project(proj_dir)
    assert loaded_state.project_name == "Crash Recovery Test"
    assert not (proj_dir / "project.json.tmp").exists()

    # Restore valid primary then simulate disk write failure during save
    (proj_dir / "project.json").write_text(original_content, encoding="utf-8")

    def fail_replace(src: Path, dst: Path) -> None:
        raise OSError("Simulated disk full")

    monkeypatch.setattr(os, "replace", fail_replace)
    with pytest.raises(OSError, match="Simulated disk full"):
        save_project(proj_dir, state, pe)
    assert (proj_dir / "project.json").read_text(encoding="utf-8") == original_content

    # Both primary and backup corrupted -> raises explicit ProjectRecoveryError, never overwrites
    monkeypatch.undo()
    (proj_dir / "project.json").write_text("{bad1", encoding="utf-8")
    (proj_dir / "project.json.bak").write_text("{bad2", encoding="utf-8")
    with pytest.raises(ProjectRecoveryError, match="已保留原始文件未覆盖"):
        load_project(proj_dir)
    assert (proj_dir / "project.json").read_text(encoding="utf-8") == "{bad1"


def test_m7_2_portable_and_install_modes_no_confusion(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    install_dir = tmp_path / "ProgramFiles_SLSkin"
    install_dir.mkdir()
    monkeypatch.setattr(runtime_paths, "get_install_dir", lambda: install_dir)
    monkeypatch.delenv("SLSKIN_DATA_DIR", raising=False)
    monkeypatch.delenv("SLSKIN_CONFIG_DIR", raising=False)

    # 1. Standard install mode (%LOCALAPPDATA% & %APPDATA%)
    monkeypatch.delenv("SLSKIN_PORTABLE", raising=False)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "LocalAppData"))
    monkeypatch.setenv("APPDATA", str(tmp_path / "RoamingAppData"))
    assert runtime_paths.is_portable_mode() is False
    assert runtime_paths.get_user_data_dir() == tmp_path / "LocalAppData" / "SLSkin" / "data"
    assert runtime_paths.get_user_config_dir() == tmp_path / "RoamingAppData" / "SLSkin" / "config"

    # 2. portable.flag mode
    (install_dir / "portable.flag").write_text("", encoding="utf-8")
    assert runtime_paths.is_portable_mode() is True
    assert runtime_paths.get_user_data_dir() == install_dir / "user_data"
    assert runtime_paths.get_user_config_dir() == install_dir / "user_config"

    # 3. SLSKIN_PORTABLE=1 mode
    (install_dir / "portable.flag").unlink()
    monkeypatch.setenv("SLSKIN_PORTABLE", "1")
    assert runtime_paths.is_portable_mode() is True
    assert runtime_paths.get_user_data_dir() == install_dir / "user_data"


def test_m7_2_security_dist_and_exception_sanitization() -> None:
    root = Path(__file__).resolve().parents[1]
    dist_dir = root / "dist" / "slskin-studio"
    if dist_dir.exists():
        assert not (dist_dir / ".env").exists()
        assert not (dist_dir / "_internal" / "tests").exists()
        assert not (dist_dir / "_internal" / "pytest").exists()

    err_msg = runtime_paths.sanitize_log_message(
        "RuntimeError: failed with Authorization: Bearer sk-prod9876543210xyz"
    )
    assert "sk-prod" not in err_msg
    assert "[REDACTED_CREDENTIAL]" in err_msg


def test_m7_2_builtin_female_and_male_sl_avatars_and_ui_switch(tmp_path: Path) -> None:
    from slskin_core.builtin_avatars import generate_builtin_sl_avatar
    from slskin_core.sl_export.dae_exporter import export_bento_dae

    female = generate_builtin_sl_avatar("female")
    male = generate_builtin_sl_avatar("male")
    assert female.profile.is_procedural_proxy is False
    assert male.profile.is_procedural_proxy is False
    assert female.profile.source_format == "llm"
    assert len(female.positions) == 4320
    # Male shoulders/width are noticeably broader than female
    assert float(np.max(male.positions[:, 0])) > float(np.max(female.positions[:, 0]))

    _, f_rep = export_bento_dae(female, tmp_path / "female.dae")
    _, m_rep = export_bento_dae(male, tmp_path / "male.dae")
    assert f_rep.dae_self_check_passed is True
    assert m_rep.dae_self_check_passed is True

    _ = QApplication.instance() or QApplication(sys.argv[:1])
    win = MainWindow()
    ws = win.creator_ws
    assert ws._session.active_mesh.profile.name == "sl_native_female"
    ws.body_preset_combo.setCurrentIndex(1)
    assert ws._session.active_mesh.profile.name == "sl_native_male"
    win.close()


def test_m7_2_separate_head_upper_lower_skin_import_and_3d_domains(tmp_path: Path) -> None:
    from slskin_core.assets import SkinUVDomain

    _ = QApplication.instance() or QApplication(sys.argv[:1])
    win = MainWindow()
    ws = win.creator_ws
    assert ws.texture_editor.import_domain_skin_btn.isEnabled() is True

    colors = {
        SkinUVDomain.HEAD: (230, 180, 155, 255),
        SkinUVDomain.UPPER_BODY: (185, 135, 115, 255),
        SkinUVDomain.LOWER_BODY: (145, 105, 90, 255),
    }
    for dom, rgba in colors.items():
        p = tmp_path / f"{dom.value}.png"
        Image.new("RGBA", (128, 128), rgba).save(p)
        ws.import_skin_texture(str(p), domain=dom)

    head_px = np.array(ws._session.get_preview_texture(SkinUVDomain.HEAD))[64, 64]
    upper_px = np.array(ws._session.get_preview_texture(SkinUVDomain.UPPER_BODY))[64, 64]
    lower_px = np.array(ws._session.get_preview_texture(SkinUVDomain.LOWER_BODY))[64, 64]
    assert tuple(int(c) for c in head_px) == colors[SkinUVDomain.HEAD]
    assert tuple(int(c) for c in upper_px) == colors[SkinUVDomain.UPPER_BODY]
    assert tuple(int(c) for c in lower_px) == colors[SkinUVDomain.LOWER_BODY]
    assert set(ws.viewport._domain_face_ranges.keys()) == {"head", "upper_body", "lower_body"}
    win.close()


def test_m7_2_photo2skin_preserves_upper_lower_and_aligns_sl_head_uv(tmp_path: Path) -> None:
    from PIL import ImageDraw

    from slskin_core.assets import SkinUVDomain

    _ = QApplication.instance() or QApplication(sys.argv[:1])
    win = MainWindow()
    ws = win.creator_ws
    p2s = win.photo2skin_ws

    # Import distinct base textures for Head, Upper Body, and Lower Body
    base_colors = {
        SkinUVDomain.HEAD: (225, 180, 155, 255),
        SkinUVDomain.UPPER_BODY: (170, 125, 105, 255),
        SkinUVDomain.LOWER_BODY: (130, 95, 80, 255),
    }
    for dom, rgba in base_colors.items():
        p = tmp_path / f"base_{dom.value}.png"
        Image.new("RGBA", (256, 256), rgba).save(p)
        ws.import_skin_texture(str(p), domain=dom)

    # Construct synthetic front portrait on a dark background with crisp dark eyes & red lips
    photo = Image.new("RGB", (512, 512), (20, 22, 28))
    draw = ImageDraw.Draw(photo)
    # Face oval centered at (256, 256)
    draw.ellipse((136, 96, 376, 416), fill=(215, 165, 138))
    # Dark eyebrows & eyes
    draw.rectangle((176, 184, 226, 196), fill=(38, 26, 22))
    draw.rectangle((286, 184, 336, 196), fill=(38, 26, 22))
    draw.ellipse((182, 206, 222, 226), fill=(32, 22, 20))
    draw.ellipse((290, 206, 330, 226), fill=(32, 22, 20))
    # Nose bridge shadow
    draw.rectangle((248, 232, 264, 286), fill=(182, 132, 108))
    # Red lips
    draw.ellipse((218, 322, 294, 346), fill=(168, 58, 62))

    photo_path = tmp_path / "portrait_front.png"
    photo.save(photo_path)
    p2s.add_photo_file(str(photo_path))
    p2s._on_prepare_project()

    # Upper & Lower base textures must NOT disappear
    upper_px = np.array(win.session.get_preview_texture(SkinUVDomain.UPPER_BODY))[64, 64]
    lower_px = np.array(win.session.get_preview_texture(SkinUVDomain.LOWER_BODY))[64, 64]
    assert tuple(int(c) for c in upper_px) == base_colors[SkinUVDomain.UPPER_BODY]
    assert tuple(int(c) for c in lower_px) == base_colors[SkinUVDomain.LOWER_BODY]

    # Head UV layout checks (eyes ~ y=0.222, lips ~ y=0.403, ears/neck y > 0.65)
    head_arr = np.array(win.session.get_preview_texture(SkinUVDomain.HEAD))
    h, w, _ = head_arr.shape

    # Ears and non-face corners remain untouched base texture color
    ear_px = head_arr[int(0.70 * h), int(0.12 * w)]
    corner_px = head_arr[int(0.94 * h), int(0.50 * w)]
    assert tuple(int(c) for c in ear_px) == base_colors[SkinUVDomain.HEAD]
    assert tuple(int(c) for c in corner_px) == base_colors[SkinUVDomain.HEAD]

    # Cheek skin stays bright while eye patch around u=0.364, y=0.222 retains dark contrast
    cheek_patch = head_arr[int(0.30 * h) : int(0.34 * h), int(0.28 * w) : int(0.34 * w), :3]
    eye_patch = head_arr[int(0.18 * h) : int(0.26 * h), int(0.32 * w) : int(0.41 * w), :3]
    assert float(eye_patch.min()) < float(cheek_patch.mean()) - 45.0

    # Lip patch around u=0.50, y=0.403 retains warmer red tint than cheek
    lip_patch = head_arr[int(0.37 * h) : int(0.44 * h), int(0.44 * w) : int(0.56 * w), :3].astype(
        np.float32
    )
    cheek_f = cheek_patch.astype(np.float32)
    lip_redness = float((lip_patch[..., 0] - lip_patch[..., 1]).max())
    cheek_redness = float((cheek_f[..., 0] - cheek_f[..., 1]).mean())
    assert lip_redness > cheek_redness + 15.0

    win.close()
