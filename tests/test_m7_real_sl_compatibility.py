"""M7.0 Real Second Life Asset Compatibility Validation Tests."""

from __future__ import annotations

import json
import os
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from slskin_client.session import ProjectSession
from slskin_core.assets import SkinUVDomain
from slskin_core.bento.skeleton_validator import validate_skeleton
from slskin_core.bento.weight_processor import process_skin_weights
from slskin_core.mesh.mesh_importer import import_sl_mesh
from slskin_core.morph.ai_morph import validate_morph_deformation
from slskin_core.morph.morph_engine import MorphEngine
from slskin_core.morph.morph_target import VertexMorphTarget
from slskin_core.sl_export.viewer_package import export_viewer_upload_package
from slskin_core.test_assets import generate_test_uv_texture
from slskin_core.uv import UVCalibrationProfile, UVIslandDetector, UVProfileRegistry


def test_m7_viewer_export_package_readiness(tmp_path: Path) -> None:
    """Verify independent COLLADA 1.4.1 + PNG/TGA + Manifest export bundle."""
    session = ProjectSession()
    mesh = session.active_mesh
    assert mesh.profile.is_procedural_proxy is True

    textures = {SkinUVDomain.HEAD: generate_test_uv_texture(SkinUVDomain.HEAD, size=256)}
    manifest = export_viewer_upload_package(
        mesh, textures, tmp_path, package_name="m7_bundle", texture_resolution=1024
    )
    bundle_dir = Path(manifest.package_dir)
    assert (bundle_dir / manifest.dae_file).exists()
    assert any(f.endswith(".png") for f in manifest.texture_files)
    assert any(f.endswith(".tga") for f in manifest.texture_files)
    for fname in manifest.texture_files:
        assert (bundle_dir / fname).exists()
    assert (bundle_dir / "export_manifest.json").exists()

    # Honest flags: procedural proxy & no live SL Viewer upload
    assert manifest.is_procedural_proxy is True
    assert manifest.sl_viewer_import_verified is False
    assert manifest.dae_report.dae_self_check_passed is True

    # Verify COLLADA 1.4.1 XML structure directly
    tree = ET.parse(bundle_dir / manifest.dae_file)
    root = tree.getroot()
    assert root.attrib.get("version") == "1.4.1"
    ns = {"c": root.tag.split("}")[0].strip("{")} if "}" in root.tag else {}
    up_axis = root.find(".//c:up_axis", ns) if ns else root.find(".//up_axis")
    assert up_axis is not None and up_axis.text == "Z_UP"
    unit = root.find(".//c:unit", ns) if ns else root.find(".//unit")
    assert unit is not None and unit.attrib.get("name") == "meter"

    parsed_manifest = json.loads((bundle_dir / "export_manifest.json").read_text(encoding="utf-8"))
    assert parsed_manifest["sl_viewer_import_verified"] is False


def test_m7_real_sl_mesh_import_calibration_morph_and_export(tmp_path: Path) -> None:
    """Real licensed SL Bento .dae validation entrypoint (BLOCKED without external asset)."""
    env_path = os.environ.get("SLSKIN_REAL_SL_MESH_PATH", "").strip()
    default_path = Path("assets/sl_test_bento_head.dae")
    mesh_path = Path(env_path) if env_path else default_path

    if not mesh_path.exists():
        pytest.skip(
            "REAL_SL_MESH_TEST=BLOCKED: No licensed real SL Bento .dae asset provided. "
            "Set SLSKIN_REAL_SL_MESH_PATH or place asset at assets/sl_test_bento_head.dae."
        )

    # 1. Import & validate geometry, UVs, normals, materials, skeleton, and weights
    mesh = import_sl_mesh(mesh_path)
    assert mesh.profile.is_procedural_proxy is False
    assert len(mesh.positions) > 0 and len(mesh.faces) > 0
    assert mesh.profile.validation.has_uvs is True
    assert mesh.profile.validation.has_normals is True
    assert len(mesh.material_groups) > 0

    skel_rep = validate_skeleton(mesh.skeleton)
    assert skel_rep.is_valid is True
    _, weight_rep = process_skin_weights(
        mesh.skin_weights, mesh.skeleton, zero_weight_policy="assign_root"
    )
    assert weight_rep.is_valid is True

    islands = UVIslandDetector.detect_islands(mesh.uvs, mesh.faces)
    assert len(islands) > 0

    # 2. Head UV semantic region calibration + UVCalibrationProfile save/reload + SHA256
    reg = UVProfileRegistry()
    cal_prof = reg.create_unverified_for_mesh(mesh.profile.profile_id)
    cal_prof.regions["forehead"].verified = True
    prof_path = tmp_path / "calibrated_profile.json"
    cal_prof.save(prof_path)
    reloaded = UVCalibrationProfile.load(prof_path)
    assert reloaded.compute_sha256() == cal_prof.compute_sha256()
    assert mesh.profile.source_sha256 != ""

    # 3. Morph test on real SL mesh + quality check + Undo/Redo + save/reload
    engine = MorphEngine(mesh.positions, mesh.faces, mesh_profile_id=mesh.profile.profile_id)
    first_morph = next(iter(engine.registry.all_targets().values()))
    deformed = engine.set_weight(first_morph.metadata.morph_id, 0.3)
    m_rep = validate_morph_deformation(mesh.positions, deformed, mesh.faces)
    assert m_rep.is_valid is True
    engine.undo()
    assert np.allclose(engine.compute_positions(), mesh.positions)
    engine.redo()
    assert np.allclose(engine.compute_positions(), deformed)

    morph_dir = tmp_path / "morphs"
    first_morph.save(morph_dir)
    loaded_morph = VertexMorphTarget.load(morph_dir, first_morph.metadata.morph_id)
    assert loaded_morph.metadata.morph_id == first_morph.metadata.morph_id

    # 4. Export Viewer upload package for the real SL mesh
    textures = {SkinUVDomain.HEAD: generate_test_uv_texture(SkinUVDomain.HEAD, size=512)}
    manifest = export_viewer_upload_package(mesh, textures, tmp_path, package_name="real_sl_bundle")
    assert manifest.dae_report.dae_self_check_passed is True
    assert manifest.sl_viewer_import_verified is False
