"""M4.2 automated tests for SL DAE/OBJ import, UV calibration, manifest, and ProviderRegistry."""

from __future__ import annotations

import sys
from pathlib import Path

from fastapi.testclient import TestClient
from PySide6.QtWidgets import QApplication

from slskin_client.ui.uv_calibration_panel import UVCalibrationWidget
from slskin_cloud.app import app
from slskin_cloud.engine.provider_registry import (
    ProviderConfig,
    ProviderNotConfiguredError,
    ProviderRegistry,
)
from slskin_core.asset_manifest import create_default_asset_manifest, verify_asset_sha256
from slskin_core.mesh_importer import SLMeshProfile, import_sl_mesh
from slskin_core.uv_regions import UVRegionProfile, get_default_uv_profile

_SAMPLE_OBJ = """
# Simple valid test mesh
g head_skin
usemtl sl_head_mat
v 0.0 0.0 0.0
v 1.0 0.0 0.0
v 0.5 1.0 0.0
vt 0.2 0.2
vt 0.8 0.2
vt 0.5 0.8
vn 0.0 0.0 1.0
f 1/1/1 2/2/1 3/3/1
"""

_SAMPLE_DAE = """<?xml version="1.0" encoding="utf-8"?>
<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">
  <library_geometries>
    <geometry id="HeadMesh" name="HeadMesh">
      <mesh>
        <source id="pos">
          <float_array id="pos-arr" count="9">0 0 0 1 0 0 0.5 1 0</float_array>
          <technique_common>
            <accessor source="#pos-arr" count="3" stride="3">
              <param name="X" type="float"/>
              <param name="Y" type="float"/>
              <param name="Z" type="float"/>
            </accessor>
          </technique_common>
        </source>
        <source id="uv">
          <float_array id="uv-arr" count="6">0.1 0.1 0.9 0.1 0.5 0.9</float_array>
          <technique_common>
            <accessor source="#uv-arr" count="3" stride="2">
              <param name="S" type="float"/><param name="T" type="float"/>
            </accessor>
          </technique_common>
        </source>
        <vertices id="verts"><input semantic="POSITION" source="#pos"/></vertices>
        <triangles material="sl_head_mat" count="1">
          <input semantic="VERTEX" source="#verts" offset="0"/>
          <input semantic="TEXCOORD" source="#uv" offset="1"/>
          <p>0 0 1 1 2 2</p>
        </triangles>
      </mesh>
    </geometry>
  </library_geometries>
</COLLADA>
"""


def test_obj_and_dae_import_and_profile_serialization(tmp_path: Path) -> None:
    obj_path = tmp_path / "test_head.obj"
    dae_path = tmp_path / "test_head.dae"
    obj_path.write_text(_SAMPLE_OBJ, encoding="utf-8")
    dae_path.write_text(_SAMPLE_DAE, encoding="utf-8")

    obj_mesh = import_sl_mesh(obj_path, license_type="sl_official", version="1.1.0")
    assert obj_mesh.profile.source_format == "obj"
    assert obj_mesh.profile.is_procedural_proxy is False
    assert obj_mesh.profile.validation.is_valid is True
    assert obj_mesh.profile.validation.face_count == 1
    assert "sl_head_mat" in obj_mesh.material_groups

    dae_mesh = import_sl_mesh(dae_path, license_type="third_party_bento")
    assert dae_mesh.profile.source_format == "dae"
    assert dae_mesh.profile.validation.is_valid is True
    assert dae_mesh.profile.validation.has_uvs is True
    assert verify_asset_sha256(dae_path, dae_mesh.profile.source_sha256) is True

    restored = SLMeshProfile.model_validate_json(dae_mesh.profile.model_dump_json())
    assert restored.source_sha256 == dae_mesh.profile.source_sha256


def test_invalid_mesh_and_oob_uv_detection(tmp_path: Path) -> None:
    bad_ext = tmp_path / "bad.fbx"
    bad_ext.write_text("dummy", encoding="utf-8")
    try:
        import_sl_mesh(bad_ext)
        raise AssertionError("Expected ValueError for unsupported format")
    except ValueError as exc:
        assert "Unsupported SL mesh format" in str(exc)

    oob_obj = tmp_path / "oob.obj"
    oob_obj.write_text(
        "v 0 0 0\nv 0 0 0\nv 0 0 0\nvt 1.5 -0.2\nvt 0.5 0.5\nvt 0.2 0.2\nf 1/1 2/2 3/3\n",
        encoding="utf-8",
    )
    res = import_sl_mesh(oob_obj)
    assert res.profile.validation.invalid_triangle_count == 1
    assert res.profile.validation.out_of_bounds_uv_count >= 1
    assert res.profile.validation.is_valid is False


def test_uv_calibration_unverified_left_right_overlap_and_save(tmp_path: Path) -> None:
    p1 = get_default_uv_profile("sl_standard_v1")
    p2 = get_default_uv_profile("sl_bento_alt_v1")

    # All uncalibrated regions start as UNVERIFIED
    assert all(r.calibration_status == "UNVERIFIED" for r in p1.regions.values())

    # Left/right independent calibration
    p1.set_region_polygon("left_eye_area", [(0.1, 0.5), (0.3, 0.5), (0.3, 0.7), (0.1, 0.7)])
    assert p1.get_region("left_eye_area").calibration_status == "CALIBRATED"
    assert p1.get_region("right_eye_area").calibration_status == "UNVERIFIED"
    # Profile isolation: p2 unaffected
    assert p2.get_region("left_eye_area").calibration_status == "UNVERIFIED"

    # Overlap detection
    p1.set_region_polygon("left_cheek", [(0.1, 0.5), (0.3, 0.5), (0.3, 0.7), (0.1, 0.7)])
    overlaps = p1.detect_region_overlaps()
    assert ("left_eye_area", "left_cheek") in overlaps or (
        "left_cheek",
        "left_eye_area",
    ) in overlaps

    saved = p1.save_profile(tmp_path / "calibrated_profile.json")
    loaded = UVRegionProfile.load_profile(saved)
    assert loaded.get_region("left_eye_area").calibration_status == "CALIBRATED"


def test_manifest_and_provider_not_configured() -> None:
    manifest = create_default_asset_manifest()
    assert len(manifest.entries) == 2
    assert all(not e.present_locally for e in manifest.entries)

    reg = ProviderRegistry()
    try:
        reg.get_active_provider()
        raise AssertionError("Expected ProviderNotConfiguredError")
    except ProviderNotConfiguredError as exc:
        assert exc.code == "PROVIDER_NOT_CONFIGURED"

    client = TestClient(app)
    resp = client.get("/v1/providers")
    assert resp.status_code == 200
    assert resp.json()["status"] == "PROVIDER_NOT_CONFIGURED"

    # Registering an explicit config works cleanly
    reg.register(
        ProviderConfig(
            provider_id="example-vendor",
            official_docs_url="https://docs.example.com",
            model_id="vendor-inpaint-v1",
            response_parser_id="example_parser",
        ),
        set_active=True,
    )
    assert reg.get_active_provider().provider_id == "example-vendor"


def test_uv_calibration_widget_loads_mesh_and_calibrates(tmp_path: Path) -> None:
    app_qt = QApplication.instance() or QApplication(sys.argv[:1])
    obj_path = tmp_path / "sl_custom_head.obj"
    obj_path.write_text(_SAMPLE_OBJ, encoding="utf-8")

    widget = UVCalibrationWidget()
    widget.show()
    profile = widget.load_mesh_file(str(obj_path))
    assert profile.name == "sl_custom_head"
    assert widget.active_profile.get_region("forehead").calibration_status == "UNVERIFIED"
    widget._on_polygon_calibrated([(0.3, 0.6), (0.7, 0.6), (0.7, 0.8), (0.3, 0.8)])
    assert widget.active_profile.get_region("forehead").calibration_status == "CALIBRATED"
    widget.close()
    app_qt.processEvents()
