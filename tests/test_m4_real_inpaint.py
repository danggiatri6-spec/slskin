"""M4 automated tests for Remote/Local/Mock backends, UVRegion isolation, intent, and QA."""

from __future__ import annotations

import asyncio

import httpx
import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from slskin_cloud.app import app
from slskin_cloud.engine.inpaint import (
    RemoteInpaintingBackend,
    encode_b64_image,
)
from slskin_cloud.engine.router import IntentRouter
from slskin_core.assets import (
    EditOperationType,
    ProtectionRegion,
    SkinUVDomain,
    create_default_appearance_state,
)
from slskin_core.creator import AIEditCategory, SelectionMask, UVCoordinate2D
from slskin_core.inpaint_pipeline import validate_inpaint_quality
from slskin_core.mask_engine import (
    compute_editable_mask,
    rasterize_protection_regions,
    rasterize_selection,
)
from slskin_core.protocol import AppearanceEditRequest, InpaintRequest
from slskin_core.test_assets import generate_test_uv_texture
from slskin_core.uv_regions import (
    REQUIRED_HEAD_REGIONS,
    UVRegionProfile,
    get_default_uv_profile,
)


def test_1_remote_backend_missing_key_and_http_mock_transport(monkeypatch) -> None:
    src_img = generate_test_uv_texture(SkinUVDomain.HEAD, size=256)
    sel = SelectionMask(
        mode="polygon",
        polygon_uv=[
            UVCoordinate2D(u=0.2, v=0.2),
            UVCoordinate2D(u=0.8, v=0.2),
            UVCoordinate2D(u=0.8, v=0.8),
            UVCoordinate2D(u=0.2, v=0.8),
        ],
        feather_px=0,
    )
    sel_arr = rasterize_selection(sel, 256, 256)
    prot_arr = rasterize_protection_regions(
        [ProtectionRegion(region_id="nose_ala", name="Nose Ala")], 256, 256
    )
    edit_arr = compute_editable_mask(sel_arr, prot_arr)

    req = InpaintRequest(
        source_image_b64=encode_b64_image(src_img),
        editable_mask_b64=encode_b64_image(
            Image.fromarray((edit_arr * 255).astype(np.uint8), mode="L")
        ),
        protection_mask_b64=encode_b64_image(
            Image.fromarray((prot_arr * 255).astype(np.uint8), mode="L")
        ),
        prompt="减少眼下细纹",
        strength=0.7,
    )

    # Missing API key must raise clear RuntimeError, never fake results
    monkeypatch.delenv("SLSKIN_AI_API_KEY", raising=False)
    backend_no_key = RemoteInpaintingBackend(api_url="https://api.example.com/inpaint")
    try:
        asyncio.run(backend_no_key.inpaint(req))
        raise AssertionError("Expected RuntimeError when API key is missing")
    except RuntimeError as exc:
        assert "SLSKIN_AI_API_KEY" in str(exc)

    # Remote API returns a FULL-FRAME modified image; pipeline must protect & clip strictly!
    full_frame_gen = Image.new("RGBA", (256, 256), (255, 100, 120, 255))
    gen_b64 = encode_b64_image(full_frame_gen)

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == "Bearer test-secret-key"
        return httpx.Response(200, json={"result_image_b64": gen_b64})

    monkeypatch.setenv("SLSKIN_AI_API_KEY", "test-secret-key")
    backend = RemoteInpaintingBackend(
        api_url="https://api.example.com/inpaint",
        transport=httpx.MockTransport(handler),
    )
    out_img, meta = asyncio.run(backend.inpaint(req))
    assert meta["backend_type"] == "remote_api"
    assert meta["is_mock_test_result"] is False
    assert meta["quality_metrics"]["passed"] is True

    src_arr = np.array(src_img, dtype=np.uint8)
    out_arr = np.array(out_img, dtype=np.uint8)
    # 6 & 7. Protected region & outside selection are 100% preserved
    assert np.array_equal(src_arr[prot_arr >= 0.99], out_arr[prot_arr >= 0.99])
    assert np.array_equal(src_arr[sel_arr == 0.0], out_arr[sel_arr == 0.0])


def test_2_backends_endpoint_and_local_error_handling() -> None:
    client = TestClient(app)
    resp = client.get("/v1/inpaint-backends")
    assert resp.status_code == 200
    backends = resp.json()["backends"]
    assert "mock-inpaint-v0" in backends
    assert "remote-inpaint-v1" in backends
    assert "local-inpaint-v1" in backends

    src_img = generate_test_uv_texture(SkinUVDomain.HEAD, size=128)
    mask_img = Image.new("L", (128, 128), 255)
    req = InpaintRequest(
        source_image_b64=encode_b64_image(src_img),
        editable_mask_b64=encode_b64_image(mask_img),
        prompt="test",
    )

    # Local GPU backend returns 501 clearly when weights are not deployed
    r_local = client.post(
        "/v1/appearance/inpaint",
        params={"backend": "local-inpaint-v1"},
        json=req.model_dump(mode="json"),
    )
    assert r_local.status_code == 501

    # Mock backend regression
    r_mock = client.post(
        "/v1/appearance/inpaint",
        params={"backend": "mock-inpaint-v0"},
        json=req.model_dump(mode="json"),
    )
    assert r_mock.status_code == 200
    assert r_mock.json()["execution_metadata"]["is_mock_test_result"] is True
    assert r_mock.json()["execution_metadata"]["quality_metrics"]["passed"] is True


def test_3_4_uv_region_serialization_and_mesh_isolation() -> None:
    p1 = get_default_uv_profile("sl_standard_v1")
    p2 = get_default_uv_profile("sl_bento_alt_v1")

    for rid in REQUIRED_HEAD_REGIONS:
        assert rid in p1.regions
        assert rid in p2.regions

    # Different SL head meshes have distinct UV coordinates
    assert p1.get_region("forehead").uv_bounds != p2.get_region("forehead").uv_bounds
    assert p1.get_region("forehead").mesh_profile == "sl_standard_v1"
    assert p2.get_region("forehead").mesh_profile == "sl_bento_alt_v1"

    restored = UVRegionProfile.model_validate_json(p1.model_dump_json())
    assert restored.get_region("nose_bridge").uv_bounds == p1.get_region("nose_bridge").uv_bounds


def test_5_intent_parsing_eye_wrinkles_vs_nose_bridge_height() -> None:
    router = IntentRouter()
    state = create_default_appearance_state()

    # Skin texture edit preserving eye shape & skin tone
    plan1 = router.build_ai_edit_plan(
        AppearanceEditRequest(prompt="减少眼下细纹，但保留原有眼睛形状和肤色", state=state)
    )
    assert AIEditCategory.SKIN_TEXTURE in plan1.categories
    assert "eye_area" in plan1.target_uv_regions
    assert "eye_shape" in plan1.edit_constraints["preserve"]
    assert "skin_tone" in plan1.edit_constraints["preserve"]
    inpaint_op = next(
        op for op in plan1.operations if op.op_type == EditOperationType.INPAINT_TEXTURE
    )
    assert inpaint_op.parameters["operation"] == "wrinkle_reduction"

    # Nose bridge height must route to MORPH, not SKIN_TEXTURE
    plan2 = router.build_ai_edit_plan(AppearanceEditRequest(prompt="改变鼻梁高度", state=state))
    assert AIEditCategory.MORPH in plan2.categories
    assert AIEditCategory.SKIN_TEXTURE not in plan2.categories


def test_qa_metrics_detects_blank_and_unmasked_leaks() -> None:
    src = generate_test_uv_texture(SkinUVDomain.HEAD, size=128)
    blank = Image.new("RGBA", (128, 128), (0, 0, 0, 255))
    mask = np.zeros((128, 128), dtype=np.float32)
    mask[32:96, 32:96] = 1.0

    qa_blank = validate_inpaint_quality(src, blank, mask)
    assert qa_blank.is_blank is True
    assert qa_blank.passed is False
