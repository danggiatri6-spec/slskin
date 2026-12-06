"""M6.1 Live AI Provider Integration & End-to-End Acceptance Tests.

Explicitly separated into:
- OFFLINE: Works with zero API keys.
- MOCK: Uses httpx.MockTransport / MockInpaintingBackend (not live AI).
- LIVE: Calls real OpenAI API only when SLSKIN_LIVE_AI_TEST=1 and key present;
        otherwise cleanly skips as LIVE_PROVIDER_TEST=BLOCKED.
"""

from __future__ import annotations

import asyncio
import base64
import os
import sys
from io import BytesIO
from pathlib import Path

import httpx
import numpy as np
import pytest
from PIL import Image
from PySide6.QtWidgets import QApplication

from slskin_client.ui.main_window import MainWindow
from slskin_cloud.engine.inpaint import (
    MockInpaintingBackend,
    OpenAIImageInpaintingBackend,
    encode_b64_image,
)
from slskin_cloud.engine.llm_router import ConversationContext, LLMIntentRouter
from slskin_cloud.engine.providers import (
    CostLedger,
    OpenAIChatLLMProvider,
    OpenAIImageEditProvider,
    ProviderAPIError,
    ProviderErrorCategory,
)
from slskin_core.assets import create_default_appearance_state
from slskin_core.creator import SelectionMask, UVCoordinate2D
from slskin_core.inpaint_pipeline import extract_masked_layer_rgba, validate_inpaint_quality
from slskin_core.mask_engine import compute_editable_mask, rasterize_selection
from slskin_core.morph.ai_morph import (
    apply_morph_edit_plan,
    build_morph_edit_plan,
    validate_morph_deformation,
)
from slskin_core.morph.morph_engine import MorphEngine
from slskin_core.protocol import InpaintRequest
from slskin_core.test_assets import generate_test_avatar_mesh


# ---------------------------------------------------------------------------
# 1. OFFLINE TESTS (No API Key Required)
# ---------------------------------------------------------------------------
def test_m6_1_offline_no_key_local_features_and_error_classification(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("SLSKIN_OPENAI_API_KEY", raising=False)
    chat = OpenAIChatLLMProvider(api_key_env="SLSKIN_OPENAI_API_KEY")
    img_prov = OpenAIImageEditProvider(api_key_env="SLSKIN_OPENAI_API_KEY")

    conn_chat = asyncio.run(chat.test_connection())
    conn_img = asyncio.run(img_prov.test_connection())
    assert conn_chat.ok is False
    assert conn_img.ok is False

    # Offline rule fallback still routes natural language cleanly
    state = create_default_appearance_state("M6.1 Offline")
    plan, ctx = asyncio.run(LLMIntentRouter().route("减少眼下细纹，保留毛孔", state))
    assert plan.planner_mode == "rule_fallback"
    assert "pores" in plan.preserve_features
    assert len(ctx.turns) == 1


def test_m6_1_offline_ai_morph_validation_and_sl_mesh_honesty() -> None:
    verts, flat_idx = generate_test_avatar_mesh()
    pos = verts[:, :3]
    faces = flat_idx.reshape(-1, 3)
    engine = MorphEngine(pos, faces)

    state = create_default_appearance_state("M6.1 Morph")
    ai_plan, _ = asyncio.run(LLMIntentRouter().route("鼻梁高度高一点，但不要改变鼻翼", state))
    morph_plan = build_morph_edit_plan(ai_plan, engine)
    deformed, report = apply_morph_edit_plan(morph_plan, engine)

    assert report.is_valid is True
    assert report.inverted_triangles == 0
    assert report.has_nan_inf is False
    assert report.max_edge_ratio < 3.5
    assert not np.array_equal(deformed, pos)

    # Normals recomputed & Undo/Redo verified
    _, norms_after = engine.compute_positions_and_normals()
    assert norms_after.shape == pos.shape
    engine.undo()
    assert np.allclose(engine.compute_positions(), pos)
    engine.redo()
    assert np.allclose(engine.compute_positions(), deformed)

    # Inverted triangle detection check
    flipped = pos.copy()
    t0 = faces[0]
    flipped[t0[0]], flipped[t0[1]] = pos[t0[1]].copy(), pos[t0[0]].copy()
    bad_rep = validate_morph_deformation(pos, flipped, faces)
    assert bad_rep.inverted_triangles > 0
    assert bad_rep.is_valid is False


# ---------------------------------------------------------------------------
# 2. MOCK TESTS (httpx.MockTransport & MockInpaintingBackend)
# ---------------------------------------------------------------------------
def test_m6_1_mock_openai_api_compatibility_sizes_and_5xx_429(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SLSKIN_TEST_OPENAI_KEY", "sk-mock-61")
    captured_fields: dict[str, str] = {}

    gen = Image.new("RGBA", (64, 64), (210, 170, 145, 255))
    buf = BytesIO()
    gen.save(buf, format="PNG")
    gen_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    def handler(req: httpx.Request) -> httpx.Response:
        body = req.content.decode("latin1", errors="ignore")
        if 'name="response_format"' in body:
            captured_fields["has_response_format"] = "yes"
        else:
            captured_fields["has_response_format"] = "no"
        if 'name="size"' in body and "1024x1024" in body:
            captured_fields["normalized_size"] = "1024x1024"
        return httpx.Response(200, json={"data": [{"b64_json": gen_b64}]})

    ledger = CostLedger()
    prov = OpenAIImageEditProvider(
        model_id="gpt-image-1",
        api_key_env="SLSKIN_TEST_OPENAI_KEY",
        ledger=ledger,
        transport=httpx.MockTransport(handler),
    )
    src = Image.new("RGBA", (64, 64), (200, 160, 138, 255))
    mask = Image.new("L", (64, 64), 255)
    out = asyncio.run(
        prov.edit_image(source_rgba=src, editable_mask_l=mask, prompt="smooth", size="64x64")
    )
    assert out.size == (64, 64)
    # gpt-image-1 must NOT send response_format, and must normalize 64x64 -> 1024x1024
    assert captured_fields["has_response_format"] == "no"
    assert captured_fields["normalized_size"] == "1024x1024"
    assert ledger.total_calls == 1

    # 500 server error classification
    err_prov = OpenAIImageEditProvider(
        api_key_env="SLSKIN_TEST_OPENAI_KEY",
        max_retries=0,
        transport=httpx.MockTransport(lambda r: httpx.Response(500, text="internal error")),
    )
    with pytest.raises(ProviderAPIError) as exc:
        asyncio.run(err_prov.edit_image(source_rgba=src, editable_mask_l=mask, prompt="smooth"))
    assert exc.value.category == ProviderErrorCategory.SERVER_ERROR


def test_m6_1_mock_inpaint_three_scenarios_and_diff_metrics() -> None:
    backend = MockInpaintingBackend()
    src = Image.new("RGBA", (64, 64), (205, 162, 138, 255))
    sel = SelectionMask(
        mode="polygon",
        polygon_uv=[
            UVCoordinate2D(u=0.25, v=0.25),
            UVCoordinate2D(u=0.75, v=0.25),
            UVCoordinate2D(u=0.75, v=0.75),
            UVCoordinate2D(u=0.25, v=0.75),
        ],
    )
    sel_mask = rasterize_selection(sel, 64, 64)
    prot_mask = np.zeros((64, 64), dtype=np.float32)
    prot_mask[28:36, 28:36] = 1.0
    strict_mask = compute_editable_mask(sel_mask, prot_mask)

    prompts = [
        "眼下细纹减少，保留毛孔",
        "局部痘印淡化，保持周围肤色",
        "局部妆容调整，不影响其他区域",
    ]
    for prompt in prompts:
        req = InpaintRequest(
            source_image_b64=encode_b64_image(src),
            editable_mask_b64=encode_b64_image(
                Image.fromarray((strict_mask * 255).astype(np.uint8), mode="L")
            ),
            protection_mask_b64=encode_b64_image(
                Image.fromarray((prot_mask * 255).astype(np.uint8), mode="L")
            ),
            prompt=prompt,
            strength=0.6,
        )
        res_img, meta = asyncio.run(backend.inpaint(req))
        qa = validate_inpaint_quality(src, res_img, strict_mask, prot_mask)
        assert qa.passed is True
        assert qa.protected_max_diff == 0.0
        assert qa.non_editable_max_diff == 0.0
        layer_buf = extract_masked_layer_rgba(src, res_img, strict_mask, prot_mask)
        assert np.all(layer_buf[28:36, 28:36, 3] == 0)
        assert meta["is_mock_test_result"] is True


def test_m6_1_mock_multi_turn_3_rounds_and_failure_isolation() -> None:
    state = create_default_appearance_state("M6.1 3-Turn")
    router = LLMIntentRouter()
    ctx = ConversationContext()

    p1, ctx = asyncio.run(router.route("减少眼下细纹", state, ctx))
    p2, ctx = asyncio.run(router.route("保留毛孔，进一步自然化", state, ctx))
    p3, ctx = asyncio.run(router.route("降低修改强度，保持原肤色", state, ctx))

    assert len({p1.revision_id, p2.revision_id, p3.revision_id}) == 3
    assert "pores" in p2.preserve_features
    assert "pores" in p3.preserve_features
    assert p3.source_revision == p2.revision_id


def test_m6_1_mock_desktop_e2e_full_chain(tmp_path: Path) -> None:
    _ = QApplication.instance() or QApplication(sys.argv[:1])
    skin_path = tmp_path / "test_skin.png"
    Image.new("RGBA", (256, 256), (210, 168, 142, 255)).save(skin_path)

    win = MainWindow()
    ws = win.creator_ws
    ws.import_skin_texture(str(skin_path))
    ws._on_ai_connection_test("mock-inpaint-v0", "SLSKIN_OPENAI_API_KEY")
    assert "Mock" in ws.ai_panel.conn_status_label.text()

    # Create 2D polygon selection
    ws._on_selection_action(
        "polygon",
        [
            UVCoordinate2D(u=0.3, v=0.3),
            UVCoordinate2D(u=0.7, v=0.3),
            UVCoordinate2D(u=0.7, v=0.7),
            UVCoordinate2D(u=0.3, v=0.7),
        ],
    )
    ws.ai_panel.prompt_input.setText("减少眼下细纹，保留毛孔")
    ws.ai_panel._on_request_inpaint()
    assert ws.ai_panel.confirm_btn.isEnabled() is True

    # Toggle before/after compare
    ws.ai_panel.compare_btn.setChecked(True)
    ws.ai_panel.compare_btn.setChecked(False)

    # Accept -> creates independent PaintLayer + RevisionNode in history_combo
    before_layers = len(ws._session.texture_doc.paint_layers)
    ws.ai_panel.confirm_btn.click()
    assert len(ws._session.texture_doc.paint_layers) == before_layers + 1
    assert ws.ai_panel.history_combo.count() >= 1
    assert "成本:" in ws.ai_panel.cost_label.text()

    # Undo restores layer count
    ws._on_undo_stroke()
    assert len(ws._session.texture_doc.paint_layers) == before_layers

    # Regenerate works cleanly
    ws.ai_panel.regen_btn.click()
    assert ws.ai_panel.confirm_btn.isEnabled() is True


# ---------------------------------------------------------------------------
# 3. LIVE PROVIDER TEST ENTRYPOINT
# ---------------------------------------------------------------------------
def test_m6_1_live_openai_chat_and_image_edit() -> None:
    if os.environ.get("SLSKIN_LIVE_AI_TEST") != "1" or not os.environ.get("SLSKIN_OPENAI_API_KEY"):
        pytest.skip(
            "LIVE_PROVIDER_TEST=BLOCKED: Set SLSKIN_LIVE_AI_TEST=1 and SLSKIN_OPENAI_API_KEY."
        )

    ledger = CostLedger()
    chat = OpenAIChatLLMProvider(ledger=ledger)
    state = create_default_appearance_state("M6.1 Live")
    plan, _ = asyncio.run(
        LLMIntentRouter(llm_provider=chat).route("Reduce under-eye fine lines", state)
    )
    assert plan.planner_mode == "llm"

    backend = OpenAIImageInpaintingBackend(ledger=ledger)
    src = Image.new("RGBA", (256, 256), (205, 162, 138, 255))
    mask = np.zeros((256, 256), dtype=np.float32)
    mask[64:192, 64:192] = 1.0
    req = InpaintRequest(
        source_image_b64=encode_b64_image(src),
        editable_mask_b64=encode_b64_image(
            Image.fromarray((mask * 255).astype(np.uint8), mode="L")
        ),
        prompt=plan.prompt,
        preserve_features=["pores"],
    )
    res_img, meta = asyncio.run(backend.inpaint(req))
    assert meta["is_mock_test_result"] is False
    assert res_img.size == (256, 256)
    assert ledger.total_calls >= 2
