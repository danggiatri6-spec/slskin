"""M6 Real AI Skin Creation Engine tests: Providers, Multi-turn Router, Inpaint, Morph, UI."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import sys
from io import BytesIO

import httpx
import numpy as np
import pytest
from PIL import Image
from PySide6.QtWidgets import QApplication

from slskin_client.ui.ai_panel import AIEditPanel
from slskin_client.ui.main_window import MainWindow
from slskin_cloud.engine.inpaint import (
    OpenAIImageInpaintingBackend,
    encode_b64_image,
)
from slskin_cloud.engine.llm_router import ConversationContext, LLMIntentRouter
from slskin_cloud.engine.providers import (
    CostLedger,
    MockLLMProvider,
    OpenAIChatLLMProvider,
    OpenAIImageEditProvider,
    ProviderAPIError,
    ProviderCapability,
    ProviderErrorCategory,
)
from slskin_core.assets import create_default_appearance_state
from slskin_core.creator import PaintLayer, SelectionMask, TextureDocument, UVCoordinate2D
from slskin_core.history import HistoryDAG
from slskin_core.inpaint_pipeline import extract_masked_layer_rgba
from slskin_core.mask_engine import compute_editable_mask, rasterize_selection
from slskin_core.morph.ai_morph import (
    apply_morph_edit_plan,
    build_morph_edit_plan,
    validate_morph_deformation,
)
from slskin_core.morph.morph_engine import MorphEngine
from slskin_core.protocol import InpaintRequest
from slskin_core.test_assets import generate_test_avatar_mesh


def test_m6_provider_capabilities_retry_error_classification_and_cost_ledger(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ledger = CostLedger()
    mock_llm = MockLLMProvider(ledger=ledger)
    assert mock_llm.is_mock is True
    assert ProviderCapability.LLM_CHAT in mock_llm.capabilities()

    # Missing API key -> NOT_CONFIGURED
    monkeypatch.delenv("SLSKIN_TEST_OPENAI_KEY", raising=False)
    chat = OpenAIChatLLMProvider(api_key_env="SLSKIN_TEST_OPENAI_KEY", ledger=ledger)
    with pytest.raises(ProviderAPIError) as exc_info:
        asyncio.run(chat.complete_json([{"role": "user", "content": "hello"}]))
    assert exc_info.value.category == ProviderErrorCategory.NOT_CONFIGURED

    # 429 rate limit followed by 200 retry success
    monkeypatch.setenv("SLSKIN_TEST_OPENAI_KEY", "sk-test-123")
    attempts = {"count": 0}

    def retry_handler(request: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        if attempts["count"] == 1:
            return httpx.Response(429, json={"error": "rate limit"})
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": json.dumps({"intent": "skin_tone"})}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 50},
            },
        )

    chat_retry = OpenAIChatLLMProvider(
        api_key_env="SLSKIN_TEST_OPENAI_KEY",
        ledger=ledger,
        transport=httpx.MockTransport(retry_handler),
    )
    chat_retry.backoff_base = 0.01
    res = asyncio.run(chat_retry.complete_json([{"role": "user", "content": "warm skin"}]))
    assert res["intent"] == "skin_tone"
    assert attempts["count"] == 2
    assert ledger.total_calls == 1
    assert ledger.total_cost_usd > 0.0

    # 401 authentication error -> non-retryable AUTHENTICATION
    auth_fail = OpenAIChatLLMProvider(
        api_key_env="SLSKIN_TEST_OPENAI_KEY",
        ledger=ledger,
        transport=httpx.MockTransport(lambda req: httpx.Response(401, text="bad key")),
    )
    with pytest.raises(ProviderAPIError) as auth_exc:
        asyncio.run(auth_fail.complete_json([{"role": "user", "content": "hi"}]))
    assert auth_exc.value.category == ProviderErrorCategory.AUTHENTICATION
    assert auth_exc.value.retryable is False


def test_m6_multi_turn_llm_intent_router_and_llm_mock_transport(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = create_default_appearance_state("M6 Multi-turn")
    router = LLMIntentRouter()
    ctx = ConversationContext()

    # Turn 1: under-eye fine lines
    plan1, ctx = asyncio.run(router.route("减少眼下细纹", state, ctx))
    assert plan1.intent == "pores_wrinkles"
    assert plan1.target_region == "under_eye"
    assert plan1.edit_constraints["mask_bypass_forbidden"] is True
    assert plan1.revision_id is not None

    # Turn 2: refine while preserving pores
    plan2, ctx = asyncio.run(router.route("再减少一点，但保留毛孔", state, ctx))
    assert "pores" in plan2.preserve_features
    assert plan2.source_revision == plan1.revision_id
    assert plan2.revision_id != plan1.revision_id

    # Turn 3: warm skin tone while keeping accumulated preserved features
    plan3, ctx = asyncio.run(router.route("肤色稍微暖一点", state, ctx))
    assert plan3.intent == "skin_tone"
    assert "pores" in plan3.preserve_features
    assert len(ctx.turns) == 3

    # Live LLM JSON transport mode
    monkeypatch.setenv("SLSKIN_TEST_OPENAI_KEY", "sk-test-llm")
    llm = OpenAIChatLLMProvider(
        api_key_env="SLSKIN_TEST_OPENAI_KEY",
        transport=httpx.MockTransport(
            lambda req: httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "intent": "eyebrows",
                                        "target_region": "eyebrows",
                                        "operation": "inpaint_detail",
                                        "prompt": "Define natural eyebrow hairs",
                                        "strength": 0.55,
                                        "preserve_features": ["pores"],
                                    }
                                )
                            }
                        }
                    ],
                    "usage": {"prompt_tokens": 80, "completion_tokens": 40},
                },
            )
        ),
    )
    llm_router = LLMIntentRouter(llm_provider=llm)
    llm_plan, _ = asyncio.run(llm_router.route("眉毛更自然", state))
    assert llm_plan.planner_mode == "llm"
    assert llm_plan.intent == "eyebrows"


def test_m6_openai_inpainting_backend_and_independent_paint_layer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SLSKIN_TEST_OPENAI_KEY", "sk-test-img")
    src = Image.new("RGBA", (64, 64), (205, 160, 138, 255))
    ref = Image.new("RGBA", (64, 64), (215, 170, 145, 255))

    # Build selection (center) and protection (top-left of center)
    sel = SelectionMask(
        mode="polygon",
        polygon_uv=[
            UVCoordinate2D(u=0.2, v=0.2),
            UVCoordinate2D(u=0.8, v=0.2),
            UVCoordinate2D(u=0.8, v=0.8),
            UVCoordinate2D(u=0.2, v=0.8),
        ],
    )
    sel_mask = rasterize_selection(sel, 64, 64)
    prot_mask = np.zeros((64, 64), dtype=np.float32)
    prot_mask[24:36, 24:36] = 1.0
    strict_mask = compute_editable_mask(sel_mask, prot_mask)

    # Mock OpenAI /v1/images/edits response returning modified pixels everywhere
    gen = Image.new("RGBA", (64, 64), (240, 195, 170, 255))
    buf = BytesIO()
    gen.save(buf, format="PNG")
    gen_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    backend = OpenAIImageInpaintingBackend(
        api_key_env="SLSKIN_TEST_OPENAI_KEY",
        transport=httpx.MockTransport(
            lambda req: httpx.Response(200, json={"data": [{"b64_json": gen_b64}]})
        ),
    )
    assert backend.is_mock is False

    req = InpaintRequest(
        source_image_b64=encode_b64_image(src),
        editable_mask_b64=encode_b64_image(
            Image.fromarray((strict_mask * 255).astype(np.uint8), mode="L")
        ),
        protection_mask_b64=encode_b64_image(
            Image.fromarray((prot_mask * 255).astype(np.uint8), mode="L")
        ),
        reference_image_b64=encode_b64_image(ref),
        prompt="Reduce under-eye fine lines",
        preserve_features=["pores"],
        uv_seam_repair=True,
    )
    res_img, meta = asyncio.run(backend.inpaint(req))
    assert meta["is_mock_test_result"] is False
    assert meta["quality_metrics"]["protected_max_diff"] == 0.0
    assert meta["quality_metrics"]["non_editable_max_diff"] == 0.0

    # Write into independent PaintLayer & record RevisionNode
    layer_buf = extract_masked_layer_rgba(src, res_img, strict_mask, prot_mask)
    assert np.all(layer_buf[24:36, 24:36, 3] == 0)  # protected region untouched
    assert np.any(layer_buf[40:48, 40:48, 3] > 0)  # editable region populated

    state = create_default_appearance_state("M6 Inpaint Layer")
    doc = TextureDocument.with_default_templates()
    ai_layer = PaintLayer(
        name="AI Edit Layer", uv_domain=doc.active_domain, order=len(doc.paint_layers)
    )
    doc.paint_layers.append(ai_layer)
    state.texture_doc = doc
    dag = HistoryDAG(state)
    rev = dag.commit(state, summary="AI Inpaint: Reduce under-eye fine lines")
    assert rev.revision_id is not None


def test_m6_ai_morph_edit_plan_quality_and_undo() -> None:
    verts, flat_idx = generate_test_avatar_mesh()
    pos = verts[:, :3]
    faces = flat_idx.reshape(-1, 3)
    engine = MorphEngine(pos, faces)

    state = create_default_appearance_state("M6 Morph")
    router = LLMIntentRouter()
    ai_plan, _ = asyncio.run(router.route("鼻梁高度高一点，但不要改变鼻翼", state))
    morph_plan = build_morph_edit_plan(ai_plan, engine)
    assert "nose_bridge_height" in morph_plan.morph_weights
    assert "nose_ala" in morph_plan.preserve_features

    deformed, report = apply_morph_edit_plan(morph_plan, engine)
    assert report.is_valid is True
    assert not np.array_equal(deformed, pos)

    # Undo restores original positions
    engine.undo()
    assert np.allclose(engine.compute_positions(), pos)

    # Reject extreme displacement / NaN
    bad = pos.copy()
    bad[0, 0] += 5.0
    bad_rep = validate_morph_deformation(pos, bad, faces, max_allowed_displacement=0.25)
    assert bad_rep.is_valid is False


def test_m6_creator_ai_panel_and_live_provider_gate() -> None:
    _ = QApplication.instance() or QApplication(sys.argv[:1])
    panel = AIEditPanel()
    panel.set_cost_summary(3, 0.0412)
    assert "0.0412" in panel.cost_label.text()
    panel.add_revision_entry("rev_abc", "Under-eye smooth")
    assert panel.history_combo.count() == 1
    panel.set_error("Rate limit test warning")
    assert "Rate limit" in panel.error_label.text()

    win = MainWindow()
    win.creator_ws._on_ai_connection_test("mock-inpaint-v0", "SLSKIN_OPENAI_API_KEY")
    assert "Mock" in win.creator_ws.ai_panel.conn_status_label.text()

    # Live provider integration entrypoint (only runs if explicitly enabled with real key)
    if os.environ.get("SLSKIN_LIVE_AI_TEST") == "1" and os.environ.get("SLSKIN_OPENAI_API_KEY"):
        provider = OpenAIImageEditProvider()
        conn = asyncio.run(provider.test_connection())
        assert conn.ok is True
    else:
        # Without live credentials, local features remain fully operational and live test is BLOCKED
        assert os.environ.get("SLSKIN_LIVE_AI_TEST") != "1"
