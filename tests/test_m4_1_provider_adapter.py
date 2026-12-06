"""M4.1 tests for ProviderAdapter contract, async polling, timeouts, errors, and image QA."""

from __future__ import annotations

import asyncio

import httpx
import numpy as np
from PIL import Image

from slskin_cloud.engine.inpaint import RemoteInpaintingBackend, encode_b64_image
from slskin_core.assets import SkinUVDomain
from slskin_core.protocol import InpaintRequest
from slskin_core.test_assets import generate_test_uv_texture


def _sample_request(size: int = 128) -> InpaintRequest:
    src = generate_test_uv_texture(SkinUVDomain.HEAD, size=size)
    mask = Image.new("L", (size, size), 255)
    return InpaintRequest(
        source_image_b64=encode_b64_image(src),
        editable_mask_b64=encode_b64_image(mask),
        prompt="减少眼下细纹，保留毛孔和原有肤色",
        strength=0.6,
    )


def test_async_polling_and_custom_transport_tag(monkeypatch) -> None:
    monkeypatch.setenv("SLSKIN_AI_API_KEY", "test-key")
    gen = Image.new("RGBA", (128, 128), (210, 165, 140, 255))
    gen_b64 = encode_b64_image(gen)
    poll_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal poll_calls
        if request.method == "POST":
            return httpx.Response(202, json={"poll_url": "https://api.example.com/jobs/j1"})
        poll_calls += 1
        if poll_calls == 1:
            return httpx.Response(200, json={"status": "running"})
        return httpx.Response(200, json={"status": "succeeded", "result_image_b64": gen_b64})

    backend = RemoteInpaintingBackend(
        api_url="https://api.example.com/inpaint",
        poll_interval=0.01,
        task_timeout=2.0,
        transport=httpx.MockTransport(handler),
    )
    _, meta = asyncio.run(backend.inpaint(_sample_request()))
    assert poll_calls == 2
    assert meta["transport_mode"] == "custom_test_transport"
    assert meta["provider_adapter"] == "generic-json-adapter"
    assert meta["size_mismatch_detected"] is False


def test_polling_task_timeout(monkeypatch) -> None:
    monkeypatch.setenv("SLSKIN_AI_API_KEY", "test-key")

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(202, json={"poll_url": "https://api.example.com/jobs/slow"})
        return httpx.Response(200, json={"status": "running"})

    backend = RemoteInpaintingBackend(
        api_url="https://api.example.com/inpaint",
        poll_interval=0.02,
        task_timeout=0.05,
        transport=httpx.MockTransport(handler),
    )
    try:
        asyncio.run(backend.inpaint(_sample_request()))
        raise AssertionError("Expected TimeoutError")
    except TimeoutError as exc:
        assert "timed out" in str(exc)


def test_failed_provider_response_and_http_error(monkeypatch) -> None:
    monkeypatch.setenv("SLSKIN_AI_API_KEY", "test-key")

    def fail_job_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"status": "failed", "error": "GPU OOM"})

    b1 = RemoteInpaintingBackend(
        api_url="https://api.example.com/inpaint",
        transport=httpx.MockTransport(fail_job_handler),
    )
    try:
        asyncio.run(b1.inpaint(_sample_request()))
        raise AssertionError("Expected RuntimeError on failed status")
    except RuntimeError as exc:
        assert "GPU OOM" in str(exc)

    def http_500_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "Internal Server Error"})

    b2 = RemoteInpaintingBackend(
        api_url="https://api.example.com/inpaint",
        transport=httpx.MockTransport(http_500_handler),
    )
    try:
        asyncio.run(b2.inpaint(_sample_request()))
        raise AssertionError("Expected httpx.HTTPStatusError")
    except httpx.HTTPStatusError:
        pass


def test_invalid_image_and_size_mismatch(monkeypatch) -> None:
    monkeypatch.setenv("SLSKIN_AI_API_KEY", "test-key")

    def bad_img_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"result_image_b64": "not-valid-base64!!!"})

    b1 = RemoteInpaintingBackend(
        api_url="https://api.example.com/inpaint",
        transport=httpx.MockTransport(bad_img_handler),
    )
    try:
        asyncio.run(b1.inpaint(_sample_request()))
        raise AssertionError("Expected ValueError for invalid base64")
    except ValueError as exc:
        assert "Invalid or corrupted base64" in str(exc)

    # Size mismatch: 64x64 returned for 128x128 source
    small_gen = encode_b64_image(Image.fromarray(np.full((64, 64, 4), 180, dtype=np.uint8)))

    def mismatch_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"result_image_b64": small_gen})

    b_strict = RemoteInpaintingBackend(
        api_url="https://api.example.com/inpaint",
        reject_size_mismatch=True,
        transport=httpx.MockTransport(mismatch_handler),
    )
    try:
        asyncio.run(b_strict.inpaint(_sample_request(128)))
        raise AssertionError("Expected ValueError on strict size mismatch")
    except ValueError as exc:
        assert "does not match source size" in str(exc)

    b_resize = RemoteInpaintingBackend(
        api_url="https://api.example.com/inpaint",
        reject_size_mismatch=False,
        transport=httpx.MockTransport(mismatch_handler),
    )
    _, meta = asyncio.run(b_resize.inpaint(_sample_request(128)))
    assert meta["size_mismatch_detected"] is True
