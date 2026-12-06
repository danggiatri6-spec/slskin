"""Pluggable AI local inpainting backends for M4 (Mock, Remote HTTP API, Local GPU)."""

from __future__ import annotations

import asyncio
import base64
import binascii
import os
import time
from abc import ABC, abstractmethod
from io import BytesIO

import httpx
import numpy as np
from PIL import Image, UnidentifiedImageError

from slskin_cloud.engine.provider_adapter import GenericJSONProviderAdapter, ProviderAdapter
from slskin_cloud.engine.providers import CostLedger, OpenAIImageEditProvider
from slskin_core.inpaint_pipeline import composite_strict_masked, validate_inpaint_quality
from slskin_core.mask_engine import compute_editable_mask
from slskin_core.photo2skin.seam_repair import repair_uv_seams
from slskin_core.protocol import InpaintRequest


def decode_b64_image(b64_str: str, mode: str = "RGBA") -> Image.Image:
    try:
        raw = base64.b64decode(b64_str, validate=True)
        return Image.open(BytesIO(raw)).convert(mode)
    except (binascii.Error, UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError(f"Invalid or corrupted base64 image payload: {exc}") from exc


def encode_b64_image(img: Image.Image) -> str:
    buf = BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _extract_masks(
    request: InpaintRequest, size: tuple[int, int]
) -> tuple[Image.Image, np.ndarray, np.ndarray | None]:
    src_img = decode_b64_image(request.source_image_b64, mode="RGBA")
    edit_mask_img = decode_b64_image(request.editable_mask_b64, mode="L").resize(
        size, Image.Resampling.BILINEAR
    )
    edit_mask = np.array(edit_mask_img, dtype=np.float32) / 255.0

    prot_mask = None
    if request.protection_mask_b64:
        prot_img = decode_b64_image(request.protection_mask_b64, mode="L").resize(
            size, Image.Resampling.BILINEAR
        )
        prot_mask = np.array(prot_img, dtype=np.float32) / 255.0
    return src_img, edit_mask, prot_mask


class InpaintingBackend(ABC):
    """Pluggable interface for masked UV texture inpainting."""

    @property
    @abstractmethod
    def model_id(self) -> str:
        """Identifier of the inpainting model/backend."""

    @property
    @abstractmethod
    def backend_type(self) -> str:
        """'mock' | 'remote_api' | 'local_gpu'."""

    @property
    @abstractmethod
    def is_mock(self) -> bool:
        """Whether this backend is a test/mock implementation."""

    @abstractmethod
    async def inpaint(self, request: InpaintRequest) -> tuple[Image.Image, dict[str, object]]:
        """Execute masked inpainting and return (result_image, execution_metadata)."""


class MockInpaintingBackend(InpaintingBackend):
    """Deterministic mock backend for end-to-end protocol & mask-enforcement testing."""

    @property
    def model_id(self) -> str:
        return "mock-inpaint-v0"

    @property
    def backend_type(self) -> str:
        return "mock"

    @property
    def is_mock(self) -> bool:
        return True

    async def inpaint(self, request: InpaintRequest) -> tuple[Image.Image, dict[str, object]]:
        src_img = decode_b64_image(request.source_image_b64, mode="RGBA")
        _, edit_mask, prot_mask = _extract_masks(request, src_img.size)
        strict_editable = compute_editable_mask(edit_mask, prot_mask)

        src_arr = np.array(src_img, dtype=np.float32)
        gen_arr = src_arr.copy()
        delta = 28.0 * request.strength
        if any(k in request.prompt for k in ("雀斑", "freckle", "妆")):
            gen_arr[..., 0] = np.clip(gen_arr[..., 0] + delta * 0.8, 0, 255)
            gen_arr[..., 1] = np.clip(gen_arr[..., 1] - delta * 0.3, 0, 255)
            gen_arr[..., 2] = np.clip(gen_arr[..., 2] - delta * 0.4, 0, 255)
        else:
            gen_arr[..., 0] = np.clip(gen_arr[..., 0] + delta * 0.6, 0, 255)
            gen_arr[..., 1] = np.clip(gen_arr[..., 1] + delta * 0.4, 0, 255)
            gen_arr[..., 2] = np.clip(gen_arr[..., 2] + delta * 0.2, 0, 255)

        gen_img = Image.fromarray(gen_arr.astype(np.uint8), mode="RGBA")
        result_img, final_mask = composite_strict_masked(
            src_img, gen_img, strict_editable, prot_mask, feather_px=0, match_tone=False
        )
        qa = validate_inpaint_quality(src_img, result_img, final_mask, prot_mask)

        metadata: dict[str, object] = {
            "model_id": self.model_id,
            "backend_type": self.backend_type,
            "is_mock_test_result": True,
            "notice": "MockInpaintingBackend test output; not real generative AI.",
            "edit_domain": request.edit_domain.value,
            "strength": request.strength,
            "source_revision": request.source_revision,
            "quality_metrics": qa.model_dump(),
        }
        return result_img, metadata


class RemoteInpaintingBackend(InpaintingBackend):
    """Remote HTTP AI Inpainting backend reading credentials strictly from environment."""

    def __init__(
        self,
        api_url: str | None = None,
        api_key_env: str = "SLSKIN_AI_API_KEY",
        model_name: str = "sdxl-inpaint",
        timeout: float = 60.0,
        task_timeout: float = 120.0,
        poll_interval: float = 1.0,
        reject_size_mismatch: bool = False,
        adapter: ProviderAdapter | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._api_url = api_url or os.environ.get("SLSKIN_AI_API_URL", "")
        self._api_key_env = api_key_env
        self._model_name = model_name
        self._timeout = timeout
        self._task_timeout = task_timeout
        self._poll_interval = poll_interval
        self._reject_size_mismatch = reject_size_mismatch
        self._adapter = adapter or GenericJSONProviderAdapter()
        self._transport = transport

    @property
    def model_id(self) -> str:
        return "remote-inpaint-v1"

    @property
    def backend_type(self) -> str:
        return "remote_api"

    @property
    def is_mock(self) -> bool:
        return False

    async def inpaint(self, request: InpaintRequest) -> tuple[Image.Image, dict[str, object]]:
        api_key = os.environ.get(self._api_key_env, "").strip()
        if not api_key:
            raise RuntimeError(
                f"Missing API credential in environment variable '{self._api_key_env}'. "
                "Configure SLSKIN_AI_API_KEY and SLSKIN_AI_API_URL to use RemoteInpaintingBackend."
            )
        if not self._api_url:
            raise RuntimeError(
                "Missing remote AI endpoint URL. Set SLSKIN_AI_API_URL environment variable."
            )

        src_img = decode_b64_image(request.source_image_b64, mode="RGBA")
        _, edit_mask, prot_mask = _extract_masks(request, src_img.size)
        strict_editable = compute_editable_mask(edit_mask, prot_mask)

        editable_b64 = encode_b64_image(
            Image.fromarray(np.clip(strict_editable * 255.0, 0, 255).astype(np.uint8), mode="L")
        )
        payload = self._adapter.build_submit_payload(
            model_name=self._model_name,
            prompt=request.prompt,
            strength=request.strength,
            source_image_b64=request.source_image_b64,
            editable_mask_b64=editable_b64,
            protection_mask_b64=request.protection_mask_b64,
        )
        headers = self._adapter.build_headers(api_key)

        async with httpx.AsyncClient(timeout=self._timeout, transport=self._transport) as client:
            resp = await client.post(self._api_url, json=payload, headers=headers)
            resp.raise_for_status()
            poll_url, poll_res = self._adapter.parse_submit_response(resp.json())

            deadline = time.monotonic() + self._task_timeout
            while poll_url is not None and poll_res.state in ("pending", "running"):
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        f"Remote inpaint task timed out after {self._task_timeout}s."
                    )
                await asyncio.sleep(self._poll_interval)
                p_resp = await client.get(poll_url, headers=headers)
                p_resp.raise_for_status()
                poll_res = self._adapter.parse_poll_response(p_resp.json())

        if poll_res.state == "failed":
            raise RuntimeError(poll_res.error_message or "Remote provider job failed.")
        if not poll_res.result_image_b64:
            raise ValueError("Remote AI API returned empty image payload.")

        gen_img = decode_b64_image(poll_res.result_image_b64, mode="RGBA")
        size_mismatch = gen_img.size != src_img.size
        if size_mismatch and self._reject_size_mismatch:
            raise ValueError(
                f"Remote image size {gen_img.size} does not match source size {src_img.size}."
            )

        result_img, final_mask = composite_strict_masked(
            src_img, gen_img, strict_editable, prot_mask, feather_px=4, match_tone=True
        )
        qa = validate_inpaint_quality(src_img, result_img, final_mask, prot_mask)
        if not qa.passed:
            raise ValueError(f"Generated image failed quality validation: {qa.model_dump()}")

        metadata: dict[str, object] = {
            "model_id": self.model_id,
            "provider_adapter": self._adapter.provider_name,
            "remote_model": self._model_name,
            "backend_type": self.backend_type,
            "transport_mode": "custom_test_transport"
            if self._transport is not None
            else "live_http",
            "is_mock_test_result": False,
            "size_mismatch_detected": size_mismatch,
            "edit_domain": request.edit_domain.value,
            "strength": request.strength,
            "source_revision": request.source_revision,
            "quality_metrics": qa.model_dump(),
        }
        return result_img, metadata


class LocalInpaintingBackend(InpaintingBackend):
    """Pluggable adapter for local GPU Inpainting models (diffusers / ONNX)."""

    @property
    def model_id(self) -> str:
        return "local-inpaint-v1"

    @property
    def backend_type(self) -> str:
        return "local_gpu"

    @property
    def is_mock(self) -> bool:
        return False

    async def inpaint(self, request: InpaintRequest) -> tuple[Image.Image, dict[str, object]]:
        raise NotImplementedError(
            "LocalInpaintingBackend requires local GPU weights (not deployed in this environment)."
        )


class OpenAIImageInpaintingBackend(InpaintingBackend):
    """Real AI InpaintingBackend backed by OpenAI `/v1/images/edits`."""

    def __init__(
        self,
        *,
        model_id: str = "gpt-image-1",
        api_key_env: str = "SLSKIN_OPENAI_API_KEY",
        base_url: str = "https://api.openai.com/v1",
        ledger: CostLedger | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._provider = OpenAIImageEditProvider(
            model_id=model_id,
            api_key_env=api_key_env,
            base_url=base_url,
            ledger=ledger,
            transport=transport,
        )

    @property
    def model_id(self) -> str:
        return self._provider.model_id

    @property
    def backend_type(self) -> str:
        return "remote_api"

    @property
    def is_mock(self) -> bool:
        return False

    async def inpaint(self, request: InpaintRequest) -> tuple[Image.Image, dict[str, object]]:
        src_img = decode_b64_image(request.source_image_b64, mode="RGBA")
        _, edit_mask, prot_mask = _extract_masks(request, src_img.size)
        strict_editable = compute_editable_mask(edit_mask, prot_mask)
        mask_l = Image.fromarray(
            np.clip(strict_editable * 255.0, 0, 255).astype(np.uint8), mode="L"
        )

        prompt = request.prompt
        if request.preserve_features:
            prompt = f"{prompt}. Preserve: {', '.join(request.preserve_features)}."
        if request.reference_image_b64:
            prompt = f"{prompt} Match reference skin appearance."

        size_str = f"{src_img.width}x{src_img.height}"
        gen_img = await self._provider.edit_image(
            source_rgba=src_img,
            editable_mask_l=mask_l,
            prompt=prompt,
            size=size_str,
        )
        size_mismatch = gen_img.size != src_img.size

        result_img, final_mask = composite_strict_masked(
            src_img, gen_img, strict_editable, prot_mask, feather_px=4, match_tone=True
        )
        if request.uv_seam_repair:
            repaired_img = repair_uv_seams(
                result_img, [], protection_mask=prot_mask, radius_px=2
            )
            # Re-enforce strict mask after seam repair so protected/outside pixels stay 0-diff
            result_img, final_mask = composite_strict_masked(
                src_img, repaired_img, strict_editable, prot_mask, feather_px=0, match_tone=False
            )

        qa = validate_inpaint_quality(src_img, result_img, final_mask, prot_mask)
        if not qa.passed:
            raise ValueError(f"Generated image failed quality validation: {qa.model_dump()}")

        metadata: dict[str, object] = {
            "model_id": self.model_id,
            "provider_id": self._provider.provider_id,
            "backend_type": self.backend_type,
            "is_mock_test_result": False,
            "size_mismatch_detected": size_mismatch,
            "uv_seam_repair": request.uv_seam_repair,
            "has_reference_image": request.reference_image_b64 is not None,
            "preserve_features": list(request.preserve_features),
            "cost_summary": self._provider.ledger.summary(),
            "quality_metrics": qa.model_dump(),
        }
        return result_img, metadata
