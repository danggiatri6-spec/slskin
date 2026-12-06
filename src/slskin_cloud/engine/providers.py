"""Pluggable M6 AI Provider system: capabilities, auth, retry, rate-limit, and cost ledger."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import StrEnum
from io import BytesIO
from typing import Any

import httpx
from PIL import Image
from pydantic import BaseModel


class ProviderCapability(StrEnum):
    IMAGE_GENERATION = "image_generation"
    IMAGE_EDIT = "image_edit"
    INPAINTING = "inpainting"
    LLM_CHAT = "llm_chat"


class ProviderErrorCategory(StrEnum):
    NOT_CONFIGURED = "not_configured"
    AUTHENTICATION = "authentication"
    RATE_LIMIT = "rate_limit"
    TIMEOUT = "timeout"
    VALIDATION = "validation"
    SERVER_ERROR = "server_error"
    NETWORK_ERROR = "network_error"


class ProviderAPIError(RuntimeError):
    """Classified provider error with retryability metadata."""

    def __init__(
        self,
        message: str,
        *,
        category: ProviderErrorCategory,
        status_code: int | None = None,
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.category = category
        self.status_code = status_code
        self.retryable = retryable


class CostRecord(BaseModel):
    """Single AI API invocation cost & telemetry entry."""

    timestamp: float
    provider_id: str
    model_id: str
    capability: ProviderCapability
    prompt_tokens: int = 0
    completion_tokens: int = 0
    images_count: int = 0
    estimated_cost_usd: float = 0.0
    latency_ms: float = 0.0
    success: bool = True
    is_mock: bool = False
    error_category: str | None = None


class CostLedger:
    """Thread/async-friendly in-memory ledger of AI provider calls and costs."""

    def __init__(self) -> None:
        self.records: list[CostRecord] = []

    def record(self, entry: CostRecord) -> None:
        self.records.append(entry)

    @property
    def total_cost_usd(self) -> float:
        return round(sum(r.estimated_cost_usd for r in self.records), 6)

    @property
    def total_calls(self) -> int:
        return len(self.records)

    def summary(self) -> dict[str, Any]:
        return {
            "total_calls": self.total_calls,
            "successful_calls": sum(1 for r in self.records if r.success),
            "failed_calls": sum(1 for r in self.records if not r.success),
            "total_cost_usd": self.total_cost_usd,
            "mock_calls": sum(1 for r in self.records if r.is_mock),
        }


class RateLimiter:
    """Simple minimum-interval async rate limiter."""

    def __init__(self, requests_per_minute: float = 60.0) -> None:
        self.min_interval = 60.0 / max(requests_per_minute, 1e-3)
        self._last_ts = 0.0

    async def acquire(self) -> None:
        now = time.monotonic()
        wait = self.min_interval - (now - self._last_ts)
        if wait > 0:
            await asyncio.sleep(wait)
        self._last_ts = time.monotonic()


def classify_http_error(status_code: int, body: str = "") -> ProviderAPIError:
    """Map HTTP status codes to structured ProviderAPIError."""
    snippet = body[:200].strip()
    if status_code in (401, 403):
        return ProviderAPIError(
            f"Authentication failed ({status_code}): {snippet}",
            category=ProviderErrorCategory.AUTHENTICATION,
            status_code=status_code,
            retryable=False,
        )
    if status_code == 429:
        return ProviderAPIError(
            f"Rate limited (429): {snippet}",
            category=ProviderErrorCategory.RATE_LIMIT,
            status_code=429,
            retryable=True,
        )
    if 400 <= status_code < 500:
        return ProviderAPIError(
            f"Invalid request ({status_code}): {snippet}",
            category=ProviderErrorCategory.VALIDATION,
            status_code=status_code,
            retryable=False,
        )
    return ProviderAPIError(
        f"Provider server error ({status_code}): {snippet}",
        category=ProviderErrorCategory.SERVER_ERROR,
        status_code=status_code,
        retryable=True,
    )


@dataclass
class ConnectionTestResult:
    provider_id: str
    ok: bool
    is_mock: bool
    capabilities: list[ProviderCapability] = field(default_factory=list)
    message: str = ""
    latency_ms: float = 0.0


class AIProvider(ABC):
    """Base pluggable AI Provider supporting capability detection, auth, and retry."""

    def __init__(
        self,
        *,
        provider_id: str,
        model_id: str,
        api_key_env: str = "SLSKIN_AI_API_KEY",
        base_url: str = "",
        timeout: float = 60.0,
        max_retries: int = 2,
        backoff_base: float = 0.25,
        requests_per_minute: float = 60.0,
        ledger: CostLedger | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.provider_id = provider_id
        self.model_id = model_id
        self.api_key_env = api_key_env
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_retries = max_retries
        self.backoff_base = backoff_base
        self.rate_limiter = RateLimiter(requests_per_minute)
        self.ledger = ledger or CostLedger()
        self._transport = transport

    @property
    def is_mock(self) -> bool:
        return False

    @abstractmethod
    def capabilities(self) -> list[ProviderCapability]:
        """Return supported ProviderCapability values."""

    def has_credentials(self) -> bool:
        return bool(os.environ.get(self.api_key_env, "").strip())

    def _require_api_key(self) -> str:
        key = os.environ.get(self.api_key_env, "").strip()
        if not key:
            raise ProviderAPIError(
                f"PROVIDER_NOT_CONFIGURED: Missing API key in env '{self.api_key_env}'.",
                category=ProviderErrorCategory.NOT_CONFIGURED,
                retryable=False,
            )
        return key

    async def _request_with_retry(
        self,
        method: str,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        json_body: dict[str, Any] | None = None,
        data: dict[str, Any] | None = None,
        files: dict[str, Any] | None = None,
    ) -> httpx.Response:
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            await self.rate_limiter.acquire()
            try:
                async with httpx.AsyncClient(
                    timeout=self.timeout, transport=self._transport
                ) as client:
                    resp = await client.request(
                        method,
                        url,
                        headers=headers,
                        json=json_body,
                        data=data,
                        files=files,
                    )
                if resp.status_code >= 400:
                    err = classify_http_error(resp.status_code, resp.text)
                    if err.retryable and attempt < self.max_retries:
                        await asyncio.sleep(self.backoff_base * (2**attempt))
                        last_exc = err
                        continue
                    raise err
                return resp
            except httpx.TimeoutException as exc:
                err = ProviderAPIError(
                    f"Request timed out after {self.timeout}s: {exc}",
                    category=ProviderErrorCategory.TIMEOUT,
                    retryable=True,
                )
                last_exc = err
                if attempt < self.max_retries:
                    await asyncio.sleep(self.backoff_base * (2**attempt))
                    continue
                raise err from exc
            except httpx.HTTPError as exc:
                err = ProviderAPIError(
                    f"HTTP transport error: {exc}",
                    category=ProviderErrorCategory.NETWORK_ERROR,
                    retryable=True,
                )
                last_exc = err
                if attempt < self.max_retries:
                    await asyncio.sleep(self.backoff_base * (2**attempt))
                    continue
                raise err from exc
        assert last_exc is not None
        raise last_exc

    async def test_connection(self) -> ConnectionTestResult:
        t0 = time.monotonic()
        if self.is_mock:
            return ConnectionTestResult(
                provider_id=self.provider_id,
                ok=True,
                is_mock=True,
                capabilities=self.capabilities(),
                message="Mock provider ready (not real generative AI).",
                latency_ms=round((time.monotonic() - t0) * 1000.0, 2),
            )
        if not self.has_credentials():
            return ConnectionTestResult(
                provider_id=self.provider_id,
                ok=False,
                is_mock=False,
                capabilities=self.capabilities(),
                message=f"Missing env var '{self.api_key_env}'.",
                latency_ms=round((time.monotonic() - t0) * 1000.0, 2),
            )
        return ConnectionTestResult(
            provider_id=self.provider_id,
            ok=True,
            is_mock=False,
            capabilities=self.capabilities(),
            message=f"Credentials present for {self.provider_id} ({self.model_id}).",
            latency_ms=round((time.monotonic() - t0) * 1000.0, 2),
        )


class LLMProvider(AIProvider):
    """Abstract LLM chat completion provider."""

    def capabilities(self) -> list[ProviderCapability]:
        return [ProviderCapability.LLM_CHAT]

    @abstractmethod
    async def complete_json(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.1,
    ) -> dict[str, Any]:
        """Execute chat completion and return parsed JSON dict."""


class OpenAIChatLLMProvider(LLMProvider):
    """Official OpenAI `/v1/chat/completions` JSON-mode adapter."""

    def __init__(
        self,
        *,
        model_id: str = "gpt-4o-mini",
        api_key_env: str = "SLSKIN_OPENAI_API_KEY",
        base_url: str = "https://api.openai.com/v1",
        timeout: float = 30.0,
        max_retries: int = 2,
        ledger: CostLedger | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        super().__init__(
            provider_id="openai-chat",
            model_id=model_id,
            api_key_env=api_key_env,
            base_url=base_url,
            timeout=timeout,
            max_retries=max_retries,
            ledger=ledger,
            transport=transport,
        )

    async def complete_json(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.1,
    ) -> dict[str, Any]:
        api_key = self._require_api_key()
        t0 = time.monotonic()
        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model_id,
            "messages": messages,
            "temperature": temperature,
            "response_format": {"type": "json_object"},
        }
        try:
            resp = await self._request_with_retry("POST", url, headers=headers, json_body=payload)
            data = resp.json()
            content = data["choices"][0]["message"]["content"]
            parsed = json.loads(content)
            usage = data.get("usage", {})
            p_tok = int(usage.get("prompt_tokens", 0))
            c_tok = int(usage.get("completion_tokens", 0))
            cost = round((p_tok * 0.00015 + c_tok * 0.0006) / 1000.0, 6)
            self.ledger.record(
                CostRecord(
                    timestamp=time.time(),
                    provider_id=self.provider_id,
                    model_id=self.model_id,
                    capability=ProviderCapability.LLM_CHAT,
                    prompt_tokens=p_tok,
                    completion_tokens=c_tok,
                    estimated_cost_usd=cost,
                    latency_ms=round((time.monotonic() - t0) * 1000.0, 2),
                    success=True,
                    is_mock=False,
                )
            )
            return parsed
        except ProviderAPIError as exc:
            self.ledger.record(
                CostRecord(
                    timestamp=time.time(),
                    provider_id=self.provider_id,
                    model_id=self.model_id,
                    capability=ProviderCapability.LLM_CHAT,
                    latency_ms=round((time.monotonic() - t0) * 1000.0, 2),
                    success=False,
                    is_mock=False,
                    error_category=exc.category.value,
                )
            )
            raise


class OpenAIImageEditProvider(AIProvider):
    """Official OpenAI `/v1/images/edits` and `/v1/images/generations` adapter."""

    def __init__(
        self,
        *,
        model_id: str = "gpt-image-1",
        api_key_env: str = "SLSKIN_OPENAI_API_KEY",
        base_url: str = "https://api.openai.com/v1",
        timeout: float = 90.0,
        max_retries: int = 2,
        ledger: CostLedger | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        super().__init__(
            provider_id="openai-images",
            model_id=model_id,
            api_key_env=api_key_env,
            base_url=base_url,
            timeout=timeout,
            max_retries=max_retries,
            ledger=ledger,
            transport=transport,
        )

    def capabilities(self) -> list[ProviderCapability]:
        return [
            ProviderCapability.IMAGE_EDIT,
            ProviderCapability.INPAINTING,
            ProviderCapability.IMAGE_GENERATION,
        ]

    @staticmethod
    def _to_png_bytes(img: Image.Image) -> bytes:
        buf = BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()

    async def edit_image(
        self,
        *,
        source_rgba: Image.Image,
        editable_mask_l: Image.Image,
        prompt: str,
        size: str = "1024x1024",
    ) -> Image.Image:
        """Call OpenAI `/v1/images/edits` with transparent-alpha mask convention."""
        api_key = self._require_api_key()
        t0 = time.monotonic()
        url = f"{self.base_url}/images/edits"
        headers = {"Authorization": f"Bearer {api_key}"}

        # OpenAI Images Edit API edits pixels where mask alpha == 0 (transparent)
        # while editable_mask_l has 255 for editable, 0 for preserved.
        import numpy as np

        m_arr = np.array(editable_mask_l.convert("L"), dtype=np.uint8)
        rgba_arr = np.zeros((m_arr.shape[0], m_arr.shape[1], 4), dtype=np.uint8)
        rgba_arr[..., 3] = 255 - m_arr
        mask_rgba = Image.fromarray(rgba_arr, mode="RGBA")

        valid_gpt = {"1024x1024", "1536x1024", "1024x1536", "auto"}
        valid_dalle2 = {"256x256", "512x512", "1024x1024"}
        if self.model_id == "dall-e-2":
            api_size = size if size in valid_dalle2 else "1024x1024"
        else:
            api_size = size if size in valid_gpt else "1024x1024"

        files = {
            "image": ("source.png", self._to_png_bytes(source_rgba.convert("RGBA")), "image/png"),
            "mask": ("mask.png", self._to_png_bytes(mask_rgba), "image/png"),
        }
        data: dict[str, str] = {
            "model": self.model_id,
            "prompt": prompt,
            "size": api_size,
        }
        if self.model_id == "dall-e-2":
            data["response_format"] = "b64_json"
        try:
            resp = await self._request_with_retry(
                "POST", url, headers=headers, data=data, files=files
            )
            payload = resp.json()
            b64_out = payload["data"][0]["b64_json"]
            raw = base64.b64decode(b64_out)
            out_img = Image.open(BytesIO(raw)).convert("RGBA")
            self.ledger.record(
                CostRecord(
                    timestamp=time.time(),
                    provider_id=self.provider_id,
                    model_id=self.model_id,
                    capability=ProviderCapability.INPAINTING,
                    images_count=1,
                    estimated_cost_usd=0.04,
                    latency_ms=round((time.monotonic() - t0) * 1000.0, 2),
                    success=True,
                    is_mock=False,
                )
            )
            return out_img
        except ProviderAPIError as exc:
            self.ledger.record(
                CostRecord(
                    timestamp=time.time(),
                    provider_id=self.provider_id,
                    model_id=self.model_id,
                    capability=ProviderCapability.INPAINTING,
                    latency_ms=round((time.monotonic() - t0) * 1000.0, 2),
                    success=False,
                    is_mock=False,
                    error_category=exc.category.value,
                )
            )
            raise


class MockLLMProvider(LLMProvider):
    """Explicit mock LLM provider for offline tests (never masquerades as real AI)."""

    def __init__(self, ledger: CostLedger | None = None) -> None:
        super().__init__(
            provider_id="mock-llm",
            model_id="mock-llm-v0",
            api_key_env="",
            ledger=ledger,
        )

    @property
    def is_mock(self) -> bool:
        return True

    def has_credentials(self) -> bool:
        return True

    async def complete_json(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.1,
    ) -> dict[str, Any]:
        self.ledger.record(
            CostRecord(
                timestamp=time.time(),
                provider_id=self.provider_id,
                model_id=self.model_id,
                capability=ProviderCapability.LLM_CHAT,
                estimated_cost_usd=0.0,
                latency_ms=0.5,
                success=True,
                is_mock=True,
            )
        )
        return {"mode": "mock", "messages_seen": len(messages)}
