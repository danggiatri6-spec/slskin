"""Vendor-isolated ProviderAdapter contract for remote AI inpainting APIs.

Note: No official external AI vendor is configured yet. Vendor-specific endpoint paths,
auth headers, payload schemas, and async polling formats MUST be implemented in a
concrete `ProviderAdapter` subclass once the user supplies official vendor documentation.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


@dataclass
class ProviderJobPollResult:
    """Normalized status from a remote provider's async job polling endpoint."""

    state: str  # "pending" | "running" | "succeeded" | "failed"
    result_image_b64: str | None = None
    result_image_url: str | None = None
    error_message: str | None = None
    raw_metadata: dict[str, Any] | None = None


class ProviderAdapter(ABC):
    """Abstract adapter isolating vendor-specific HTTP payload and polling formats."""

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Human-readable vendor identifier."""

    @abstractmethod
    def build_headers(self, api_key: str) -> dict[str, str]:
        """Build HTTP authentication headers from environment-provided API key."""

    @abstractmethod
    def build_submit_payload(
        self,
        *,
        model_name: str,
        prompt: str,
        strength: float,
        source_image_b64: str,
        editable_mask_b64: str,
        protection_mask_b64: str | None,
    ) -> dict[str, Any]:
        """Build vendor-specific JSON payload for job submission."""

    @abstractmethod
    def parse_submit_response(
        self, data: dict[str, Any]
    ) -> tuple[str | None, ProviderJobPollResult]:
        """Parse submission response into `(poll_url_or_job_id, immediate_result)`.

        If the provider returns synchronously, `poll_url_or_job_id` is None and
        `immediate_result.state == "succeeded"`.
        """

    @abstractmethod
    def parse_poll_response(self, data: dict[str, Any]) -> ProviderJobPollResult:
        """Parse async polling response into normalized `ProviderJobPollResult`."""


class GenericJSONProviderAdapter(ProviderAdapter):
    """Generic JSON adapter supporting both synchronous and async-polling test contracts."""

    @property
    def provider_name(self) -> str:
        return "generic-json-adapter"

    def build_headers(self, api_key: str) -> dict[str, str]:
        return {"Authorization": f"Bearer {api_key}"}

    def build_submit_payload(
        self,
        *,
        model_name: str,
        prompt: str,
        strength: float,
        source_image_b64: str,
        editable_mask_b64: str,
        protection_mask_b64: str | None,
    ) -> dict[str, Any]:
        return {
            "model": model_name,
            "prompt": prompt,
            "strength": strength,
            "source_image_b64": source_image_b64,
            "editable_mask_b64": editable_mask_b64,
            "protection_mask_b64": protection_mask_b64,
        }

    def parse_submit_response(
        self, data: dict[str, Any]
    ) -> tuple[str | None, ProviderJobPollResult]:
        poll_target = data.get("poll_url") or data.get("status_url")
        if poll_target:
            return str(poll_target), ProviderJobPollResult(state="pending", raw_metadata=data)

        raw_b64 = data.get("result_image_b64") or data.get("image_b64")
        raw_url = data.get("result_image_url")
        if raw_b64 or raw_url:
            return None, ProviderJobPollResult(
                state="succeeded",
                result_image_b64=str(raw_b64) if raw_b64 else None,
                result_image_url=str(raw_url) if raw_url else None,
                raw_metadata=data,
            )

        status = str(data.get("status", "")).lower()
        if status in ("failed", "error"):
            return None, ProviderJobPollResult(
                state="failed",
                error_message=str(data.get("error") or "Provider reported failure."),
                raw_metadata=data,
            )
        raise ValueError("Provider response contained neither poll_url nor image output.")

    def parse_poll_response(self, data: dict[str, Any]) -> ProviderJobPollResult:
        status = str(data.get("status", "pending")).lower()
        if status in ("succeeded", "completed", "done"):
            raw_b64 = data.get("result_image_b64") or data.get("image_b64")
            raw_url = data.get("result_image_url")
            return ProviderJobPollResult(
                state="succeeded",
                result_image_b64=str(raw_b64) if raw_b64 else None,
                result_image_url=str(raw_url) if raw_url else None,
                raw_metadata=data,
            )
        if status in ("failed", "error", "canceled"):
            return ProviderJobPollResult(
                state="failed",
                error_message=str(data.get("error") or f"Remote job {status}."),
                raw_metadata=data,
            )
        return ProviderJobPollResult(state="running", raw_metadata=data)
