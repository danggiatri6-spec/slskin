"""HTTP/WebSocket client for communicating with the slskin Cloud AI Service."""

from __future__ import annotations

import httpx

from slskin_core.protocol import (
    AppearanceEditRequest,
    AppearanceEditResponse,
    InpaintRequest,
    InpaintResponse,
)


class CloudAPIClient:
    """Thin client wrapping the FastAPI Cloud AI Service."""

    def __init__(self, base_url: str = "http://127.0.0.1:8000", timeout: float = 15.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def health_check(self) -> dict[str, object]:
        with httpx.Client(base_url=self.base_url, timeout=self.timeout) as client:
            resp = client.get("/health")
            resp.raise_for_status()
            return resp.json()

    def submit_appearance_edit(
        self, request: AppearanceEditRequest, backend: str | None = None
    ) -> AppearanceEditResponse:
        params = {"backend": backend} if backend else None
        with httpx.Client(base_url=self.base_url, timeout=self.timeout) as client:
            resp = client.post(
                "/v1/appearance/edit",
                json=request.model_dump(mode="json"),
                params=params,
            )
            resp.raise_for_status()
            return AppearanceEditResponse.model_validate(resp.json())

    def submit_inpaint(
        self, request: InpaintRequest, backend: str | None = None
    ) -> InpaintResponse:
        params = {"backend": backend} if backend else None
        with httpx.Client(base_url=self.base_url, timeout=self.timeout) as client:
            resp = client.post(
                "/v1/appearance/inpaint",
                json=request.model_dump(mode="json"),
                params=params,
            )
            resp.raise_for_status()
            return InpaintResponse.model_validate(resp.json())
