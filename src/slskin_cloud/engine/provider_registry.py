"""AI Provider configuration registry for M4.2 readiness."""

from __future__ import annotations

from pydantic import BaseModel, Field


class ProviderNotConfiguredError(RuntimeError):
    """Raised explicitly when no real AI provider is configured."""

    code = "PROVIDER_NOT_CONFIGURED"

    def __init__(
        self, message: str = "PROVIDER_NOT_CONFIGURED: No AI provider registered."
    ) -> None:
        super().__init__(message)


class ProviderConfig(BaseModel):
    """Explicit specification for a real external AI image provider."""

    provider_id: str
    official_docs_url: str
    model_id: str
    auth_type: str = Field(default="bearer_env", description="bearer_env | header_env")
    auth_env_var: str = "SLSKIN_AI_API_KEY"
    input_image_format: str = "RGBA_PNG"
    mask_format: str = "L_PNG"
    supports_async: bool = True
    response_parser_id: str


class ProviderRegistry:
    """Registry managing real AI provider configurations without fabricating defaults."""

    def __init__(self) -> None:
        self._providers: dict[str, ProviderConfig] = {}
        self._active_id: str | None = None

    def register(self, config: ProviderConfig, *, set_active: bool = False) -> None:
        self._providers[config.provider_id] = config
        if set_active:
            self._active_id = config.provider_id

    def list_providers(self) -> list[ProviderConfig]:
        return list(self._providers.values())

    def get_active_provider(self) -> ProviderConfig:
        if self._active_id is None or self._active_id not in self._providers:
            raise ProviderNotConfiguredError(
                "PROVIDER_NOT_CONFIGURED: No official AI provider has been configured yet."
            )
        return self._providers[self._active_id]
