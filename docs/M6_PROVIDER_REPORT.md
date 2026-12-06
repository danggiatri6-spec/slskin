# SLSkin M6 Provider Report (`M6_PROVIDER_REPORT.md`)

**Branch:** `feat/m6-real-ai-engine`  
**Modules:** `src/slskin_cloud/engine/providers.py`, `src/slskin_cloud/engine/provider_adapter.py`, `src/slskin_cloud/engine/provider_registry.py`

---

## Implemented Capabilities

| Capability | Implementation | Status | Verification Mode |
| --- | --- | --- | --- |
| Capability Detection | `ProviderCapability` (`IMAGE_GENERATION`, `IMAGE_EDIT`, `INPAINTING`, `LLM_CHAT`), `AIProvider.capabilities()` | **PASS** | Automated unit tests |
| Env-Only API Key Management | `AIProvider._require_api_key()` reads `SLSKIN_OPENAI_API_KEY` / `SLSKIN_AI_API_KEY` from environment; never hardcoded | **PASS** | Automated unit tests |
| Official OpenAI Chat Adapter | `OpenAIChatLLMProvider` (`/v1/chat/completions`, `gpt-4o-mini` / `gpt-4o`, `json_object` mode) | **PASS** (MockTransport) / **BLOCKED** (Live API) | Verified via `httpx.MockTransport` |
| Official OpenAI Images Edit Adapter | `OpenAIImageEditProvider` (`/v1/images/edits`, `gpt-image-1`, multipart `image` + transparent-alpha `mask`) | **PASS** (MockTransport) / **BLOCKED** (Live API) | Verified via `httpx.MockTransport` |
| Async Submit + Poll Adapter | `RemoteInpaintingBackend` + `ProviderAdapter` (`GenericJSONProviderAdapter`) | **PASS** (MockTransport) | Verified via `httpx.MockTransport` |
| Retry, Backoff & Rate Limiting | `AIProvider._request_with_retry()` + `RateLimiter` (retries 429/5xx/timeouts with exponential backoff) | **PASS** | Automated 429 -> 200 retry test |
| Error Classification | `ProviderErrorCategory` (`NOT_CONFIGURED`, `AUTHENTICATION`, `RATE_LIMIT`, `TIMEOUT`, `VALIDATION`, `SERVER_ERROR`, `NETWORK_ERROR`) | **PASS** | Automated 401/429/missing-key tests |
| Cost & Telemetry Ledger | `CostLedger` / `CostRecord` tracking calls, tokens, images, estimated USD, latency, `is_mock` | **PASS** | Automated ledger test |
| Mock Isolation | `MockLLMProvider` (`is_mock=True`), `MockInpaintingBackend` (`is_mock=True`) | **PASS** | Explicitly marked mock |

> **Honesty Note:** Live external API calls (`SLSKIN_LIVE_AI_TEST=1`) are **BLOCKED** in this offline sandbox because no external API key is provisioned. All HTTP protocol, retry, error classification, and response parsing paths are verified via `httpx.MockTransport`.
