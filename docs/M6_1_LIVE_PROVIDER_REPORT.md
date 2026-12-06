# SLSkin M6.1 Live Provider Validation Report (`M6_1_LIVE_PROVIDER_REPORT.md`)

**Branch:** `feat/m6-1-live-provider-validation`  
**Live API Key Present:** `False` (`SLSKIN_OPENAI_API_KEY`, `OPENAI_API_KEY`, `SLSKIN_AI_API_KEY`, `SLSKIN_LIVE_AI_TEST` all unset in sandbox)

---

## Official API Compatibility Audit & Fixes

| Item | Finding & Fix | Status |
| --- | --- | --- |
| OpenAI `/v1/images/edits` `response_format` | `gpt-image-1` rejects `response_format="b64_json"` (HTTP 400) and returns `b64_json` natively; fixed `OpenAIImageEditProvider.edit_image()` to only pass `response_format` for `dall-e-2`. | **PASS** (MockTransport) |
| OpenAI `/v1/images/edits` `size` constraints | `gpt-image-1` only accepts `1024x1024`, `1536x1024`, `1024x1536`, `auto`; added size normalization before upload and local resize back to source dimensions. | **PASS** (MockTransport) |
| Transparent-alpha Mask Convention | `OpenAIImageEditProvider` inverts `editable_mask_l` (`255 -> alpha 0`) so OpenAI edits only the selected region. | **PASS** (MockTransport) |
| Error Classification & Retry | `401/403` -> `AUTHENTICATION` (non-retryable), `429` -> `RATE_LIMIT` (retryable), `5xx` -> `SERVER_ERROR` (retryable), timeout -> `TIMEOUT`. | **PASS** (MockTransport) |
| Live OpenAI Chat & Image Edit Execution | `test_m6_1_live_openai_chat_and_image_edit` | **BLOCKED** (`SLSKIN_LIVE_AI_TEST=1` / `SLSKIN_OPENAI_API_KEY` not provisioned) |
