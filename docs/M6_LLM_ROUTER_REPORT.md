# SLSkin M6 LLM Intent Router Report (`M6_LLM_ROUTER_REPORT.md`)

**Branch:** `feat/m6-real-ai-engine`  
**Modules:** `src/slskin_cloud/engine/llm_router.py`, `src/slskin_cloud/engine/router.py`, `src/slskin_core/creator.py`

---

## Summary

| Feature | Status | Details |
| --- | --- | --- |
| Natural Language Categories | **PASS** | Supports `skin_texture`, `eyebrows`, `eyelashes`, `makeup`, `pores_wrinkles`, `morph` (nose bridge/chin/cheekbones), `skin_tone`, and `multi_target`. |
| Structured `AIEditPlan` Output | **PASS** | Populates `intent`, `target_region`, `operation`, `prompt`, `strength`, `selection_mask`, `protection_mask`, `preserve_features`, `model`, `revision_id`, `planner_mode`. |
| Live LLM JSON Mode | **PASS** (MockTransport) / **BLOCKED** (Live API) | `LLMIntentRouter` calls `OpenAIChatLLMProvider.complete_json()` when credentials are present (`planner_mode="llm"`). |
| Offline Rule Fallback | **PASS** | When no API key is configured, falls back deterministically (`planner_mode="rule_fallback"`). |
| Mask Engine Guardrail | **PASS** | Sets `mask_bypass_forbidden=True` and `requires_selection_mask=True` for texture/makeup edits; LLM cannot overwrite the full texture unmasked. |
