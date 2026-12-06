# SLSkin M7.1 Security Audit (`M7_1_SECURITY_AUDIT.md`)

**Branch:** `feat/m7-1-windows-release-candidate`

---

## Audit Checklist

| Check | Status | Details |
| --- | --- | --- |
| API Keys Env-Only | **AUTOMATED_TESTED** | Keys read strictly from environment variables (`SLSKIN_OPENAI_API_KEY`, `SLSKIN_AI_API_KEY`); never hardcoded. |
| No Secrets in Project Files | **AUTOMATED_TESTED** | `test_m7_1_project_recovery_layers_masks_brushes_ai_history_and_crash_backup` verifies `project.json` contains no `SLSKIN_OPENAI_API_KEY` or `sk-` tokens. |
| Log Secret Redaction | **AUTOMATED_TESTED** | `sanitize_log_message()` redacts `sk-...` and `Bearer ...` tokens (`[REDACTED_CREDENTIAL]`). |
| No `.env` / Keys in Packaging or Git | **VERIFIED** | `.gitignore` blocks `.env`, `.env.*`, `*.key`, `*.pem`, `assets/commercial/`; `test_m7_1_security_no_env_or_live_keys_in_packaging_and_src` passes. |
| Offline Startup Without API Key | **VERIFIED** | Local Creator, Photo2Skin, Morph, and SL Export work with zero API keys configured. |
