# SLSkin M7.1 Windows Release Candidate Report (`M7_1_RELEASE_CANDIDATE_REPORT.md`)

**Branch:** `feat/m7-1-windows-release-candidate`  
**Build Output:** `dist/slskin-studio/slskin-studio.exe` (PyInstaller 6.22.3)  
**Ruff Lint:** `All checks passed!` (0 errors)  
**Pytest Suite:** `74 passed, 2 skipped, 1 warning in 39.91s`

---

## Acceptance Matrix (VERIFIED / AUTOMATED_TESTED / BLOCKED)

| Item | Status | Evidence |
| --- | --- | --- |
| PyInstaller Standalone Build (`slskin-studio.exe`) | **VERIFIED** | Built with `PyInstaller 6.22.3` (`packaging/slskin_client.spec`), exit code `0`. |
| Standalone EXE Launch (`$env:TEMP` cwd) | **VERIFIED** | `slskin-studio.exe --smoke-test` exited with code `0` outside repo dir. |
| Runtime Paths (Install vs Portable Mode) | **AUTOMATED_TESTED** | `test_m7_1_runtime_paths_portable_install_and_log_sanitization` |
| Project Save / Reload & `.bak` Crash Recovery | **AUTOMATED_TESTED** | `test_m7_1_project_recovery_layers_masks_brushes_ai_history_and_crash_backup` |
| Security & Secret Redaction | **AUTOMATED_TESTED** | `test_m7_1_security_no_env_or_live_keys_in_packaging_and_src` + `sanitize_log_message()` |
| Full M0–M7.1 Regression Suite | **AUTOMATED_TESTED** | `74 passed, 2 skipped` (`LIVE_PROVIDER_TEST=BLOCKED`, `REAL_SL_MESH_TEST=BLOCKED`). |
| Clean Windows VM / Sandbox (No Python/Git/Dev Env) | **BLOCKED** | No separate VM or Windows Sandbox instance available in this tool environment. |
