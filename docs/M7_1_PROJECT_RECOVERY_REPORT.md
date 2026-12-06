# SLSkin M7.1 Project Recovery Report (`M7_1_PROJECT_RECOVERY_REPORT.md`)

**Branch:** `feat/m7-1-windows-release-candidate`  
**Modules:** `src/slskin_core/project_io.py`, `tests/test_m7_1_release_candidate.py`

---

## Recovery Verification (`test_m7_1_project_recovery_layers_masks_brushes_ai_history_and_crash_backup`)

| Item | Status | Details |
| --- | --- | --- |
| New / Save / Close / Reopen | **AUTOMATED_TESTED** | Full roundtrip via `save_project()` -> `load_project()`. |
| Multi-Layer RGBA Texture Recovery | **AUTOMATED_TESTED** | Exact pixel equality verified across layers. |
| Brush Params & Selection / Protection Masks | **AUTOMATED_TESTED** | `last_brush`, `active_selection`, and `protection_masks` restored accurately. |
| AI History Metadata Recovery | **AUTOMATED_TESTED** | `ai_history_count` and revision metadata preserved. |
| Crash-Safe Atomic Write & `.bak` Recovery | **AUTOMATED_TESTED** | `save_project()` writes `project.json.tmp` -> `os.replace()` after backing up `project.json.bak`; simulated `project.json` corruption recovers cleanly from `project.json.bak`. |
