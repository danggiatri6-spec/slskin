# SLSkin M7.2 Portable & Install Mode Report (`M7_2_PORTABLE_INSTALL_REPORT.md`)

**Branch:** `feat/m7-2-release-acceptance`  
**Modules:** `src/slskin_core/runtime_paths.py`, `tests/test_m7_2_real_world_acceptance.py`

---

## Mode Isolation Verification (`test_m7_2_portable_and_install_modes_no_confusion`)

| Mode | Data Dir | Config Dir | Status |
| --- | --- | --- | --- |
| Standard Install Mode | `%LOCALAPPDATA%\SLSkin\data` | `%APPDATA%\SLSkin\config` | **AUTOMATED_TESTED** |
| `portable.flag` Adjacent to EXE | `<install_dir>/user_data` | `<install_dir>/user_config` | **AUTOMATED_TESTED** |
| `SLSKIN_PORTABLE=1` Env Var | `<install_dir>/user_data` | `<install_dir>/user_config` | **AUTOMATED_TESTED** |
| Standalone EXE Launch (`$env:TEMP\slskin_m72_clean_run`) | Separated from `dist/slskin-studio` | Separated from `dist/slskin-studio` | **VERIFIED** (`STANDALONE_EXE_EXIT=0`) |
| Clean Windows VM / Sandbox (No Python/Git) | N/A | N/A | **BLOCKED** (`CLEAN_VM_TEST=BLOCKED`) |
