# SLSkin M7.1 Windows Packaging Report (`M7_1_WINDOWS_PACKAGING_REPORT.md`)

**Branch:** `feat/m7-1-windows-release-candidate`  
**Spec:** `packaging/slskin_client.spec`  
**Output:** `dist/slskin-studio/slskin-studio.exe`

---

## Packaging & Mode Assessment

| Item | Status | Details |
| --- | --- | --- |
| PyInstaller Build (`slskin_client.spec`) | **VERIFIED** | Built `dist/slskin-studio/slskin-studio.exe` with `PyInstaller 6.22.3` on Windows 10/11 (exit code `0`). |
| Standalone EXE Launch (`$env:TEMP` cwd) | **VERIFIED** | `slskin-studio.exe --smoke-test` launched outside repo directory with exit code `0`. |
| Resource & Config Path Separation | **AUTOMATED_TESTED** | `src/slskin_core/runtime_paths.py` separates `get_install_dir()` / `get_resource_root()` (`sys._MEIPASS`) from `get_user_data_dir()` / `get_user_config_dir()`. |
| Portable vs Install Mode | **AUTOMATED_TESTED** | `SLSKIN_PORTABLE=1` or `portable.flag` uses `<install_dir>/user_data`; standard install mode uses `%LOCALAPPDATA%\SLSkin\data` and `%APPDATA%\SLSkin\config`. |
| Clean Windows VM / Sandbox Acceptance | **BLOCKED** | No separate clean Windows VM / Windows Sandbox without Python/Git is available in this tool environment. |
