# SLSkin M7.1 Runtime Dependency Report (`M7_1_RUNTIME_DEPENDENCY_REPORT.md`)

**Branch:** `feat/m7-1-windows-release-candidate`

---

## Bundled Runtime Dependencies

| Dependency | Inclusion Status | Notes |
| --- | --- | --- |
| Python 3.12.8 Runtime (`python312.dll`) | **VERIFIED** | Bundled by PyInstaller; end-user does not need Python installed. |
| PySide6 (`QtCore`, `QtGui`, `QtWidgets`, `QtOpenGL`, `QtOpenGLWidgets`) | **VERIFIED** | Bundled via PyInstaller Qt hooks; verified by `slskin-studio.exe --smoke-test`. |
| ModernGL & `glcontext` | **VERIFIED** | Explicitly listed in `hiddenimports` in `packaging/slskin_client.spec`. |
| `slskin_core`, `slskin_cloud`, `httpx`, `pydantic`, `PIL`, `numpy` | **VERIFIED** | Included in bundle; `pytest`, `ruff`, `uvicorn` excluded. |
