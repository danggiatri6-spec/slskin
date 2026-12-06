# SLSkin M7.0 Real Mesh Import Report (`M7_REAL_MESH_IMPORT_REPORT.md`)

**Branch:** `feat/m6-1-live-provider-validation`  
**Status:** `REAL_SL_MESH_TEST=BLOCKED` (no licensed third-party SL Bento `.dae` present in sandbox)

---

## Audit Summary

| Check | Status | Notes |
| --- | --- | --- |
| Existing Repo Asset Scan (`*.dae`, `*.obj`) | **PASS** | Confirmed no unauthorized commercial SL mesh files in repo; procedural proxy is explicitly tagged `is_procedural_proxy=True`. |
| Real SL Mesh Test Entrypoint | **PASS** | `tests/test_m7_real_sl_compatibility.py::test_m7_real_sl_mesh_import_calibration_morph_and_export` validates Geometry, UVs, Normals, Materials, Skeleton, Skin Controller, Inverse Bind Matrices, Weights, and UV Islands when `SLSKIN_REAL_SL_MESH_PATH` is provided. |
| Live Commercial SL Bento `.dae` Import | **BLOCKED** | Blocked pending user-supplied licensed SL Bento `.dae` (see `M7_EXTERNAL_SL_ASSET_REQUIREMENTS.md`). |
