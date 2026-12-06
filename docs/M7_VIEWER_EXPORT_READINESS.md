# SLSkin M7.0 Viewer Export Readiness Report (`M7_VIEWER_EXPORT_READINESS.md`)

**Branch:** `feat/m6-1-live-provider-validation`  
**Module:** `src/slskin_core/sl_export/viewer_package.py`

---

## Export Bundle Verification (`test_m7_viewer_export_package_readiness`)

| Item | Status | Details |
| --- | --- | --- |
| COLLADA 1.4.1 (`version="1.4.1"`) | **PASS** | Verified directly via `xml.etree.ElementTree` on exported `.dae`. |
| `Z_UP` & Meter Unit Conversion | **PASS** | `<up_axis>Z_UP</up_axis>` and `<unit meter="1.0" name="meter"/>` verified. |
| Joint Hierarchy, Skin Controller, Inverse Bind Matrices, Weights | **PASS** | Exported with `M @ mat @ M^-1` joint matrix transform and normalized `<= 4` bone weights. |
| Texture PNG & TGA (with Edge Bleed) | **PASS** | Exports `head_skin.png` and `head_skin.tga` (Type-2 uncompressed BGRA). |
| Independent `export_manifest.json` | **PASS** | Records `dae_self_check_passed: true`, `is_procedural_proxy`, and `sl_viewer_import_verified: false`. |
| Live SL Viewer / Aditi Grid Upload | **BLOCKED** | No Second Life Viewer / Aditi grid environment available in local sandbox. |
