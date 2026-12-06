# SLSkin M7.0 External SL Asset Requirements (`M7_EXTERNAL_SL_ASSET_REQUIREMENTS.md`)

To execute live real Second Life asset validation (`test_m7_real_sl_mesh_import_calibration_morph_and_export`), supply a **legally licensed** Second Life Bento Head/Body COLLADA `.dae` Developer Kit file.

## Required Asset Specifications
- **Format:** COLLADA 1.4.1 (`.dae`)
- **Required Data:**
  - `<geometry>` with vertex positions, vertex normals, UV coordinates (`TEXCOORD`), and `<triangles>`/`<polylist>`
  - `<controller><skin>` with Bento joint hierarchy (`mHead`, `mNeck`, `mFace*`, etc.), `<bind_shape_matrix>`, `INV_BIND_MATRIX`, and normalized vertex weights
- **How to Run Live Validation:**
  1. Place your licensed `.dae` at `assets/sl_test_bento_head.dae` **or** set environment variable `SLSKIN_REAL_SL_MESH_PATH=/path/to/your_bento_head.dae`.
  2. Run: `.\.venv\Scripts\pytest.exe tests\test_m7_real_sl_compatibility.py -v`
- **Licensing & Git Hygiene:** Do **not** commit third-party commercial Developer Kit `.dae` files (`assets/commercial/` is gitignored).
