# SLSkin M5.5 Texture Export Audit (`M5_5_TEXTURE_EXPORT_AUDIT.md`)

**Branch:** `feat/m5-sl-asset-production`  
**Modules Audited:** `texture_exporter.py`, `edge_bleed.py`, `tga_writer.py`, `uv_island_detector.py`, `project_io.py`

---

## Audit Checklist

| Check | Status | Details |
| --- | --- | --- |
| Export Resolutions (512 / 1024 / 2048) | **PASS** | `texture_exporter.py` supports `512`, `1024`, and `2048` output resolutions per UV domain (`head`, `upper_body`, `lower_body`). |
| PNG Export (RGBA / RGB) | **PASS** | Exports straight-alpha RGBA or opaque RGB PNGs matching exact requested dimensions. |
| TGA Export (Type-2 Uncompressed) | **PASS** | `tga_writer.py` writes valid 18-byte TGA header (image type `2`, 32-bit BGRA / 24-bit BGR, top-to-bottom descriptor `0x20`/`0x28`), verified via byte-level channel order test in `test_tga_channel_order_and_cross_island_bleed_isolation`. |
| UV Island Edge Bleed Isolation | **PASS** | `edge_bleed.py` dilates foreground pixels into background (`alpha == 0`) up to `padding_px` while respecting island/mask boundaries so adjacent UV islands do not bleed into each other. |
| Project Save / Load Fidelity | **PASS** | `project_io.py` preserves layer `blend_mode`, `opacity`, `lock_alpha`, `parent_group_id`, and pixel buffers at native resolution. |
