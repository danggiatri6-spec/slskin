# SLSkin M5.5 UV Calibration Readiness (`M5_5_UV_CALIBRATION_READINESS.md`)

**Branch:** `feat/m5-sl-asset-production`  
**Modules Audited:** `uv_regions.py`, `uv_island_detector.py`, `uv_calibration_session.py`, `mesh_importer.py`

---

## Audit Checklist

| Check | Status | Details |
| --- | --- | --- |
| Multi-Domain UV Separation | **PASS** | `SkinUVDomain` cleanly separates `head`, `upper_body`, and `lower_body` with independent textures, layers, and export targets. |
| UV Wireframe & Island Detection | **PASS** | `UVIslandDetector` groups connected UV triangles and detects island boundaries for edge bleed and seam repair. |
| Interactive Calibration & Profile Persistence | **PASS** | `UVCalibrationSession` supports polygon editing, left/right independent region calibration, coverage visualization, and JSON save/reload per `mesh_profile_id`. |
| Default SL Avatar UV Region Polygons | **PARTIAL** | Built-in default UV region coordinates are heuristic approximations designed around the procedural proxy / standard SL layout; exact commercial mesh heads (Lelutka, Catwa, Genus, etc.) require user calibration against imported `.dae`/`.obj` UV wireframes. |
| Bundled Real Commercial SL Mesh Files | **BLOCKED** | Third-party SL developer kits / commercial head `.dae` files are not redistributed in the repository due to licensing; importer & calibration tools are ready for user-supplied `.dae`/`.obj` assets. |
