# Robin Wood / native Second Life Head UV calibration

The supplied Robin Wood 2005 head template is retained as the visual reference for anatomical layout. The actual texture-island boundary is now derived from the bundled native Second Life `avatar_head.llm` mesh, not copied from a hand-drawn polygon.

## Mesh-derived UV mask

- `load_native_sl_avatar(domain=HEAD)` loads the official native head mesh.
- The loader exposes its real UV vertices, triangle indices and vertex normals.
- SLSkin's coordinate conversion maps the Second Life +X-forward direction to viewer +Z-forward.
- `rasterize_front_uv_island_mask` selects front-facing triangles by averaged vertex normal, maps mesh V (bottom-up) to image Y (top-down), and rasterizes the triangles with antialiased edges.
- The result is cached by output resolution and used by the photo projection pipeline.
- Detached back-facing/side-facing UV islands are excluded by triangle orientation rather than guessed from a static 2D ellipse.

## Current anatomical warp anchors

The photo warp still uses the Robin Wood reference's calibrated anatomical target points for brows, eyes, nose, lips, chin, hairline, temples, cheeks and jaw. The mesh-derived mask now guarantees that output is clipped to actual front-facing native-head UV triangles.

These anatomical target points are a reference calibration, not yet automatically extracted from mesh geometry. A future calibration pass should locate the anatomical anchors from the native head mesh topology/geometry and replace the remaining hand-authored target coordinates.

## Compatibility

This calibration applies to the bundled classic SL system head mesh. EvoX and third-party heads must use their own imported mesh UVs and mesh-specific calibration; they must not silently inherit classic SL UV coordinates.


## Imported head profiles

Photo2Skin now accepts an optional `head_mesh` on `Photo2SkinPipeline`. Its own UVs, triangle indices and normals are used to rasterize the front-facing UV mask. The pipeline deliberately rejects an imported head mesh unless mesh-specific `custom_pairs` are supplied. This prevents a third-party/EvoX mesh from silently receiving classic SL anatomical target coordinates. The mesh-specific correspondence set must be calibrated for that head before processing.

For a mesh-specific anatomical calibration, `build_mesh_alignment_pairs` resolves each named photo landmark to a UV point using a selected mesh triangle plus barycentric weights. This ties the target coordinate to the actual imported mesh topology and keeps the calibration portable across texture resolutions. The caller supplies and persists the face-index/barycentric profile for that exact mesh; no automatic anatomical classification is claimed.


## Persistent mesh-specific calibration profiles

- `MeshUVCalibrationProfile` stores named anatomical anchors as (triangle index, barycentric weights).
- `mesh_uv_fingerprint` hashes the exact vertex positions, UVs, face indices and normals, including shapes and dtypes.
- `Photo2SkinPipeline` validates the profile fingerprint against the supplied mesh at construction; a profile from a different mesh/topology is rejected.
- During each photo conversion, the pipeline maps that photo's detected left/right eye, nose tip, mouth corners and chin to the profile's mesh UV anchors. This makes the source photo landmarks dynamic while the target UV anchors remain tied to the exact head mesh.
- Explicit custom correspondences remain available for advanced workflows. A custom mesh without a matching profile or explicit correspondences is rejected.

The profile provides a safe, reusable calibration mechanism. It does not automatically discover where the eyes, nose or mouth are on an arbitrary mesh: a calibration author must still identify the correct mesh triangles and barycentric positions once per head.


## Dense full-face controls

The photo side can now generate 29 named control points from the detected facial landmarks: brow/eye contours, nose bridge/tip/wings, lip contours, chin, face boundary, hairline, temples, cheeks and jaw. A per-head calibration profile may provide any subset of these controls, but must include both eye centers, nose tip, both mouth corners and chin. The pipeline resolves the profile's triangle/barycentric UV references and feeds all supplied controls into the TPS warp. Profiles with more contour controls constrain the warp over the entire face rather than relying only on six central points.

## Interactive head-mesh calibration workflow

The Creator workspace now exposes a dedicated **头部锚点校准** tab. It draws
the active mesh UV triangles, lets the operator choose one of the 29 named
anatomical controls, and click the corresponding location on the Head UV
island. Each click is resolved to a triangle index plus barycentric weights;
the profile is therefore attached to actual mesh topology rather than stored
as a free-floating pixel coordinate.

Profiles can be saved to and loaded from JSON. Loading verifies the complete
mesh fingerprint (positions, normals, UV coordinates, and triangle indices)
before restoring anchors. A profile for a different mesh is rejected. The six
required controls (left/right eye centers, nose tip, left/right mouth corners,
and chin) must be present before Photo2Skin can use the profile. Optional
contour controls improve the warp when calibrated.

The selected profile is shared through `ProjectSession` and passed to the
Photo2Skin pipeline only for Head conversion. Upper Body and Lower Body
conversion remain on their independent domain path. Switching/importing a
different mesh clears the previous profile to prevent accidental reuse.

This is an operator-guided calibration step, not automatic anatomical
recognition on an arbitrary imported mesh. The UV wireframe is visible in the
calibration tab; the operator must identify each landmark location correctly.
A real-photo projection preview and visual acceptance on representative
third-party/EvoX heads remain required before declaring those mesh families
production-ready.
