# Robin Wood SL Head UV calibration

Reference: the 1024x1024 Robin Wood / SL Avatar Head UV template supplied in the Photo2Skin project conversation.

## Mapping contract

- The large upper UV island is the continuous front-face target.
- Detached lower islands (ears and neck) are not painted by a frontal portrait.
- The wireframe and colored island borders in the reference are calibration guides, not skin pixels.
- One complete portrait is warped into the front-face island. Eyes, nose, lips, cheeks and forehead remain connected source pixels.
- The UV image coordinates in the calibration are normalized from the top-left. Conversion to mesh UV (where V is bottom-up) happens only at the mesh/UV boundary.

## Calibration anchors

The anatomical control points are aligned to the visible template: eye line near y=0.22, nose tip near y=0.326, mouth near y=0.407, and chin near y=0.515. The full-face outer controls extend to x=0.035..0.965 and y=0.055..0.575.

The face-island silhouette is encoded in `uv_projection.py` as an antialiased polygon. Additional TPS contour anchors constrain the hairline, temples, cheeks and jaw rather than stretching between only four corner controls. It intentionally stops above the detached ear/neck islands. Only the island outline receives a narrow feather; there is no per-feature blur.

## Important limitation

This is a reference-image calibration for the Robin Wood layout, not a substitute for reading UV coordinates from an imported head mesh. Imported meshes with a different UV layout must supply a mesh-specific calibration/profile. Do not silently apply these anchors to EvoX or other creator-specific UV layouts.
