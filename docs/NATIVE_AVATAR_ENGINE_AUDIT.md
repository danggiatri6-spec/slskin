# Native Avatar Engine Audit (2026-12-06)

## Scope

This audit inspects the current SLSkin branch `fix/photo2skin-face-uv-and-preserve-body-textures` at commit `e814d22a77c933318561ca7805d15c0560cad051`. It does not modify `main`, replace the existing paint system, or claim live Second Life Viewer compatibility.

## Confirmed repository facts

The repository contains native avatar reference files under `src/slskin_core/sl_native_assets/`:

| File | Repository size |
| --- | ---: |
| `avatar_head.llm` | 1,665,493 bytes |
| `avatar_upper_body.llm` | 929,297 bytes |
| `avatar_lower_body.llm` | 337,125 bytes |
| `avatar_lad.xml` | 354,436 bytes |

The XML parses as an avatar definition and contains 705 `param` elements, 617 `bone` elements, 255 `param_morph` elements, and 111 `volume_morph` elements. It is a substantially better source for a native appearance-parameter catalogue than the current hand-authored generic editor sliders.

The code already has:
- a binary LLM reader in `mesh/llm_importer.py`;
- a native-avatar assembly function, `load_native_sl_avatar()`;
- a COLLADA/OBJ importer;
- mesh, UV, skeleton, and skin-weight data containers;
- a morph engine and UV island/seam utilities.

## Critical gaps found

1. **The normal desktop session still starts with a procedural proxy.** `ProjectSession.__init__()` calls `_build_proxy_mesh_data()`, which calls `generate_builtin_sl_avatar("female")`. Native LLM resources are not the default active mesh.
2. **LLM morph data is parsed but not integrated.** `parse_llm_file()` stores embedded morphs in `LLMMeshRaw.morphs`; `load_native_sl_avatar()` only applies a selected male body morph and discards the parsed morph catalogue. It does not register native head shape targets with `MorphEngine`.
3. **The native loader attaches a test skeleton.** `load_native_sl_avatar()` calls `create_test_bento_skeleton()` and adds missing joint names under `mPelvis`. This is not a reconstructed official SL/Bento hierarchy and must not be described as production rig compatibility.
4. **Current built-in morph sliders are explicitly generic.** `create_builtin_editor_morphs()` marks each target `is_official_sl_morph=False`; it generates spatial masks from approximate centers/radii, not from avatar_lad parameters or official per-vertex morph deltas.
5. **Photo2Skin projection is not mesh-rasterized.** `project_photo_to_uv()` still uses landmark-based image warping and a heuristic horizontal view-angle weight. It does not project through the native mesh's UV triangles and barycentric coordinates.
6. **Documentation is inconsistent.** M7 docs say no native avatar mesh is bundled / a real SL mesh is blocked, while the current tree contains LLM avatar resources. The blocked test specifically asks for a separately supplied Bento DAE, which is a different validation target and can remain blocked.
7. **Asset provenance and redistribution terms are not recorded per file.** The project-level MIT declaration must not be treated as proof that bundled Linden Lab artwork is MIT. The upstream Second Life Viewer repository identifies viewer source as LGPL-2.1; Second Life's licensing documentation separately describes viewer artwork under CC BY-SA 3.0. The exact provenance and applicable notice for each bundled LLM/XML file must be verified and recorded before redistribution or packaging. Do not copy additional Blender or viewer code into the MIT project without a file-by-file license review.

## Recommended native architecture

- **Asset layer:** load the checked-in LLM geometry and avatar definition XML through a validated resource resolver. Preserve source hashes and per-file provenance/license metadata.
- **Parameter layer:** parse avatar_lad shape parameters into stable IDs, labels, min/max/default values, edit groups, and typed effects (mesh morph, skeleton/bone scale, volume morph). Exclude clothing, hair, tattoo, and other wearable-only controls from the face-shape panel.
- **Morph layer:** map embedded LLM morph names to sparse vertex deltas and combine them deterministically. Keep bone-scale parameters separate from vertex morphs; do not flatten all effects into generic vertex offsets.
- **Rig layer:** load the actual avatar skeleton hierarchy and bind data from the appropriate source asset. Validate parents, cycles, bind matrices, and weights; never synthesize missing joints under the pelvis as a compatibility shortcut.
- **UV layer:** rasterize mesh triangles into texture space and use barycentric interpolation for photo projection, then perform controlled seam padding/bleed. Bind every calibration profile to the exact mesh hash.
- **Session layer:** only switch the default session from proxy to native mesh after parser, topology, UV, skeleton, morph, export, and UI regression tests pass. Keep the proxy available as an explicit fallback.

## Blender reuse decision

Do not embed Blender or require it at runtime. Reimplement the required mesh/UV/morph operations against the existing NumPy data model, and consider separately licensed libraries only after compatibility and license review. Blender source is GPL-2.0-or-later, so copying Blender implementation code into this MIT-declared project would create a license conflict unless the distribution is deliberately relicensed/complied with.

## Validation status

- Repository tree and source code inspected: **PASS**.
- Presence of the four native avatar reference files: **PASS**.
- XML structural inventory: **PASS**.
- Binary LLM parser verified against the bundled files in a fresh local test run: **NOT YET VERIFIED**.
- Official skeleton/bind hierarchy reconstruction: **NOT IMPLEMENTED**.
- Official avatar_lad parameter-to-morph mapping: **NOT IMPLEMENTED**.
- True mesh-triangle photo-to-UV projection: **NOT IMPLEMENTED**.
- Live Second Life Viewer import/upload: **NOT VERIFIED**.
- Per-file asset license/provenance: **NEEDS REVIEW**.

## Next implementation slice

Implement a standalone, read-only avatar-definition parser and tests first. It should expose only shape parameters and their typed effects, preserve original parameter IDs/names, reject malformed ranges, and never mutate mesh data. Then connect validated embedded LLM morph deltas to the existing morph engine. In parallel, correct the asset manifest and licensing records once exact source provenance is established.
