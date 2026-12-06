"""Inpainting preprocessing, skin-tone harmonization, strict mask compositing, and QA."""

from __future__ import annotations

import numpy as np
from PIL import Image
from pydantic import BaseModel

from slskin_core.mask_engine import compute_editable_mask, feather_mask


class InpaintQualityMetrics(BaseModel):
    """Automated quality & safety verification metrics for AI inpainting results."""

    non_editable_max_diff: float
    protected_max_diff: float
    edge_continuity_score: float
    size_matches: bool
    format_valid: bool
    is_blank: bool
    passed: bool


def match_skin_tone_and_luminance(
    source_rgba: Image.Image,
    generated_rgba: Image.Image,
    editable_mask: np.ndarray,
) -> Image.Image:
    """Match generated RGB mean/std inside editable_mask to the surrounding source skin."""
    src = np.array(source_rgba.convert("RGBA"), dtype=np.float32)
    gen = np.array(
        generated_rgba.convert("RGBA").resize(source_rgba.size, Image.Resampling.BILINEAR),
        dtype=np.float32,
    )
    active = editable_mask > 0.1
    if not np.any(active):
        return Image.fromarray(gen.astype(np.uint8), mode="RGBA")

    out = gen.copy()
    for ch in range(3):
        src_vals = src[..., ch][active]
        gen_vals = gen[..., ch][active]
        src_mean, src_std = float(np.mean(src_vals)), max(float(np.std(src_vals)), 1.0)
        gen_mean, gen_std = float(np.mean(gen_vals)), max(float(np.std(gen_vals)), 1.0)
        # Gentle luminance/tone alignment preserving local edits
        aligned = (gen[..., ch] - gen_mean) * (0.5 + 0.5 * (src_std / gen_std)) + (
            0.35 * src_mean + 0.65 * gen_mean
        )
        out[..., ch] = np.clip(aligned, 0.0, 255.0)
    return Image.fromarray(out.astype(np.uint8), mode="RGBA")


def composite_strict_masked(
    source_rgba: Image.Image,
    generated_rgba: Image.Image,
    editable_mask: np.ndarray,
    protection_mask: np.ndarray | None = None,
    feather_px: int = 4,
    match_tone: bool = True,
) -> tuple[Image.Image, np.ndarray]:
    """Composite generated result strictly inside Editable Mask with protection recovery.

    Guarantees:
    - Protected pixels (protection_mask > 0) are 100% restored from source_rgba.
    - Pixels outside editable_mask are 100% preserved from source_rgba.
    """
    strict_mask = compute_editable_mask(editable_mask, protection_mask)
    if feather_px > 0:
        feathered = feather_mask(strict_mask, feather_px)
        # Inward feathering: never bleed outside original editable_mask or into protection_mask
        strict_mask = np.where(editable_mask > 0.0, feathered, 0.0).astype(np.float32)
        if protection_mask is not None:
            strict_mask = compute_editable_mask(strict_mask, protection_mask)

    gen_img = (
        match_skin_tone_and_luminance(source_rgba, generated_rgba, strict_mask)
        if match_tone
        else generated_rgba.convert("RGBA").resize(source_rgba.size, Image.Resampling.BILINEAR)
    )

    src = np.array(source_rgba.convert("RGBA"), dtype=np.float32)
    gen = np.array(gen_img, dtype=np.float32)
    m = np.clip(strict_mask, 0.0, 1.0)[..., None]
    out = src * (1.0 - m) + gen * m
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGBA"), strict_mask


def validate_inpaint_quality(
    source_rgba: Image.Image,
    result_rgba: Image.Image,
    editable_mask: np.ndarray,
    protection_mask: np.ndarray | None = None,
) -> InpaintQualityMetrics:
    """Verify non-editable diff, protected diff, edge continuity, size/format, and non-blank."""
    size_matches = source_rgba.size == result_rgba.size
    format_valid = result_rgba.mode in ("RGB", "RGBA")
    src = np.array(source_rgba.convert("RGBA"), dtype=np.float32)
    res = np.array(result_rgba.convert("RGBA"), dtype=np.float32)

    is_blank = bool(np.std(res[..., :3]) < 1e-3)

    outside = editable_mask == 0.0
    non_editable_max_diff = (
        float(np.max(np.abs(src[outside] - res[outside]))) if np.any(outside) else 0.0
    )

    if protection_mask is not None and np.any(protection_mask >= 0.99):
        prot_idx = protection_mask >= 0.99
        protected_max_diff = float(np.max(np.abs(src[prot_idx] - res[prot_idx])))
    else:
        protected_max_diff = 0.0

    # Simple boundary gradient continuity score in [0, 1]
    grad_x = np.abs(np.diff(res[..., :3], axis=1, prepend=res[:, :1, :3]))
    mean_grad = float(np.mean(grad_x))
    edge_continuity_score = max(0.0, min(1.0, 1.0 - mean_grad / 255.0))

    passed = (
        size_matches
        and format_valid
        and not is_blank
        and non_editable_max_diff == 0.0
        and protected_max_diff == 0.0
    )
    return InpaintQualityMetrics(
        non_editable_max_diff=non_editable_max_diff,
        protected_max_diff=protected_max_diff,
        edge_continuity_score=edge_continuity_score,
        size_matches=size_matches,
        format_valid=format_valid,
        is_blank=is_blank,
        passed=passed,
    )


def extract_masked_layer_rgba(
    source_rgba: Image.Image,
    inpainted_rgba: Image.Image,
    editable_mask: np.ndarray,
    protection_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Extract an independent RGBA PaintLayer buffer containing only edited pixels.

    Pixels outside `editable_mask` or inside `protection_mask` have alpha = 0 so
    compositing this layer over `source_rgba` never alters protected or unselected areas.
    """
    strict = compute_editable_mask(editable_mask, protection_mask)
    inpainted = np.array(
        inpainted_rgba.convert("RGBA").resize(source_rgba.size, Image.Resampling.BILINEAR),
        dtype=np.uint8,
    )
    layer_buf = np.zeros_like(inpainted, dtype=np.uint8)
    active = strict > 0.01
    layer_buf[active, :3] = inpainted[active, :3]
    layer_buf[active, 3] = np.clip(strict[active] * 255.0, 0, 255).astype(np.uint8)
    return layer_buf
