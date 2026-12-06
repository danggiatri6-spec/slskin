"""CIELAB skin tone statistics and color harmonization."""

from __future__ import annotations

import numpy as np
from PIL import Image


def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """Convert uint8/float32 sRGB [0, 255] array (..., 3) to CIELAB."""
    srgb = np.clip(rgb.astype(np.float32) / 255.0, 0.0, 1.0)
    lin = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
    m = np.array(
        [
            [0.4124564, 0.3575761, 0.1804375],
            [0.2126729, 0.7151522, 0.0721750],
            [0.0193339, 0.1191920, 0.9503041],
        ],
        dtype=np.float32,
    )
    xyz = lin @ m.T
    xyz_ref = np.array([0.95047, 1.00000, 1.08883], dtype=np.float32)
    t = xyz / xyz_ref
    f = np.where(t > 0.008856, np.cbrt(t), 7.787 * t + 16.0 / 116.0)
    l_ch = 116.0 * f[..., 1] - 16.0
    a_ch = 500.0 * (f[..., 0] - f[..., 1])
    b_ch = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack([l_ch, a_ch, b_ch], axis=-1)


def lab_to_rgb(lab: np.ndarray) -> np.ndarray:
    """Convert CIELAB array (..., 3) back to uint8 sRGB [0, 255]."""
    fy = (lab[..., 0] + 16.0) / 116.0
    fx = lab[..., 1] / 500.0 + fy
    fz = fy - lab[..., 2] / 200.0
    f = np.stack([fx, fy, fz], axis=-1)
    t = np.where(f > 0.206893, f**3, (f - 16.0 / 116.0) / 7.787)
    xyz_ref = np.array([0.95047, 1.00000, 1.08883], dtype=np.float32)
    xyz = t * xyz_ref
    m_inv = np.array(
        [
            [3.2404542, -1.5371385, -0.4985314],
            [-0.9692660, 1.8760108, 0.0415560],
            [0.0556434, -0.2040259, 1.0572252],
        ],
        dtype=np.float32,
    )
    lin = np.clip(xyz @ m_inv.T, 0.0, 1.0)
    srgb = np.where(lin <= 0.0031308, lin * 12.92, 1.055 * (lin ** (1.0 / 2.4)) - 0.055)
    return np.clip(srgb * 255.0, 0.0, 255.0).astype(np.uint8)


def match_lab_skin_tone(
    source_rgba: Image.Image,
    target_rgba: Image.Image,
    mask: np.ndarray | None = None,
    protection_mask: np.ndarray | None = None,
) -> Image.Image:
    """Transfer CIELAB skin tone mean/std from `target_rgba` onto `source_rgba`."""
    src_arr = np.array(source_rgba.convert("RGBA"), dtype=np.uint8)
    tgt_arr = np.array(
        target_rgba.convert("RGBA").resize(source_rgba.size, Image.Resampling.BILINEAR),
        dtype=np.uint8,
    )
    src_lab = rgb_to_lab(src_arr[..., :3])
    tgt_lab = rgb_to_lab(tgt_arr[..., :3])

    active = (mask > 0.1) if mask is not None else np.ones(src_arr.shape[:2], dtype=bool)
    if not np.any(active):
        return source_rgba.convert("RGBA")

    # Exclude darkest 25% (pupils, lashes, brows) from skin-tone reference, then shift median
    # instead of scaling std so dark facial features retain their natural crisp contrast.
    active_l = src_lab[..., 0][active]
    l_thresh = float(np.percentile(active_l, 25))
    skin_core = active & (src_lab[..., 0] >= l_thresh)
    if not np.any(skin_core):
        skin_core = active

    out_lab = src_lab.copy()
    for ch in range(3):
        s_med = float(np.median(src_lab[..., ch][skin_core]))
        t_med = float(np.median(tgt_lab[..., ch][active]))
        out_lab[..., ch] = src_lab[..., ch] + (t_med - s_med)
    out_lab[..., 0] = np.clip(out_lab[..., 0], 0.0, 100.0)
    out_lab[..., 1] = np.clip(out_lab[..., 1], -128.0, 127.0)
    out_lab[..., 2] = np.clip(out_lab[..., 2], -128.0, 127.0)

    matched_rgb = lab_to_rgb(out_lab)
    out = src_arr.copy()
    blend = (mask[..., None] if mask is not None else 1.0) * (
        1.0 - protection_mask[..., None] if protection_mask is not None else 1.0
    )
    out[..., :3] = np.clip(
        matched_rgb.astype(np.float32) * blend
        + src_arr[..., :3].astype(np.float32) * (1.0 - blend),
        0,
        255,
    ).astype(np.uint8)
    return Image.fromarray(out, mode="RGBA")
