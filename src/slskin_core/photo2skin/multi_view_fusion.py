"""Confidence-weighted multi-view UV texture fusion."""

from __future__ import annotations

import numpy as np
from PIL import Image


def fuse_multi_view_uv(
    views: list[tuple[Image.Image, np.ndarray]],
    base_template: Image.Image,
) -> tuple[Image.Image, np.ndarray]:
    """Fuse multiple (warped_uv_rgba, confidence_mask) views over `base_template`."""
    size = base_template.size
    base_arr = np.array(base_template.convert("RGBA"), dtype=np.float32)
    if not views:
        return base_template.convert("RGBA"), np.zeros((size[1], size[0]), dtype=np.float32)

    weight_sum = np.zeros((size[1], size[0]), dtype=np.float32)
    rgb_acc = np.zeros((size[1], size[0], 3), dtype=np.float32)

    for img, conf in views:
        arr = np.array(
            img.convert("RGBA").resize(size, Image.Resampling.BILINEAR), dtype=np.float32
        )
        c = np.clip(conf, 0.0, 1.0) * (arr[..., 3] / 255.0)
        rgb_acc += arr[..., :3] * c[..., None]
        weight_sum += c

    total_conf = np.clip(weight_sum, 0.0, 1.0)
    safe_w = np.where(weight_sum > 1e-5, weight_sum, 1.0)[..., None]
    fused_rgb = np.where(weight_sum[..., None] > 1e-5, rgb_acc / safe_w, base_arr[..., :3])

    out = np.zeros_like(base_arr)
    out[..., :3] = fused_rgb * total_conf[..., None] + base_arr[..., :3] * (
        1.0 - total_conf[..., None]
    )
    out[..., 3] = base_arr[..., 3]
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGBA"), total_conf
