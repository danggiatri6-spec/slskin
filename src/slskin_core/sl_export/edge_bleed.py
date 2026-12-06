"""UV Island Edge Bleed (dilates valid island border pixels outward, never altering interior)."""

from __future__ import annotations

import numpy as np
from PIL import Image


def apply_uv_island_edge_bleed(
    image: Image.Image,
    island_mask: np.ndarray,
    *,
    padding_px: int = 16,
    flatten_alpha: bool = False,
) -> Image.Image:
    """Propagate valid UV island edge colors outward by `padding_px` without touching interior."""
    arr = np.array(image.convert("RGBA"), dtype=np.uint8)
    valid = island_mask.astype(bool).copy()
    if arr.shape[:2] != valid.shape:
        raise ValueError("island_mask dimensions must match image dimensions.")

    out = arr.copy()
    # Prevent transparent black contamination on valid border
    if flatten_alpha:
        out[..., 3] = 255

    filled = valid.copy()
    for _ in range(max(0, int(padding_px))):
        newly_filled = filled.copy()
        acc_rgb = np.zeros((arr.shape[0], arr.shape[1], 3), dtype=np.float32)
        cnt = np.zeros((arr.shape[0], arr.shape[1]), dtype=np.float32)

        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            shifted_mask = np.roll(filled, shift=(dy, dx), axis=(0, 1))
            shifted_rgb = np.roll(out[..., :3], shift=(dy, dx), axis=(0, 1)).astype(np.float32)
            # Zero out wrap-around edges
            if dy == 1:
                shifted_mask[0, :] = False
            elif dy == -1:
                shifted_mask[-1, :] = False
            if dx == 1:
                shifted_mask[:, 0] = False
            elif dx == -1:
                shifted_mask[:, -1] = False

            take = (~filled) & shifted_mask
            acc_rgb += shifted_rgb * take[..., None]
            cnt += take

        update = cnt > 0
        if not np.any(update):
            break
        out[update, :3] = np.clip(acc_rgb[update] / cnt[update, None], 0, 255).astype(np.uint8)
        out[update, 3] = 255 if flatten_alpha else 255
        newly_filled |= update
        filled = newly_filled

    # Guarantee interior UV island pixels are 100% untouched
    out[valid, :3] = arr[valid, :3]
    out[valid, 3] = 255 if flatten_alpha else arr[valid, 3]
    return Image.fromarray(out, mode="RGBA")
