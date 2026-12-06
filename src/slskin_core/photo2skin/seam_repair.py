"""UV Seam color matching & local feathering repair without cross-island bleeding."""

from __future__ import annotations

import numpy as np
from PIL import Image

from slskin_core.uv import UVSeam


def repair_uv_seams(
    texture_rgba: Image.Image,
    seams: list[UVSeam],
    *,
    island_mask: np.ndarray | None = None,
    protection_mask: np.ndarray | None = None,
    radius_px: int = 4,
) -> Image.Image:
    """Sample both sides of each UVSeam and blend their boundary colors smoothly."""
    arr = np.array(texture_rgba.convert("RGBA"), dtype=np.float32)
    if not seams:
        return texture_rgba.convert("RGBA")

    h, w = arr.shape[:2]
    out = arr.copy()
    for seam in seams:
        for (ua, va), (ub, vb) in ((seam.uv_a0, seam.uv_b0), (seam.uv_a1, seam.uv_b1)):
            xa = max(0, min(w - 1, int(round(ua * (w - 1)))))
            ya = max(0, min(h - 1, int(round((1.0 - va) * (h - 1)))))
            xb = max(0, min(w - 1, int(round(ub * (w - 1)))))
            yb = max(0, min(h - 1, int(round((1.0 - vb) * (h - 1)))))

            if island_mask is not None and not (island_mask[ya, xa] and island_mask[yb, xb]):
                continue
            avg_rgb = 0.5 * (arr[ya, xa, :3] + arr[yb, xb, :3])
            for cx, cy in ((xa, ya), (xb, yb)):
                x0, x1 = max(0, cx - radius_px), min(w, cx + radius_px + 1)
                y0, y1 = max(0, cy - radius_px), min(h, cy + radius_px + 1)
                yy, xx = np.ogrid[y0:y1, x0:x1]
                dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
                w_mat = np.clip(1.0 - dist / max(radius_px, 1), 0.0, 1.0) * 0.65
                if island_mask is not None:
                    w_mat = w_mat * island_mask[y0:y1, x0:x1]
                if protection_mask is not None:
                    w_mat = w_mat * (1.0 - protection_mask[y0:y1, x0:x1])
                out[y0:y1, x0:x1, :3] = avg_rgb * w_mat[..., None] + out[y0:y1, x0:x1, :3] * (
                    1.0 - w_mat[..., None]
                )
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGBA")
