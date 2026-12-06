"""Mask Engine for 2D/3D selection, protection masks, feathering, dilation, and UV mapping."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from slskin_core.assets import ProtectionRegion
from slskin_core.creator import SelectionMask
from slskin_core.paint_engine import uv_to_pixel


def binarize_mask(mask: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """Convert a float32 [0, 1] mask into a strict boolean mask."""
    return mask >= threshold


def dilate_erode_mask(mask: np.ndarray, pixels: int) -> np.ndarray:
    """Dilate (pixels > 0) or erode (pixels < 0) a float32 [0, 1] mask."""
    if pixels == 0:
        return mask
    img = Image.fromarray(np.clip(mask * 255.0, 0, 255).astype(np.uint8), mode="L")
    ksize = abs(int(pixels)) * 2 + 1
    if pixels > 0:
        filtered = img.filter(ImageFilter.MaxFilter(size=ksize))
    else:
        filtered = img.filter(ImageFilter.MinFilter(size=ksize))
    return np.array(filtered, dtype=np.float32) / 255.0


def feather_mask(mask: np.ndarray, feather_px: int) -> np.ndarray:
    """Apply Gaussian feathering to a float32 [0, 1] mask."""
    if feather_px <= 0:
        return mask
    img = Image.fromarray(np.clip(mask * 255.0, 0, 255).astype(np.uint8), mode="L")
    blurred = img.filter(ImageFilter.GaussianBlur(radius=float(feather_px)))
    return np.array(blurred, dtype=np.float32) / 255.0


def select_3d_triangles_in_radius(
    center_xyz: tuple[float, float, float],
    radius: float,
    vertices: np.ndarray,
    indices: np.ndarray,
) -> list[int]:
    """Return triangle face indices whose centroids lie within `radius` of `center_xyz`."""
    tris = indices.reshape(-1, 3)
    centroids = (
        vertices[tris[:, 0], :3] + vertices[tris[:, 1], :3] + vertices[tris[:, 2], :3]
    ) / 3.0
    c = np.array(center_xyz, dtype=np.float32)
    dists = np.linalg.norm(centroids - c, axis=1)
    return [int(i) for i in np.where(dists <= radius)[0]]


def rasterize_3d_triangles_to_uv(
    face_indices: list[int],
    vertices: np.ndarray,
    indices: np.ndarray,
    width: int,
    height: int,
) -> np.ndarray:
    """Map selected 3D mesh triangles to a 2D UV mask, handling UV seam wrapping."""
    img = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(img)
    tris = indices.reshape(-1, 3)

    for fidx in face_indices:
        if fidx < 0 or fidx >= len(tris):
            continue
        i0, i1, i2 = tris[fidx]
        uvs = [vertices[i0, 6:8], vertices[i1, 6:8], vertices[i2, 6:8]]
        u_vals = [float(uv[0]) for uv in uvs]

        # Handle UV seam crossing (e.g. u wrapping between 0.95 and 0.05)
        if max(u_vals) - min(u_vals) > 0.5:
            pts_left = [
                uv_to_pixel(u - 1.0 if u > 0.5 else u, float(uv[1]), width, height)
                for u, uv in zip(u_vals, uvs, strict=True)
            ]
            pts_right = [
                uv_to_pixel(u + 1.0 if u < 0.5 else u, float(uv[1]), width, height)
                for u, uv in zip(u_vals, uvs, strict=True)
            ]
            draw.polygon(pts_left, fill=255)
            draw.polygon(pts_right, fill=255)
        else:
            pts = [uv_to_pixel(float(uv[0]), float(uv[1]), width, height) for uv in uvs]
            draw.polygon(pts, fill=255)

    return np.array(img, dtype=np.float32) / 255.0


def rasterize_selection(
    selection: SelectionMask | None,
    width: int,
    height: int,
    vertices: np.ndarray | None = None,
    indices: np.ndarray | None = None,
) -> np.ndarray:
    """Rasterize any SelectionMask (rect/polygon/brush/3D surface) with dilate/feather/invert."""
    if selection is None:
        return np.zeros((height, width), dtype=np.float32)

    img = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(img)

    if (
        selection.mode == "surface_3d"
        and selection.face_indices_3d
        and vertices is not None
        and indices is not None
    ):
        mask = rasterize_3d_triangles_to_uv(
            selection.face_indices_3d, vertices, indices, width, height
        )
    elif selection.mode == "brush" and selection.brush_points_uv:
        r = max(1, int(round(selection.brush_radius_px)))
        pts = [uv_to_pixel(pt.u, pt.v, width, height) for pt in selection.brush_points_uv]
        for idx, (x1, y1) in enumerate(pts):
            draw.ellipse([x1 - r, y1 - r, x1 + r, y1 + r], fill=255)
            if idx > 0:
                x0, y0 = pts[idx - 1]
                steps = max(1, int(math.ceil(math.hypot(x1 - x0, y1 - y0) / max(r * 0.4, 1.0))))
                for s in range(1, steps):
                    t = s / steps
                    xm = x0 + (x1 - x0) * t
                    ym = y0 + (y1 - y0) * t
                    draw.ellipse([xm - r, ym - r, xm + r, ym + r], fill=255)
        mask = np.array(img, dtype=np.float32) / 255.0
    elif len(selection.polygon_uv) >= 3:
        pts = [uv_to_pixel(pt.u, pt.v, width, height) for pt in selection.polygon_uv]
        draw.polygon(pts, fill=255)
        mask = np.array(img, dtype=np.float32) / 255.0
    else:
        return np.zeros((height, width), dtype=np.float32)

    if selection.inverted:
        mask = 1.0 - mask
    if selection.dilate_erode_px != 0:
        mask = dilate_erode_mask(mask, selection.dilate_erode_px)
    if selection.feather_px > 0:
        mask = feather_mask(mask, selection.feather_px)
    return np.clip(mask, 0.0, 1.0).astype(np.float32)


def compute_editable_mask(
    selection_mask: np.ndarray,
    protection_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Editable Mask = Selection Mask * (1 - Protection Mask). Protection has highest priority."""
    if protection_mask is None:
        return np.clip(selection_mask, 0.0, 1.0).astype(np.float32)
    editable = selection_mask * (1.0 - np.clip(protection_mask, 0.0, 1.0))
    return np.clip(editable, 0.0, 1.0).astype(np.float32)


def rasterize_protection_regions(
    regions: list[ProtectionRegion],
    width: int,
    height: int,
    custom_protection_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Build combined float32 [0, 1] protection mask from semantic regions and custom mask."""
    prot = (
        custom_protection_mask.astype(np.float32, copy=True)
        if custom_protection_mask is not None
        else np.zeros((height, width), dtype=np.float32)
    )
    img = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(img)

    for reg in regions:
        strength = int(round(reg.strength * 255))
        if reg.region_id == "facial_landmarks":
            # Protect eyes and lips region on SL Head UV
            draw.ellipse([width * 0.28, height * 0.36, width * 0.44, height * 0.46], fill=strength)
            draw.ellipse([width * 0.56, height * 0.36, width * 0.72, height * 0.46], fill=strength)
            draw.ellipse([width * 0.39, height * 0.60, width * 0.61, height * 0.72], fill=strength)
        elif reg.region_id == "nose_ala":
            draw.ellipse([width * 0.43, height * 0.50, width * 0.57, height * 0.59], fill=strength)
        elif reg.region_id == "eyes_lips_contour":
            draw.ellipse([width * 0.29, height * 0.37, width * 0.43, height * 0.45], fill=strength)
            draw.ellipse([width * 0.57, height * 0.37, width * 0.71, height * 0.45], fill=strength)

    semantic_prot = np.array(img, dtype=np.float32) / 255.0
    return np.clip(np.maximum(prot, semantic_prot), 0.0, 1.0).astype(np.float32)


def apply_masked_inpaint(
    source_rgba: Image.Image,
    generated_rgba: Image.Image,
    editable_mask: np.ndarray,
) -> Image.Image:
    """Blend `generated_rgba` into `source_rgba` strictly inside `editable_mask`.

    Pixels where editable_mask == 0.0 (protected or outside selection) are 100% preserved.
    """
    src = np.array(source_rgba.convert("RGBA"), dtype=np.float32)
    gen = np.array(
        generated_rgba.convert("RGBA").resize(source_rgba.size, Image.Resampling.BILINEAR),
        dtype=np.float32,
    )
    m = np.clip(editable_mask, 0.0, 1.0)[..., None]
    out = src * (1.0 - m) + gen * m
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGBA")


def save_mask_png(mask: np.ndarray, path: str | Path) -> Path:
    """Save float32 [0, 1] mask to lossless grayscale PNG."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.fromarray(np.clip(mask * 255.0, 0, 255).astype(np.uint8), mode="L")
    img.save(out_path)
    return out_path


def load_mask_png(path: str | Path) -> np.ndarray:
    """Load grayscale PNG mask back to float32 [0, 1]."""
    img = Image.open(path).convert("L")
    return np.array(img, dtype=np.float32) / 255.0
