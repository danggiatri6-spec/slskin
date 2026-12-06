"""Procedural test mesh and SL UV test texture generators (zero external software dependencies)."""

from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageDraw

from slskin_core.assets import SkinUVDomain


def generate_test_uv_texture(
    domain: SkinUVDomain = SkinUVDomain.HEAD,
    size: int = 512,
) -> Image.Image:
    """Generate a realistic UV test texture with skin tone gradient, UV grid, and SL landmarks."""
    palette = {
        SkinUVDomain.HEAD: (224, 178, 152),
        SkinUVDomain.UPPER_BODY: (218, 172, 146),
        SkinUVDomain.LOWER_BODY: (212, 166, 140),
        SkinUVDomain.EYES: (120, 155, 185),
    }
    base_r, base_g, base_b = palette.get(domain, (220, 175, 150))

    # Subtle radial skin shading
    y_idx, x_idx = np.mgrid[0:size, 0:size].astype(np.float32)
    cx, cy = size * 0.5, size * 0.5
    dist = np.sqrt(((x_idx - cx) / (size * 0.5)) ** 2 + ((y_idx - cy) / (size * 0.5)) ** 2)
    shade = np.clip(1.06 - 0.18 * dist, 0.78, 1.06)

    arr = np.zeros((size, size, 4), dtype=np.uint8)
    arr[..., 0] = np.clip(base_r * shade, 0, 255).astype(np.uint8)
    arr[..., 1] = np.clip(base_g * shade, 0, 255).astype(np.uint8)
    arr[..., 2] = np.clip(base_b * shade, 0, 255).astype(np.uint8)
    arr[..., 3] = 255

    img = Image.fromarray(arr, mode="RGBA")
    draw = ImageDraw.Draw(img)

    # UV reference grid
    step = max(size // 8, 32)
    for pos in range(0, size, step):
        draw.line([(pos, 0), (pos, size)], fill=(255, 255, 255, 55), width=1)
        draw.line([(0, pos), (size, pos)], fill=(255, 255, 255, 55), width=1)

    if domain == SkinUVDomain.HEAD:
        # Draw subtle SL Head UV landmark guides (eyes, nose bridge, lips)
        draw.ellipse(
            [size * 0.30, size * 0.38, size * 0.42, size * 0.44],
            outline=(110, 75, 65, 160),
            width=2,
        )
        draw.ellipse(
            [size * 0.58, size * 0.38, size * 0.70, size * 0.44],
            outline=(110, 75, 65, 160),
            width=2,
        )
        draw.line(
            [(size * 0.50, size * 0.38), (size * 0.50, size * 0.58)],
            fill=(150, 100, 85, 150),
            width=2,
        )
        draw.arc(
            [size * 0.41, size * 0.62, size * 0.59, size * 0.70],
            start=10,
            end=170,
            fill=(168, 92, 92, 180),
            width=3,
        )

    draw.text((12, 12), f"SL UV: {domain.value.upper()} ({size}x{size})", fill=(45, 32, 28, 220))
    return img


def generate_test_avatar_mesh(stacks: int = 24, slices: int = 32) -> tuple[np.ndarray, np.ndarray]:
    """Generate a UV-mapped procedural avatar head/bust test mesh (x,y,z, nx,ny,nz, u,v)."""
    verts: list[list[float]] = []
    indices: list[int] = []

    for i in range(stacks + 1):
        v = i / stacks
        phi = math.pi * v
        y = math.cos(phi) * 0.85
        r = max(0.02, math.sin(phi) * 0.68)
        for j in range(slices + 1):
            u = j / slices
            theta = 2.0 * math.pi * u
            x = r * math.cos(theta)
            z = r * math.sin(theta)
            length = math.sqrt(x * x + y * y + z * z) or 1.0
            verts.append([x, y, z, x / length, y / length, z / length, u, 1.0 - v])

    stride = slices + 1
    for i in range(stacks):
        for j in range(slices):
            a = i * stride + j
            b = a + stride
            indices.extend([a, b, a + 1, b, b + 1, a + 1])

    return np.array(verts, dtype="f4"), np.array(indices, dtype="i4")
