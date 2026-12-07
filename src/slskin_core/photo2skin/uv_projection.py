"""Photo-to-UV projection using the native Second Life head mesh UVs."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from slskin_core.photo2skin.landmark_detector import FacialLandmarks
from slskin_core.photo2skin.photo_alignment import AlignmentPointPair, warp_photo_to_uv_landmarks
from slskin_core.photo2skin.photo_parser import PhotoViewAngle


def rasterize_front_uv_island_mask(
    uvs: np.ndarray,
    faces: np.ndarray,
    normals: np.ndarray,
    target_size: int = 1024,
    *,
    front_normal_threshold: float = 0.15,
    face_range: tuple[int, int] | None = None,
) -> np.ndarray:
    """Rasterize front-facing head triangles from real mesh UVs.

    SLSkin's native SL mesh loader converts Second Life +X-forward normals to
    viewer +Z-forward normals. Only triangles whose averaged vertex normal
    faces forward are painted. UV V is bottom-up in the mesh and is flipped
    here to image-space top-down coordinates.
    """
    uv_array = np.asarray(uvs, dtype=np.float64)
    face_array = np.asarray(faces, dtype=np.int64)
    normal_array = np.asarray(normals, dtype=np.float64)
    if uv_array.ndim != 2 or uv_array.shape[1] != 2:
        raise ValueError("uvs must have shape (N, 2)")
    if normal_array.ndim != 2 or normal_array.shape[1] != 3:
        raise ValueError("normals must have shape (N, 3)")
    if face_array.ndim != 2 or face_array.shape[1] != 3:
        raise ValueError("faces must have shape (M, 3)")
    if len(uv_array) != len(normal_array):
        raise ValueError("UV and normal vertex counts differ")
    if face_range is not None:
        if (
            len(face_range) != 2
            or face_range[0] < 0
            or face_range[1] <= face_range[0]
            or face_range[1] > len(face_array)
        ):
            raise ValueError("Head face range is invalid for the supplied mesh")
        face_array = face_array[face_range[0] : face_range[1]]
    if len(face_array) == 0:
        raise ValueError("Head mesh contains no triangles")
    if np.any(face_array < 0) or np.any(face_array >= len(uv_array)):
        raise ValueError("Face indices exceed UV vertex array")

    scale = 4
    canvas_size = target_size * scale
    canvas = Image.new("L", (canvas_size, canvas_size), 0)
    draw = ImageDraw.Draw(canvas)
    selected = 0

    for tri in face_array:
        tri_normals = normal_array[tri]
        mean_normal = np.mean(tri_normals, axis=0)
        normal_length = float(np.linalg.norm(mean_normal))
        if normal_length < 1e-8 or mean_normal[2] / normal_length < front_normal_threshold:
            continue

        tri_uv = uv_array[tri]
        if not np.isfinite(tri_uv).all():
            continue
        # Reject triangles outside the standard SL texture tile rather than
        # clamping them into a false edge strip.
        if np.any(tri_uv < -1e-5) or np.any(tri_uv > 1.00001):
            continue
        points = [
            (
                int(round(float(u) * (canvas_size - 1))),
                int(round((1.0 - float(v)) * (canvas_size - 1))),
            )
            for u, v in tri_uv
        ]
        draw.polygon(points, fill=255)
        selected += 1

    if selected == 0:
        raise ValueError("No front-facing UV triangles found in the head mesh")

    mask = canvas.resize((target_size, target_size), Image.Resampling.LANCZOS)
    # A sub-pixel edge transition hides raster stair-stepping only. The photo
    # itself stays continuous; no eye/nose/mouth feature regions are blurred.
    mask = mask.filter(ImageFilter.GaussianBlur(radius=max(0.55, target_size / 1024 * 0.7)))
    return np.asarray(mask, dtype=np.float32) / 255.0


@lru_cache(maxsize=2)
def _load_native_front_face_mask(target_size: int) -> np.ndarray:
    """Build and cache the front UV mask from the bundled official SL head."""
    from slskin_core.assets import SkinUVDomain
    from slskin_core.mesh.llm_importer import load_native_sl_avatar

    head_mesh = load_native_sl_avatar(domain=SkinUVDomain.HEAD)
    return rasterize_front_uv_island_mask(
        head_mesh.uvs,
        head_mesh.faces,
        head_mesh.normals,
        target_size,
    )


def mesh_front_face_uv_mask(mesh_data: object, target_size: int = 1024) -> np.ndarray:
    """Rasterize the supplied mesh's own front-facing UV triangles."""
    required = ("uvs", "faces", "normals")
    missing = [name for name in required if not hasattr(mesh_data, name)]
    if missing:
        raise TypeError(f"Mesh data is missing required buffers: {', '.join(missing)}")
    domain_ranges = getattr(mesh_data, "domain_face_ranges", None) or {}
    head_range = domain_ranges.get("head")
    if head_range is None:
        # A standalone imported head mesh has no domain ranges and is treated
        # as entirely Head. Combined system avatars must expose the Head range.
        profile_name = str(getattr(getattr(mesh_data, "profile", None), "name", ""))
        if profile_name.startswith("sl_native_"):
            raise ValueError("Combined native SL avatar is missing its Head face range")
    return rasterize_front_uv_island_mask(
        getattr(mesh_data, "uvs"),
        getattr(mesh_data, "faces"),
        getattr(mesh_data, "normals"),
        target_size,
        face_range=head_range,
    )


def robin_wood_front_face_mask(target_size: int = 1024) -> np.ndarray:
    """Return the bundled classic SL head's mesh-derived front UV mask."""
    return _load_native_front_face_mask(int(target_size)).copy()


def project_photo_to_uv(
    photo_rgba: Image.Image,
    skin_mask: np.ndarray,
    landmarks: FacialLandmarks,
    *,
    view_angle: PhotoViewAngle = PhotoViewAngle.FRONT,
    target_size: int = 1024,
    custom_pairs: list[AlignmentPointPair] | None = None,
    mesh_data: object | None = None,
) -> tuple[Image.Image, np.ndarray]:
    """Warp one continuous portrait into front-facing triangles of the target head UVs."""
    warped_img, warped_mask = warp_photo_to_uv_landmarks(
        photo_rgba, skin_mask, landmarks, target_size=target_size, custom_pairs=custom_pairs
    )

    u_grid = np.linspace(0.0, 1.0, target_size, dtype=np.float32)[None, :]
    if view_angle == PhotoViewAngle.LEFT:
        angle_weight = np.exp(-((u_grid - 0.28) ** 2) / (2.0 * 0.18**2))
    elif view_angle == PhotoViewAngle.RIGHT:
        angle_weight = np.exp(-((u_grid - 0.72) ** 2) / (2.0 * 0.18**2))
    else:
        angle_weight = np.ones_like(u_grid)

    island_mask = (
        mesh_front_face_uv_mask(mesh_data, target_size)
        if mesh_data is not None
        else robin_wood_front_face_mask(target_size)
    )
    conf = np.clip(warped_mask * angle_weight * island_mask, 0.0, 1.0).astype(np.float32)
    return warped_img, conf
