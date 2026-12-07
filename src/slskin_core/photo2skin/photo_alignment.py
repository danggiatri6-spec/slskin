"""Non-linear Thin-Plate Spline (TPS) & affine landmark-to-UV facial alignment."""

from __future__ import annotations

import hashlib

import numpy as np
from PIL import Image
from pydantic import BaseModel

from slskin_core.photo2skin.distortion_correction import _bilinear_sample_rgba
from slskin_core.photo2skin.landmark_detector import FacialLandmarks


class AlignmentPointPair(BaseModel):
    """Correspondence between photo normalized coords and target UV coords."""

    photo_xy: tuple[float, float]
    uv: tuple[float, float]




class MeshUVCalibrationProfile(BaseModel):
    """Mesh-specific anatomical anchors stored as triangle/barycentric references."""

    mesh_fingerprint: str
    anchor_faces: dict[str, tuple[int, tuple[float, float, float]]]


def mesh_uv_fingerprint(mesh_data: object) -> str:
    """Return a stable fingerprint for mesh geometry, UVs, topology and normals."""
    digest = hashlib.sha256()
    for name in ("positions", "uvs", "faces", "normals"):
        if not hasattr(mesh_data, name):
            raise TypeError(f"Mesh data is missing required buffer: {name}")
        array = np.ascontiguousarray(np.asarray(getattr(mesh_data, name)))
        digest.update(name.encode("ascii"))
        digest.update(str(array.shape).encode("ascii"))
        digest.update(array.dtype.str.encode("ascii"))
        digest.update(array.tobytes())
    return digest.hexdigest()


MESH_ALIGNMENT_ANCHOR_NAMES = (
    "brow_left",
    "brow_right",
    "eye_outer_left",
    "eye_center_left",
    "eye_inner_left",
    "eye_inner_right",
    "eye_center_right",
    "eye_outer_right",
    "nose_bridge",
    "nose_tip",
    "nose_wing_left",
    "nose_wing_right",
    "mouth_corner_left",
    "lip_top",
    "lip_bottom",
    "mouth_corner_right",
    "chin",
    "face_top_left",
    "face_top_right",
    "face_bottom_left",
    "face_bottom_right",
    "hairline_left",
    "hairline_right",
    "temple_left",
    "temple_right",
    "cheek_left",
    "cheek_right",
    "jaw_left",
    "jaw_right",
)


def build_photo_alignment_points(
    landmarks: FacialLandmarks,
) -> dict[str, tuple[float, float]]:
    """Create named photo-space controls for the full facial surface and contour."""
    src_points, _ = _build_sl_head_tps_correspondences(landmarks)
    return {
        name: (float(point[0]), float(point[1]))
        for name, point in zip(MESH_ALIGNMENT_ANCHOR_NAMES, src_points, strict=True)
    }


def build_mesh_alignment_pairs(
    mesh_data: object,
    photo_points: dict[str, tuple[float, float]],
    anchor_faces: dict[str, tuple[int, tuple[float, float, float]]],
) -> list[AlignmentPointPair]:
    """Resolve per-head anatomical anchors from mesh face/barycentric UV references.

    Each anchor is bound to a triangle in the selected head mesh, avoiding
    hard-coded Robin Wood pixel coordinates. The face index and barycentric
    coordinates are stored in a head-specific calibration profile by the caller.
    """
    unknown = sorted(set(anchor_faces) - set(photo_points))
    if unknown:
        raise ValueError(f"Mesh calibration contains unknown photo anchors: {unknown}")
    required = {
        "eye_center_left",
        "eye_center_right",
        "nose_tip",
        "mouth_corner_left",
        "mouth_corner_right",
        "chin",
    }
    missing = sorted(required - set(anchor_faces))
    if missing:
        raise ValueError(f"Mesh calibration is missing required anatomical anchors: {missing}")

    faces = np.asarray(getattr(mesh_data, "faces"), dtype=np.int64)
    uvs = np.asarray(getattr(mesh_data, "uvs"), dtype=np.float64)
    pairs: list[AlignmentPointPair] = []
    for name, (face_index, barycentric) in anchor_faces.items():
        photo_xy = photo_points[name]
        if face_index < 0 or face_index >= len(faces):
            raise ValueError(f"Mesh anchor '{name}' references invalid face {face_index}")
        weights = np.asarray(barycentric, dtype=np.float64)
        if weights.shape != (3,) or not np.isfinite(weights).all():
            raise ValueError(f"Mesh anchor '{name}' must have three finite barycentric weights")
        if np.any(weights < -1e-6) or not np.isclose(float(np.sum(weights)), 1.0, atol=1e-4):
            raise ValueError(
                f"Mesh anchor '{name}' barycentric weights must be nonnegative and sum to 1"
            )
        uv = weights @ uvs[faces[face_index]]
        if not np.isfinite(uv).all() or np.any(uv < 0.0) or np.any(uv > 1.0):
            raise ValueError(f"Mesh anchor '{name}' resolves outside the 0..1 UV tile")
        pairs.append(
            AlignmentPointPair(
                photo_xy=photo_xy,
                uv=(float(uv[0]), float(uv[1])),
            )
        )
    return pairs


def _solve_affine_2d(
    src_pts: np.ndarray, dst_pts: np.ndarray
) -> tuple[float, float, float, float, float, float]:
    """Solve least-squares 2D affine transform mapping dst (UV pixel) -> src (photo pixel)."""
    n = len(dst_pts)
    a_mat = np.zeros((2 * n, 6), dtype=np.float64)
    b_vec = np.zeros((2 * n,), dtype=np.float64)
    for i in range(n):
        dx, dy = dst_pts[i]
        sx, sy = src_pts[i]
        a_mat[2 * i] = [dx, dy, 1.0, 0.0, 0.0, 0.0]
        a_mat[2 * i + 1] = [0.0, 0.0, 0.0, dx, dy, 1.0]
        b_vec[2 * i] = sx
        b_vec[2 * i + 1] = sy
    params, _, _, _ = np.linalg.lstsq(a_mat, b_vec, rcond=None)
    return tuple(float(x) for x in params)  # type: ignore[return-value]


def _solve_tps_2d(
    src_pts: np.ndarray, dst_pts: np.ndarray, reg: float = 1e-4
) -> np.ndarray:
    """Solve 2D Thin-Plate Spline mapping dst (normalized UV) -> src (normalized photo)."""
    k = len(dst_pts)
    diff = dst_pts[:, None, :] - dst_pts[None, :, :]
    r2 = np.sum(diff * diff, axis=2)
    k_mat = r2 * np.log(r2 + 1e-12)
    np.fill_diagonal(k_mat, 0.0)
    k_mat += reg * np.eye(k, dtype=np.float64)

    p_mat = np.hstack([np.ones((k, 1), dtype=np.float64), dst_pts])
    l_mat = np.zeros((k + 3, k + 3), dtype=np.float64)
    l_mat[:k, :k] = k_mat
    l_mat[:k, k:] = p_mat
    l_mat[k:, :k] = p_mat.T

    y_mat = np.zeros((k + 3, 2), dtype=np.float64)
    y_mat[:k] = src_pts

    try:
        weights = np.linalg.solve(l_mat, y_mat)
    except np.linalg.LinAlgError:
        weights, _, _, _ = np.linalg.lstsq(l_mat, y_mat, rcond=None)
    return weights


def _evaluate_tps_grid(
    weights: np.ndarray, dst_pts: np.ndarray, grid_size: int
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate solved TPS weights on a uniform normalized `[0, 1]` grid."""
    lin = np.linspace(0.0, 1.0, grid_size, dtype=np.float64)
    gy, gx = np.meshgrid(lin, lin, indexing="ij")
    pts = np.stack([gx.ravel(), gy.ravel()], axis=1)

    diff = pts[:, None, :] - dst_pts[None, :, :]
    r2 = np.sum(diff * diff, axis=2)
    u_mat = r2 * np.log(r2 + 1e-12)

    p_mat = np.hstack([np.ones((len(pts), 1), dtype=np.float64), pts])
    design = np.hstack([u_mat, p_mat])
    mapped = design @ weights

    sx_norm = mapped[:, 0].reshape(grid_size, grid_size).astype(np.float32)
    sy_norm = mapped[:, 1].reshape(grid_size, grid_size).astype(np.float32)
    return sx_norm, sy_norm


def _warp_tps_rgba_and_mask(
    photo_rgba: Image.Image,
    skin_mask: np.ndarray,
    src_pts_norm: np.ndarray,
    dst_pts_norm: np.ndarray,
    target_size: int,
) -> tuple[Image.Image, np.ndarray]:
    """Warp RGBA photo & mask into target UV space using smooth Thin-Plate Spline sampling."""
    weights = _solve_tps_2d(src_pts_norm, dst_pts_norm)
    grid_size = min(128, target_size)
    sx_coarse, sy_coarse = _evaluate_tps_grid(weights, dst_pts_norm, grid_size)

    if grid_size != target_size:
        sx_img = Image.fromarray(sx_coarse, mode="F").resize(
            (target_size, target_size), resample=Image.Resampling.BILINEAR
        )
        sy_img = Image.fromarray(sy_coarse, mode="F").resize(
            (target_size, target_size), resample=Image.Resampling.BILINEAR
        )
        sx_norm = np.array(sx_img, dtype=np.float32)
        sy_norm = np.array(sy_img, dtype=np.float32)
    else:
        sx_norm = sx_coarse
        sy_norm = sy_coarse

    pw, ph = photo_rgba.size
    photo_arr = np.array(photo_rgba.convert("RGBA"), dtype=np.float32)
    sx_px = sx_norm * max(float(pw - 1), 1.0)
    sy_px = sy_norm * max(float(ph - 1), 1.0)

    warped_arr = _bilinear_sample_rgba(photo_arr, sx_px, sy_px)
    warped_img = Image.fromarray(np.clip(warped_arr, 0, 255).astype(np.uint8), mode="RGBA")

    mh, mw = skin_mask.shape[:2]
    mx_px = sx_norm * max(float(mw - 1), 1.0)
    my_px = sy_norm * max(float(mh - 1), 1.0)
    warped_mask = _bilinear_sample_rgba(skin_mask[..., None].astype(np.float32), mx_px, my_px)[
        ..., 0
    ]
    return warped_img, np.clip(warped_mask, 0.0, 1.0).astype(np.float32)


def _build_sl_head_tps_correspondences(
    landmarks: FacialLandmarks,
) -> tuple[np.ndarray, np.ndarray]:
    """Build normalized anatomical and contour controls mapping photo -> Robin Wood SL Head UV."""
    le = np.array(landmarks.left_eye, dtype=np.float64)
    re = np.array(landmarks.right_eye, dtype=np.float64)
    nose = np.array(landmarks.nose_tip, dtype=np.float64)
    ml = np.array(landmarks.mouth_left, dtype=np.float64)
    mr = np.array(landmarks.mouth_right, dtype=np.float64)
    chin = np.array(landmarks.chin, dtype=np.float64)

    eye_mid = 0.5 * (le + re)
    mouth_mid = 0.5 * (ml + mr)
    ed = max(float(np.hypot(*(re - le))), 0.10)
    u_vec = (re - le) / ed
    v_vec = np.array([-u_vec[1], u_vec[0]], dtype=np.float64)
    fh = max(float(np.dot(chin - eye_mid, v_vec)), 0.15)

    src_pts = np.array(
        [
            le - 0.13 * fh * v_vec,  # brow_L
            re - 0.13 * fh * v_vec,  # brow_R
            le - 0.16 * ed * u_vec,  # eye_outer_L
            le,  # eye_center_L
            le + 0.18 * ed * u_vec,  # eye_inner_L
            re - 0.18 * ed * u_vec,  # eye_inner_R
            re,  # eye_center_R
            re + 0.16 * ed * u_vec,  # eye_outer_R
            eye_mid + 0.10 * fh * v_vec,  # nose_bridge
            nose,  # nose_tip
            nose - 0.18 * ed * u_vec + 0.03 * fh * v_vec,  # nose_wing_L
            nose + 0.18 * ed * u_vec + 0.03 * fh * v_vec,  # nose_wing_R
            ml,  # mouth_corner_L
            mouth_mid - 0.035 * fh * v_vec,  # lip_top
            mouth_mid + 0.045 * fh * v_vec,  # lip_bot
            mr,  # mouth_corner_R
            chin,  # chin
            eye_mid - 2.00 * ed * u_vec - 0.62 * fh * v_vec,  # full-face top-left
            eye_mid + 2.00 * ed * u_vec - 0.62 * fh * v_vec,  # full-face top-right
            eye_mid - 2.00 * ed * u_vec + 1.18 * fh * v_vec,  # full-face lower-left
            eye_mid + 2.00 * ed * u_vec + 1.18 * fh * v_vec,  # full-face lower-right
            eye_mid - 1.65 * ed * u_vec - 0.62 * fh * v_vec,  # hairline-left
            eye_mid + 1.65 * ed * u_vec - 0.62 * fh * v_vec,  # hairline-right
            eye_mid - 2.05 * ed * u_vec + 0.10 * fh * v_vec,  # temple-left
            eye_mid + 2.05 * ed * u_vec + 0.10 * fh * v_vec,  # temple-right
            eye_mid - 1.85 * ed * u_vec + 0.78 * fh * v_vec,  # cheek-left
            eye_mid + 1.85 * ed * u_vec + 0.78 * fh * v_vec,  # cheek-right
            eye_mid - 0.72 * ed * u_vec + 1.18 * fh * v_vec,  # jaw-left
            eye_mid + 0.72 * ed * u_vec + 1.18 * fh * v_vec,  # jaw-right
        ],
        dtype=np.float64,
    )

    # Robin Wood 2005 SL Head UV template calibration (1024x1024 reference).
    # Coordinates below are image-space normalized (top-left origin), not mesh UV v.
    # The front-face island occupies the upper UV island; ears/neck are separate islands.
    # Lower-face anchors deliberately extend below the mouth to avoid vertical compression.
    dst_pts = np.array(
        [
            [0.381, 0.192],  # brow_L
            [0.619, 0.192],  # brow_R
            [0.353, 0.221],  # eye_outer_L
            [0.387, 0.219],  # eye_center_L
            [0.441, 0.223],  # eye_inner_L
            [0.559, 0.223],  # eye_inner_R
            [0.613, 0.219],  # eye_center_R
            [0.647, 0.221],  # eye_outer_R
            [0.500, 0.252],  # nose_bridge
            [0.500, 0.326],  # nose_tip
            [0.442, 0.337],  # nose_wing_L
            [0.558, 0.337],  # nose_wing_R
            [0.426, 0.407],  # mouth_corner_L
            [0.500, 0.394],  # lip_top
            [0.500, 0.429],  # lip_bot
            [0.574, 0.407],  # mouth_corner_R
            [0.500, 0.515],  # chin
            [0.035, 0.055],  # front-island upper-left extent
            [0.965, 0.055],  # front-island upper-right extent
            [0.035, 0.575],  # front-island lower-left extent
            [0.965, 0.575],  # front-island lower-right extent
            [0.160, 0.020],  # hairline-left
            [0.840, 0.020],  # hairline-right
            [0.005, 0.200],  # temple-left
            [0.995, 0.200],  # temple-right
            [0.010, 0.450],  # cheek-left
            [0.990, 0.450],  # cheek-right
            [0.340, 0.555],  # jaw-left
            [0.660, 0.555],  # jaw-right
        ],
        dtype=np.float64,
    )
    return src_pts, dst_pts


def warp_photo_to_uv_landmarks(
    photo_rgba: Image.Image,
    skin_mask: np.ndarray,
    landmarks: FacialLandmarks,
    target_size: int = 1024,
    custom_pairs: list[AlignmentPointPair] | None = None,
) -> tuple[Image.Image, np.ndarray]:
    """Warp photo & feature mask into SL UV space via non-linear TPS (or affine fallback)."""
    if custom_pairs and len(custom_pairs) >= 3:
        if len(custom_pairs) >= 6:
            src_norm = np.array([p.photo_xy for p in custom_pairs], dtype=np.float64)
            dst_norm = np.array([[p.uv[0], 1.0 - p.uv[1]] for p in custom_pairs], dtype=np.float64)
            return _warp_tps_rgba_and_mask(photo_rgba, skin_mask, src_norm, dst_norm, target_size)

        pw, ph = photo_rgba.size
        src_pts = np.array([[p.photo_xy[0] * pw, p.photo_xy[1] * ph] for p in custom_pairs])
        dst_pts = np.array(
            [[p.uv[0] * target_size, (1.0 - p.uv[1]) * target_size] for p in custom_pairs]
        )
        coeffs = _solve_affine_2d(src_pts, dst_pts)
        warped_img = photo_rgba.transform(
            (target_size, target_size),
            Image.Transform.AFFINE,
            coeffs,
            resample=Image.Resampling.BILINEAR,
        )
        mask_img = Image.fromarray(
            np.clip(skin_mask * 255.0, 0, 255).astype(np.uint8), mode="L"
        )
        warped_mask = mask_img.transform(
            (target_size, target_size),
            Image.Transform.AFFINE,
            coeffs,
            resample=Image.Resampling.BILINEAR,
        )
        return warped_img, np.array(warped_mask, dtype=np.float32) / 255.0

    src_norm, dst_norm = _build_sl_head_tps_correspondences(landmarks)
    return _warp_tps_rgba_and_mask(photo_rgba, skin_mask, src_norm, dst_norm, target_size)

def locate_uv_triangle_barycentric(
    mesh_data: object,
    uv_point: tuple[float, float],
    *,
    tolerance: float = 1e-5,
) -> tuple[int, tuple[float, float, float]]:
    """Locate a UV point on the mesh and return its face index and barycentric weights.

    If multiple triangles contain a point on a shared edge, choose the triangle
    where the point is most interior. This makes interactive calibration stable
    when a user clicks directly on a UV seam.
    """
    point = np.asarray(uv_point, dtype=np.float64)
    if point.shape != (2,) or not np.isfinite(point).all():
        raise ValueError("UV point must contain two finite coordinates")
    if np.any(point < 0.0) or np.any(point > 1.0):
        raise ValueError("UV point must lie inside the 0..1 tile")

    faces = np.asarray(getattr(mesh_data, "faces"), dtype=np.int64)
    uvs = np.asarray(getattr(mesh_data, "uvs"), dtype=np.float64)
    if faces.ndim != 2 or faces.shape[1] != 3 or uvs.ndim != 2 or uvs.shape[1] != 2:
        raise ValueError("Mesh must provide triangular faces and Nx2 UV coordinates")

    matches: list[tuple[float, int, tuple[float, float, float]]] = []
    for face_index, face in enumerate(faces):
        tri = uvs[face]
        edge_a = tri[1] - tri[0]
        edge_b = tri[2] - tri[0]
        matrix = np.column_stack((edge_a, edge_b))
        try:
            local = np.linalg.solve(matrix, point - tri[0])
        except np.linalg.LinAlgError:
            continue
        w1, w2 = float(local[0]), float(local[1])
        weights = (1.0 - w1 - w2, w1, w2)
        if min(weights) >= -tolerance and max(weights) <= 1.0 + tolerance:
            normalized = np.clip(np.asarray(weights, dtype=np.float64), 0.0, 1.0)
            normalized /= float(np.sum(normalized))
            bary = tuple(float(value) for value in normalized)
            matches.append((min(bary), face_index, bary))

    if not matches:
        raise ValueError(f"No mesh UV triangle contains point ({point[0]:.6f}, {point[1]:.6f})")
    _, face_index, barycentric = max(matches, key=lambda item: (item[0], -item[1]))
    return face_index, barycentric
