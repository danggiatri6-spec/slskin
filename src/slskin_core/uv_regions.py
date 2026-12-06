"""SL Skin UV semantic region system with per-mesh UV layout isolation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from pydantic import BaseModel, Field

from slskin_core.assets import SkinUVDomain
from slskin_core.paint_engine import uv_to_pixel

REQUIRED_HEAD_REGIONS = (
    "forehead",
    "left_eye_area",
    "right_eye_area",
    "nose_bridge",
    "nose_ala_left",
    "nose_ala_right",
    "left_cheek",
    "right_cheek",
    "upper_lip",
    "lower_lip",
    "chin",
    "neck",
)


class UVRegion(BaseModel):
    """Semantic anatomical region mapped to a specific Mesh's UV layout."""

    region_id: str
    name: str
    uv_domain: SkinUVDomain = SkinUVDomain.HEAD
    mesh_profile: str = Field(
        default="sl_standard_v1",
        description="Mesh topology identifier; different SL heads have distinct UV layouts.",
    )
    uv_bounds: tuple[float, float, float, float] = Field(
        description="(u_min, v_min, u_max, v_max) in normalized [0, 1] UV space."
    )
    polygon_uv: list[tuple[float, float]] = Field(
        default_factory=list,
        description="Optional calibrated polygon vertices in [0, 1] UV space.",
    )
    calibration_status: str = Field(
        default="UNVERIFIED",
        description="UNVERIFIED | CALIBRATED",
    )
    mask_ref: str | None = None
    editable: bool = True
    protection_constraints: list[str] = Field(default_factory=list)


class UVRegionProfile(BaseModel):
    """Collection of UVRegions isolated to a specific SL Mesh topology."""

    mesh_profile: str
    regions: dict[str, UVRegion] = Field(default_factory=dict)

    def get_region(self, region_id: str) -> UVRegion:
        if region_id not in self.regions:
            raise KeyError(f"Region '{region_id}' not found in mesh profile '{self.mesh_profile}'.")
        return self.regions[region_id]

    def rasterize_region_mask(self, region_id: str, width: int, height: int) -> np.ndarray:
        """Rasterize a UVRegion's polygon or UV bounds into a float32 [0, 1] mask."""
        reg = self.get_region(region_id)
        img = Image.new("L", (width, height), 0)
        draw = ImageDraw.Draw(img)
        if len(reg.polygon_uv) >= 3:
            pts = [uv_to_pixel(u, v, width, height) for u, v in reg.polygon_uv]
            draw.polygon(pts, fill=255)
        else:
            u0, v0, u1, v1 = reg.uv_bounds
            x0, y1 = uv_to_pixel(u0, v0, width, height)
            x1, y0 = uv_to_pixel(u1, v1, width, height)
            draw.ellipse([min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)], fill=255)
        return np.array(img, dtype=np.float32) / 255.0

    def set_region_polygon(self, region_id: str, polygon_uv: list[tuple[float, float]]) -> UVRegion:
        """Calibrate a region with an explicit UV polygon and mark it CALIBRATED."""
        if len(polygon_uv) < 3:
            raise ValueError("Calibrated region polygon requires at least 3 UV points.")
        reg = self.get_region(region_id)
        us = [p[0] for p in polygon_uv]
        vs = [p[1] for p in polygon_uv]
        reg.polygon_uv = [(float(u), float(v)) for u, v in polygon_uv]
        reg.uv_bounds = (min(us), min(vs), max(us), max(vs))
        reg.calibration_status = "CALIBRATED"
        return reg

    def detect_region_overlaps(self, grid_size: int = 128) -> list[tuple[str, str]]:
        """Detect pairs of regions whose rasterized UV masks overlap."""
        names = list(self.regions.keys())
        masks = {rid: self.rasterize_region_mask(rid, grid_size, grid_size) > 0.5 for rid in names}
        overlaps: list[tuple[str, str]] = []
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                if np.any(masks[names[i]] & masks[names[j]]):
                    overlaps.append((names[i], names[j]))
        return overlaps

    def save_profile(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        return out

    @classmethod
    def load_profile(cls, path: str | Path) -> UVRegionProfile:
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))


def get_default_uv_profile(mesh_profile: str = "sl_standard_v1") -> UVRegionProfile:
    """Return a UVRegionProfile tailored to the requested SL mesh topology.

    TODO(M4.1-UV-AUDIT): Current UV bounds for `sl_standard_v1` and `sl_bento_alt_v1`
    are heuristic approximations aligned to `test_assets.generate_test_uv_texture()`,
    NOT yet calibrated against official Second Life System Head / Bento Head UV templates.
    """
    if mesh_profile == "sl_bento_alt_v1":
        # Distinct UV layout for an alternate SL Bento head mesh
        coords: dict[str, tuple[float, float, float, float]] = {
            "forehead": (0.28, 0.66, 0.72, 0.86),
            "left_eye_area": (0.26, 0.50, 0.44, 0.62),
            "right_eye_area": (0.56, 0.50, 0.74, 0.62),
            "nose_bridge": (0.45, 0.44, 0.55, 0.60),
            "nose_ala_left": (0.40, 0.39, 0.47, 0.46),
            "nose_ala_right": (0.53, 0.39, 0.60, 0.46),
            "left_cheek": (0.22, 0.32, 0.40, 0.49),
            "right_cheek": (0.60, 0.32, 0.78, 0.49),
            "upper_lip": (0.41, 0.30, 0.59, 0.36),
            "lower_lip": (0.42, 0.24, 0.58, 0.30),
            "chin": (0.40, 0.14, 0.60, 0.24),
            "neck": (0.30, 0.02, 0.70, 0.14),
        }
    else:
        coords = {
            "forehead": (0.30, 0.64, 0.70, 0.82),
            "left_eye_area": (0.28, 0.52, 0.44, 0.62),
            "right_eye_area": (0.56, 0.52, 0.72, 0.62),
            "nose_bridge": (0.46, 0.46, 0.54, 0.60),
            "nose_ala_left": (0.42, 0.41, 0.48, 0.47),
            "nose_ala_right": (0.52, 0.41, 0.58, 0.47),
            "left_cheek": (0.25, 0.36, 0.42, 0.50),
            "right_cheek": (0.58, 0.36, 0.75, 0.50),
            "upper_lip": (0.42, 0.33, 0.58, 0.38),
            "lower_lip": (0.43, 0.28, 0.57, 0.33),
            "chin": (0.40, 0.18, 0.60, 0.28),
            "neck": (0.32, 0.04, 0.68, 0.18),
        }

    regions = {
        rid: UVRegion(
            region_id=rid,
            name=rid.replace("_", " ").title(),
            uv_domain=SkinUVDomain.HEAD,
            mesh_profile=mesh_profile,
            uv_bounds=bounds,
            editable=True,
            protection_constraints=["eye_shape"] if "eye" in rid else [],
        )
        for rid, bounds in coords.items()
    }
    return UVRegionProfile(mesh_profile=mesh_profile, regions=regions)
