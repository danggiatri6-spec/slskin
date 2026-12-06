"""Professional Brush Engine supporting Eyebrow, Eyelash, Hair, and Skin brushes."""

from __future__ import annotations

import math
import random
from pathlib import Path

import numpy as np
from PIL import Image
from pydantic import BaseModel, Field

from slskin_core.assets import SkinUVDomain
from slskin_core.creator import BrushToolType, PaintLayer, PaintStroke, UVCoordinate2D
from slskin_core.paint_engine import PaintEngine, build_brush_kernel, uv_to_pixel


class BrushDynamics(BaseModel):
    """Stroke spacing, rotation, scatter, jitter, pressure, and mirror settings."""

    spacing: float = Field(default=0.25, ge=0.05, le=2.0)
    rotation_deg: float = Field(default=0.0, ge=-180.0, le=180.0)
    scatter: float = Field(default=0.0, ge=0.0, le=1.0)
    jitter: float = Field(default=0.0, ge=0.0, le=1.0)
    pressure_size: bool = True
    pressure_opacity: bool = True
    mirror_x: bool = False


class HairStrokeSettings(BaseModel):
    """Anatomical hair/brow/lash strand geometry and flow parameters."""

    root_width_px: float = Field(default=4.5, ge=0.5, le=32.0)
    tip_width_px: float = Field(default=0.8, ge=0.2, le=16.0)
    length_px: float = Field(default=28.0, ge=2.0, le=256.0)
    curvature: float = Field(default=0.25, ge=-1.0, le=1.0)
    angle_deg: float = Field(default=-30.0, ge=-180.0, le=180.0)
    density: int = Field(default=1, ge=1, le=32)
    color_jitter: float = Field(default=0.06, ge=0.0, le=0.5)
    side: str = Field(default="both", description="left | right | both")
    eyelid_arc: str = Field(default="upper", description="upper | lower")


class BrushDefinition(BaseModel):
    """Serializable brush definition & preset."""

    brush_id: str
    name: str
    category: str = Field(description="eyebrow | eyelash | skin")
    tool: BrushToolType = BrushToolType.BRUSH
    size_px: float = Field(default=24.0, ge=1.0, le=512.0)
    opacity: float = Field(default=0.9, ge=0.0, le=1.0)
    flow: float = Field(default=1.0, ge=0.0, le=1.0)
    hardness: float = Field(default=0.7, ge=0.0, le=1.0)
    color_rgba: tuple[int, int, int, int] = (58, 42, 34, 255)
    dynamics: BrushDynamics = Field(default_factory=BrushDynamics)
    hair: HairStrokeSettings | None = None
    stamp_mode: str = Field(
        default="dab",
        description="dab | hair_strand | freckle | mole | pore | smudge",
    )


BrushPreset = BrushDefinition


class BrushPresetRegistry:
    """Registry of built-in and user-saved brush presets."""

    def __init__(self) -> None:
        self._presets: dict[str, BrushDefinition] = {}
        self._register_defaults()

    def register(self, preset: BrushDefinition) -> None:
        self._presets[preset.brush_id] = preset

    def get(self, brush_id: str) -> BrushDefinition:
        if brush_id not in self._presets:
            raise KeyError(f"Unknown brush preset: {brush_id}")
        return self._presets[brush_id].model_copy(deep=True)

    def list_presets(self, category: str | None = None) -> list[BrushDefinition]:
        items = list(self._presets.values())
        if category is not None:
            items = [p for p in items if p.category == category]
        return items

    def save_preset(self, brush_id: str, path: str | Path) -> Path:
        preset = self.get(brush_id)
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(preset.model_dump_json(indent=2), encoding="utf-8")
        return out

    def load_preset(self, path: str | Path) -> BrushDefinition:
        preset = BrushDefinition.model_validate_json(Path(path).read_text(encoding="utf-8"))
        self.register(preset)
        return preset

    def _register_defaults(self) -> None:
        # Phase 2: Eyebrow brushes (4)
        self.register(
            BrushDefinition(
                brush_id="eyebrow_single_hair",
                name="Eyebrow Single Hair",
                category="eyebrow",
                size_px=6.0,
                opacity=0.95,
                hardness=0.85,
                color_rgba=(52, 36, 28, 255),
                stamp_mode="hair_strand",
                hair=HairStrokeSettings(
                    root_width_px=4.5,
                    tip_width_px=0.8,
                    length_px=26.0,
                    curvature=0.25,
                    angle_deg=-35.0,
                    density=1,
                ),
            )
        )
        self.register(
            BrushDefinition(
                brush_id="eyebrow_hair_flow",
                name="Eyebrow Hair Flow",
                category="eyebrow",
                size_px=12.0,
                opacity=0.85,
                hardness=0.8,
                color_rgba=(52, 36, 28, 255),
                dynamics=BrushDynamics(spacing=0.4, scatter=0.25, jitter=0.15),
                stamp_mode="hair_strand",
                hair=HairStrokeSettings(
                    root_width_px=4.0,
                    tip_width_px=0.7,
                    length_px=24.0,
                    curvature=0.3,
                    angle_deg=-30.0,
                    density=5,
                ),
            )
        )
        self.register(
            BrushDefinition(
                brush_id="eyebrow_fill",
                name="Eyebrow Fill",
                category="eyebrow",
                size_px=18.0,
                opacity=0.55,
                hardness=0.5,
                color_rgba=(60, 42, 34, 255),
            )
        )
        self.register(
            BrushDefinition(
                brush_id="eyebrow_soft_shade",
                name="Eyebrow Soft Shade",
                category="eyebrow",
                size_px=24.0,
                opacity=0.35,
                hardness=0.15,
                color_rgba=(65, 48, 38, 255),
            )
        )

        # Phase 3: Eyelash brushes (5)
        self.register(
            BrushDefinition(
                brush_id="eyelash_single",
                name="Eyelash Single",
                category="eyelash",
                size_px=5.0,
                opacity=0.95,
                hardness=0.9,
                color_rgba=(22, 18, 18, 255),
                stamp_mode="hair_strand",
                hair=HairStrokeSettings(
                    root_width_px=3.6,
                    tip_width_px=0.6,
                    length_px=28.0,
                    curvature=0.45,
                    angle_deg=-75.0,
                    density=1,
                    eyelid_arc="upper",
                ),
            )
        )
        self.register(
            BrushDefinition(
                brush_id="eyelash_cluster",
                name="Eyelash Cluster",
                category="eyelash",
                size_px=10.0,
                opacity=0.9,
                hardness=0.85,
                color_rgba=(22, 18, 18, 255),
                dynamics=BrushDynamics(spacing=0.45, scatter=0.1, jitter=0.15),
                stamp_mode="hair_strand",
                hair=HairStrokeSettings(
                    root_width_px=3.4,
                    tip_width_px=0.6,
                    length_px=26.0,
                    curvature=0.45,
                    angle_deg=-80.0,
                    density=6,
                    eyelid_arc="upper",
                ),
            )
        )
        self.register(
            BrushDefinition(
                brush_id="upper_lash",
                name="Upper Lash",
                category="eyelash",
                size_px=12.0,
                opacity=0.92,
                hardness=0.85,
                color_rgba=(20, 16, 16, 255),
                stamp_mode="hair_strand",
                hair=HairStrokeSettings(
                    root_width_px=3.8,
                    tip_width_px=0.7,
                    length_px=30.0,
                    curvature=0.5,
                    angle_deg=-85.0,
                    density=4,
                    eyelid_arc="upper",
                ),
            )
        )
        self.register(
            BrushDefinition(
                brush_id="lower_lash",
                name="Lower Lash",
                category="eyelash",
                size_px=8.0,
                opacity=0.82,
                hardness=0.8,
                color_rgba=(28, 22, 22, 255),
                stamp_mode="hair_strand",
                hair=HairStrokeSettings(
                    root_width_px=2.6,
                    tip_width_px=0.5,
                    length_px=16.0,
                    curvature=-0.35,
                    angle_deg=85.0,
                    density=4,
                    eyelid_arc="lower",
                ),
            )
        )
        self.register(
            BrushDefinition(
                brush_id="lash_volume",
                name="Lash Volume",
                category="eyelash",
                size_px=14.0,
                opacity=0.95,
                hardness=0.85,
                color_rgba=(16, 14, 14, 255),
                stamp_mode="hair_strand",
                hair=HairStrokeSettings(
                    root_width_px=4.2,
                    tip_width_px=0.7,
                    length_px=32.0,
                    curvature=0.55,
                    angle_deg=-82.0,
                    density=8,
                    eyelid_arc="upper",
                ),
            )
        )

        # Phase 4: General Skin Brushes (10)
        self.register(
            BrushDefinition(
                brush_id="basic_brush",
                name="Basic Brush",
                category="skin",
                size_px=24.0,
                opacity=0.85,
                hardness=0.7,
                color_rgba=(218, 172, 146, 255),
            )
        )
        self.register(
            BrushDefinition(
                brush_id="soft_brush",
                name="Soft Brush",
                category="skin",
                size_px=36.0,
                opacity=0.6,
                hardness=0.1,
                color_rgba=(218, 172, 146, 255),
            )
        )
        self.register(
            BrushDefinition(
                brush_id="hard_brush",
                name="Hard Brush",
                category="skin",
                size_px=20.0,
                opacity=1.0,
                hardness=1.0,
                color_rgba=(218, 172, 146, 255),
            )
        )
        self.register(
            BrushDefinition(
                brush_id="hair_strand",
                name="Hair Strand",
                category="skin",
                size_px=8.0,
                opacity=0.9,
                hardness=0.85,
                color_rgba=(48, 34, 26, 255),
                stamp_mode="hair_strand",
                hair=HairStrokeSettings(
                    root_width_px=4.0,
                    tip_width_px=0.7,
                    length_px=32.0,
                    curvature=0.2,
                    angle_deg=-45.0,
                    density=2,
                ),
            )
        )
        self.register(
            BrushDefinition(
                brush_id="freckle_stamp",
                name="Freckle Stamp",
                category="skin",
                size_px=18.0,
                opacity=0.55,
                hardness=0.45,
                color_rgba=(158, 102, 72, 255),
                dynamics=BrushDynamics(spacing=0.6, scatter=0.5, jitter=0.4),
                stamp_mode="freckle",
            )
        )
        self.register(
            BrushDefinition(
                brush_id="mole_stamp",
                name="Mole Stamp",
                category="skin",
                size_px=8.0,
                opacity=0.9,
                hardness=0.65,
                color_rgba=(72, 46, 36, 255),
                stamp_mode="mole",
            )
        )
        self.register(
            BrushDefinition(
                brush_id="pore_texture",
                name="Pore Texture",
                category="skin",
                size_px=22.0,
                opacity=0.28,
                hardness=0.5,
                color_rgba=(165, 118, 95, 255),
                dynamics=BrushDynamics(spacing=0.5, scatter=0.6, jitter=0.5),
                stamp_mode="pore",
            )
        )
        self.register(
            BrushDefinition(
                brush_id="smudge",
                name="Smudge",
                category="skin",
                size_px=26.0,
                opacity=0.55,
                hardness=0.3,
                stamp_mode="smudge",
            )
        )
        self.register(
            BrushDefinition(
                brush_id="eraser",
                name="Eraser",
                category="skin",
                tool=BrushToolType.ERASER,
                size_px=24.0,
                opacity=1.0,
                hardness=0.7,
            )
        )
        self.register(
            BrushDefinition(
                brush_id="color_picker",
                name="Color Picker",
                category="skin",
                tool=BrushToolType.EYEDROPPER,
                size_px=1.0,
                opacity=1.0,
            )
        )


class BrushEngine:
    """Executes BrushDefinition strokes (including tapered curved hair, smudge, & mirror)."""

    def __init__(self, paint_engine: PaintEngine, seed: int = 42) -> None:
        self.paint_engine = paint_engine
        self._rng = random.Random(seed)

    def _blend_pixel_dab(
        self,
        layer: PaintLayer,
        cx: float,
        cy: float,
        radius_px: float,
        hardness: float,
        opacity: float,
        color_rgba: tuple[int, int, int, int],
        selection_mask: np.ndarray | None = None,
        wrap_x: bool = True,
    ) -> None:
        buf = self.paint_engine.ensure_layer_buffer(layer.layer_id)
        kernel = build_brush_kernel(max(0.6, radius_px), hardness)
        kr = kernel.shape[0] // 2
        if wrap_x:
            cx = cx % float(self.paint_engine.width)
        ix, iy = int(round(cx)), int(round(cy))

        x0 = max(0, ix - kr)
        x1 = min(self.paint_engine.width, ix + kr + 1)
        y0 = max(0, iy - kr)
        y1 = min(self.paint_engine.height, iy + kr + 1)
        if x0 >= x1 or y0 >= y1:
            return

        kx0 = x0 - (ix - kr)
        kx1 = kx0 + (x1 - x0)
        ky0 = y0 - (iy - kr)
        ky1 = ky0 + (y1 - y0)

        weight = kernel[ky0:ky1, kx0:kx1] * opacity
        if selection_mask is not None:
            weight = weight * selection_mask[y0:y1, x0:x1]

        roi = buf[y0:y1, x0:x1].astype(np.float32)
        if layer.lock_alpha:
            weight = weight * (roi[..., 3] > 0.0)

        sr, sg, sb, sa = color_rgba
        src_a = weight * (sa / 255.0)
        dst_a = roi[..., 3] / 255.0
        out_a = src_a + dst_a * (1.0 - src_a)
        safe_a = np.where(out_a > 1e-6, out_a, 1.0)
        for ch, sc in enumerate((sr, sg, sb)):
            roi[..., ch] = np.where(
                out_a > 1e-6,
                (sc * src_a + roi[..., ch] * dst_a * (1.0 - src_a)) / safe_a,
                0.0,
            )
        roi[..., 3] = out_a * 255.0
        buf[y0:y1, x0:x1] = np.clip(roi, 0, 255).astype(np.uint8)

    def _draw_hair_strand(
        self,
        layer: PaintLayer,
        root_px: tuple[float, float],
        hair: HairStrokeSettings,
        color_rgba: tuple[int, int, int, int],
        opacity: float,
        angle_deg: float,
        scale: float = 1.0,
        uv_scale: tuple[float, float] = (1.0, 1.0),
        selection_mask: np.ndarray | None = None,
    ) -> None:
        """Render a smooth tapered quadratic-Bezier hair strand (thick root -> thin tip)."""
        rx, ry = root_px
        rad = math.radians(angle_deg)
        length = hair.length_px * scale
        tx = rx + math.cos(rad) * length
        ty = ry + math.sin(rad) * length

        # Perpendicular control point for curvature
        nx, ny = -math.sin(rad), math.cos(rad)
        bend = hair.curvature * length * 0.45
        cx = 0.5 * (rx + tx) + nx * bend
        cy = 0.5 * (ry + ty) + ny * bend

        steps = max(12, int(math.ceil(length / 0.75)))
        # Compensate for anisotropic UV stretch so hair width stays visually consistent
        stretch_comp = 1.0 / max(0.5, min(2.0, math.sqrt(uv_scale[0] * uv_scale[1])))
        r_root = max(0.5, hair.root_width_px * 0.5 * scale * stretch_comp)
        r_tip = max(0.25, hair.tip_width_px * 0.5 * scale * stretch_comp)

        for i in range(steps + 1):
            t = i / steps
            inv = 1.0 - t
            px = inv * inv * rx + 2.0 * inv * t * cx + t * t * tx
            py = inv * inv * ry + 2.0 * inv * t * cy + t * t * ty
            radius = r_root * (1.0 - t) + r_tip * t
            # Natural root connection + gentle tip fade
            alpha_curve = 1.0 - 0.2 * (t * t)
            self._blend_pixel_dab(
                layer,
                px,
                py,
                radius,
                hardness=0.85,
                opacity=opacity * alpha_curve,
                color_rgba=color_rgba,
                selection_mask=selection_mask,
                wrap_x=True,
            )

    def _jitter_color(
        self, rgba: tuple[int, int, int, int], amount: float
    ) -> tuple[int, int, int, int]:
        if amount <= 0.0:
            return rgba
        shift = int(round(self._rng.uniform(-amount, amount) * 60.0))
        return (
            max(0, min(255, rgba[0] + shift)),
            max(0, min(255, rgba[1] + shift)),
            max(0, min(255, rgba[2] + shift)),
            rgba[3],
        )

    def apply_stroke_segment(
        self,
        layer: PaintLayer,
        uv0: UVCoordinate2D,
        uv1: UVCoordinate2D,
        preset: BrushDefinition,
        *,
        pressure: float = 1.0,
        uv_scale: tuple[float, float] = (1.0, 1.0),
        selection_mask: np.ndarray | None = None,
        seam_threshold: float = 0.35,
    ) -> None:
        """Apply any BrushDefinition along uv0 -> uv1, handling hair, mirror, & UV seams."""
        if layer.locked:
            return

        targets = [(uv0, uv1, False)]
        if preset.dynamics.mirror_x:
            targets.append(
                (
                    UVCoordinate2D(u=1.0 - uv0.u, v=uv0.v),
                    UVCoordinate2D(u=1.0 - uv1.u, v=uv1.v),
                    True,
                )
            )

        scale_avg = max(0.25, min(2.5, 0.5 * (uv_scale[0] + uv_scale[1])))
        eff_opacity = preset.opacity * (pressure if preset.dynamics.pressure_opacity else 1.0)
        eff_size = preset.size_px * (pressure if preset.dynamics.pressure_size else 1.0) * scale_avg

        for p0, p1, is_mirrored in targets:
            if preset.hair is not None:
                if preset.hair.side == "left" and p1.u >= 0.5:
                    continue
                if preset.hair.side == "right" and p1.u < 0.5:
                    continue
            if math.hypot(p1.u - p0.u, p1.v - p0.v) > seam_threshold:
                p0 = p1

            x0, y0 = uv_to_pixel(p0.u, p0.v, self.paint_engine.width, self.paint_engine.height)
            x1, y1 = uv_to_pixel(p1.u, p1.v, self.paint_engine.width, self.paint_engine.height)

            if preset.stamp_mode == "hair_strand" and preset.hair is not None:
                hair = preset.hair
                base_angle = 180.0 - hair.angle_deg if is_mirrored else hair.angle_deg
                dist = math.hypot(x1 - x0, y1 - y0)
                step_px = max(4.0, eff_size * preset.dynamics.spacing)
                n_stamps = max(1, int(math.ceil(dist / step_px)))
                for s in range(n_stamps):
                    t = s / max(n_stamps - 1, 1) if n_stamps > 1 else 0.0
                    sx = x0 + (x1 - x0) * t
                    sy = y0 + (y1 - y0) * t
                    for _ in range(hair.density):
                        off_x = self._rng.uniform(-eff_size * 0.4, eff_size * 0.4)
                        off_y = self._rng.uniform(-eff_size * 0.25, eff_size * 0.25)
                        col = self._jitter_color(preset.color_rgba, hair.color_jitter)
                        strand_var = self._rng.uniform(0.88, 1.12)
                        self._draw_hair_strand(
                            layer,
                            (sx + off_x, sy + off_y),
                            hair,
                            col,
                            eff_opacity,
                            base_angle + self._rng.uniform(-10.0, 10.0),
                            scale=scale_avg * strand_var,
                            uv_scale=uv_scale,
                            selection_mask=selection_mask,
                        )
            elif preset.stamp_mode in ("freckle", "pore"):
                count = 4 if preset.stamp_mode == "freckle" else 8
                for _ in range(count):
                    sx = x1 + self._rng.uniform(-eff_size, eff_size)
                    sy = y1 + self._rng.uniform(-eff_size, eff_size)
                    r = self._rng.uniform(1.0, 3.2) if preset.stamp_mode == "freckle" else 1.2
                    col = self._jitter_color(preset.color_rgba, 0.15)
                    self._blend_pixel_dab(
                        layer,
                        sx,
                        sy,
                        r,
                        preset.hardness,
                        eff_opacity,
                        col,
                        selection_mask=selection_mask,
                    )
            elif preset.stamp_mode == "smudge":
                buf = self.paint_engine.ensure_layer_buffer(layer.layer_id)
                ix = max(0, min(self.paint_engine.width - 1, int(round(x0))))
                iy = max(0, min(self.paint_engine.height - 1, int(round(y0))))
                r, g, b, a = buf[iy, ix]
                if a > 0:
                    self._blend_pixel_dab(
                        layer,
                        x1,
                        y1,
                        eff_size * 0.5,
                        preset.hardness,
                        eff_opacity * 0.6,
                        (int(r), int(g), int(b), int(a)),
                        selection_mask=selection_mask,
                    )
            else:
                from slskin_core.creator import BrushSettings

                bs = BrushSettings(
                    tool=preset.tool,
                    size_px=eff_size,
                    opacity=eff_opacity,
                    hardness=preset.hardness,
                    flow=preset.flow,
                    color_rgba=preset.color_rgba,
                )
                self.paint_engine.apply_stroke_segment(
                    layer, p0, p1, bs, selection_mask=selection_mask, seam_threshold=seam_threshold
                )


def record_brush_stroke(
    layer: PaintLayer,
    preset: BrushDefinition,
    points_2d: list[UVCoordinate2D],
    domain: SkinUVDomain,
) -> PaintStroke:
    """Create a PaintStroke record for a BrushEngine stroke."""
    from slskin_core.creator import BrushSettings

    return PaintStroke(
        layer_id=layer.layer_id,
        uv_domain=domain,
        brush=BrushSettings(
            tool=preset.tool,
            size_px=preset.size_px,
            opacity=preset.opacity,
            hardness=preset.hardness,
            flow=preset.flow,
            color_rgba=preset.color_rgba,
        ),
        points_2d=points_2d,
    )


def render_brush_preview(
    preset: BrushDefinition, width: int = 160, height: int = 56
) -> Image.Image:
    """Render a real-time stroke preview image for a BrushDefinition."""
    pe = PaintEngine(width=width, height=height)
    be = BrushEngine(pe, seed=7)
    layer = PaintLayer(name="preview", uv_domain=SkinUVDomain.HEAD)
    be.apply_stroke_segment(
        layer,
        UVCoordinate2D(u=0.20, v=0.45),
        UVCoordinate2D(u=0.80, v=0.55),
        preset,
    )
    bg = Image.new("RGBA", (width, height), (222, 180, 156, 255))
    from slskin_core.creator import TextureDocument

    doc = TextureDocument(paint_layers=[layer])
    return pe.composite(bg, doc, SkinUVDomain.HEAD)
