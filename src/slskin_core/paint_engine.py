"""2D/3D pixel-level painting, soft brush, eraser, selection mask, and layer compositing engine."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw

from slskin_core.assets import SkinUVDomain
from slskin_core.creator import (
    BrushSettings,
    BrushToolType,
    PaintLayer,
    PaintStroke,
    SelectionMask,
    TextureDocument,
    UVCoordinate2D,
)


@dataclass
class StrokeSnapshot:
    """Undo/Redo snapshot storing pre- and post-stroke RGBA buffers for a PaintLayer."""

    layer_id: str
    before_rgba: np.ndarray
    after_rgba: np.ndarray
    stroke: PaintStroke


def uv_to_pixel(u: float, v: float, width: int, height: int) -> tuple[float, float]:
    """Convert normalized UV [0, 1] (origin bottom-left) to image pixel (x, y) (top-left)."""
    px = max(0.0, min(float(width - 1), u * (width - 1)))
    py = max(0.0, min(float(height - 1), (1.0 - v) * (height - 1)))
    return px, py


def pixel_to_uv(px: float, py: float, width: int, height: int) -> UVCoordinate2D:
    """Convert image pixel (x, y) (origin top-left) to normalized UV [0, 1] (bottom-left)."""
    u = max(0.0, min(1.0, px / max(width - 1, 1)))
    v = max(0.0, min(1.0, 1.0 - py / max(height - 1, 1)))
    return UVCoordinate2D(u=u, v=v)


def build_brush_kernel(radius_px: float, hardness: float) -> np.ndarray:
    """Build a 2D float32 radial falloff kernel in [0.0, 1.0] for soft/hard brushes."""
    r = max(1, int(math.ceil(radius_px)))
    y, x = np.ogrid[-r : r + 1, -r : r + 1]
    dist = np.sqrt(x * x + y * y).astype(np.float32) / max(radius_px, 1e-4)

    kernel = np.zeros_like(dist, dtype=np.float32)
    h = max(0.0, min(1.0, hardness))
    if h >= 0.999:
        kernel[dist <= 1.0] = 1.0
    else:
        kernel[dist <= h] = 1.0
        fade_mask = (dist > h) & (dist <= 1.0)
        t = (dist[fade_mask] - h) / max(1.0 - h, 1e-4)
        kernel[fade_mask] = 0.5 * (1.0 + np.cos(math.pi * t))
    return kernel


def rasterize_selection_mask(
    selection: SelectionMask | None, width: int, height: int
) -> np.ndarray | None:
    """Rasterize a SelectionMask polygon into a boolean (H, W) mask."""
    if selection is None or len(selection.polygon_uv) < 3:
        return None
    img = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(img)
    pts = [uv_to_pixel(pt.u, pt.v, width, height) for pt in selection.polygon_uv]
    draw.polygon(pts, fill=255)
    mask = np.array(img, dtype=np.uint8) > 0
    if selection.inverted:
        mask = ~mask
    return mask


class PaintEngine:
    """Manages per-layer RGBA pixel buffers, continuous strokes, compositing, and undo/redo."""

    def __init__(self, width: int = 1024, height: int = 1024) -> None:
        self.width = width
        self.height = height
        self._buffers: dict[str, np.ndarray] = {}
        self._undo_stack: list[StrokeSnapshot] = []
        self._redo_stack: list[StrokeSnapshot] = []
        self._active_before_buffer: np.ndarray | None = None
        self._active_layer_id: str | None = None

    def resize(self, width: int, height: int) -> None:
        if width == self.width and height == self.height:
            return
        self.width = width
        self.height = height
        resized: dict[str, np.ndarray] = {}
        for lid, buf in self._buffers.items():
            img = Image.fromarray(buf, mode="RGBA").resize(
                (width, height), Image.Resampling.BILINEAR
            )
            resized[lid] = np.array(img, dtype=np.uint8)
        self._buffers = resized

    def ensure_layer_buffer(self, layer_id: str) -> np.ndarray:
        if layer_id not in self._buffers:
            self._buffers[layer_id] = np.zeros((self.height, self.width, 4), dtype=np.uint8)
        return self._buffers[layer_id]

    def set_layer_buffer(self, layer_id: str, rgba: np.ndarray) -> None:
        if rgba.shape != (self.height, self.width, 4):
            img = Image.fromarray(rgba, mode="RGBA").resize(
                (self.width, self.height), Image.Resampling.BILINEAR
            )
            rgba = np.array(img, dtype=np.uint8)
        self._buffers[layer_id] = rgba.astype(np.uint8, copy=True)

    def get_layer_buffer(self, layer_id: str) -> np.ndarray:
        return self.ensure_layer_buffer(layer_id)

    def remove_layer_buffer(self, layer_id: str) -> None:
        self._buffers.pop(layer_id, None)

    def begin_stroke(self, layer_id: str) -> None:
        buf = self.ensure_layer_buffer(layer_id)
        self._active_layer_id = layer_id
        self._active_before_buffer = buf.copy()

    def apply_stroke_segment(
        self,
        layer: PaintLayer,
        uv0: UVCoordinate2D,
        uv1: UVCoordinate2D,
        brush: BrushSettings,
        selection_mask: np.ndarray | None = None,
        protection_mask: np.ndarray | None = None,
        seam_threshold: float = 0.35,
    ) -> None:
        """Stamp continuous interpolated dabs between uv0 and uv1 onto the layer RGBA buffer."""
        if layer.locked:
            return
        # Split across UV seams instead of streaking across the texture
        du = uv1.u - uv0.u
        dv = uv1.v - uv0.v
        if math.hypot(du, dv) > seam_threshold:
            self._stamp_dab(
                layer.layer_id,
                uv1,
                brush,
                selection_mask,
                protection_mask,
                lock_alpha=layer.lock_alpha,
            )
            return

        x0, y0 = uv_to_pixel(uv0.u, uv0.v, self.width, self.height)
        x1, y1 = uv_to_pixel(uv1.u, uv1.v, self.width, self.height)
        dist = math.hypot(x1 - x0, y1 - y0)
        radius = max(1.0, brush.size_px * 0.5)
        step = max(1.0, radius * 0.25)
        steps = 0 if dist < 1e-4 else max(1, int(math.ceil(dist / step)))

        kernel = build_brush_kernel(radius, brush.hardness)
        for i in range(steps + 1):
            t = 0.0 if steps == 0 else i / steps
            px = x0 + (x1 - x0) * t
            py = y0 + (y1 - y0) * t
            self._stamp_pixel(
                layer.layer_id,
                px,
                py,
                kernel,
                brush,
                selection_mask,
                protection_mask,
                lock_alpha=layer.lock_alpha,
            )

    def _stamp_dab(
        self,
        layer_id: str,
        uv: UVCoordinate2D,
        brush: BrushSettings,
        selection_mask: np.ndarray | None,
        protection_mask: np.ndarray | None,
        *,
        lock_alpha: bool = False,
    ) -> None:
        px, py = uv_to_pixel(uv.u, uv.v, self.width, self.height)
        radius = max(1.0, brush.size_px * 0.5)
        kernel = build_brush_kernel(radius, brush.hardness)
        self._stamp_pixel(
            layer_id,
            px,
            py,
            kernel,
            brush,
            selection_mask,
            protection_mask,
            lock_alpha=lock_alpha,
        )

    def _stamp_pixel(
        self,
        layer_id: str,
        px: float,
        py: float,
        kernel: np.ndarray,
        brush: BrushSettings,
        selection_mask: np.ndarray | None,
        protection_mask: np.ndarray | None,
        *,
        lock_alpha: bool = False,
    ) -> None:
        buf = self.ensure_layer_buffer(layer_id)
        kr = kernel.shape[0] // 2
        cx, cy = int(round(px)), int(round(py))

        x_start = max(0, cx - kr)
        x_end = min(self.width, cx + kr + 1)
        y_start = max(0, cy - kr)
        y_end = min(self.height, cy + kr + 1)
        if x_start >= x_end or y_start >= y_end:
            return

        kx_start = x_start - (cx - kr)
        kx_end = kx_start + (x_end - x_start)
        ky_start = y_start - (cy - kr)
        ky_end = ky_start + (y_end - y_start)

        weight = kernel[ky_start:ky_end, kx_start:kx_end] * (brush.opacity * brush.flow)
        if selection_mask is not None:
            weight = weight * selection_mask[y_start:y_end, x_start:x_end]
        if protection_mask is not None:
            weight = weight * (~protection_mask[y_start:y_end, x_start:x_end])

        roi = buf[y_start:y_end, x_start:x_end].astype(np.float32)
        if lock_alpha:
            weight = weight * (roi[..., 3] > 0.0)

        if brush.tool == BrushToolType.ERASER:
            roi[..., 3] = roi[..., 3] * (1.0 - weight)
            buf[y_start:y_end, x_start:x_end] = np.clip(roi, 0, 255).astype(np.uint8)
            return

        # Brush Porter-Duff source-over compositing
        sr, sg, sb, sa = brush.color_rgba
        src_a = weight * (sa / 255.0)
        dst_a = roi[..., 3] / 255.0
        out_a = src_a + dst_a * (1.0 - src_a)
        safe_out_a = np.where(out_a > 1e-6, out_a, 1.0)

        for ch, src_c in enumerate((sr, sg, sb)):
            dst_c = roi[..., ch]
            out_c = (src_c * src_a + dst_c * dst_a * (1.0 - src_a)) / safe_out_a
            roi[..., ch] = np.where(out_a > 1e-6, out_c, 0.0)
        roi[..., 3] = out_a * 255.0
        buf[y_start:y_end, x_start:x_end] = np.clip(roi, 0, 255).astype(np.uint8)

    def end_stroke(self, layer: PaintLayer, stroke: PaintStroke) -> bool:
        """Finalize active stroke and push onto the undo stack."""
        if self._active_before_buffer is None or self._active_layer_id != layer.layer_id:
            return False
        after = self.ensure_layer_buffer(layer.layer_id).copy()
        layer.strokes.append(stroke)
        self._undo_stack.append(
            StrokeSnapshot(
                layer_id=layer.layer_id,
                before_rgba=self._active_before_buffer,
                after_rgba=after,
                stroke=stroke,
            )
        )
        self._redo_stack.clear()
        self._active_before_buffer = None
        self._active_layer_id = None
        return True

    @property
    def can_undo_stroke(self) -> bool:
        return len(self._undo_stack) > 0

    @property
    def can_redo_stroke(self) -> bool:
        return len(self._redo_stack) > 0

    def undo_stroke(self, doc: TextureDocument) -> StrokeSnapshot | None:
        if not self._undo_stack:
            return None
        snap = self._undo_stack.pop()
        self._buffers[snap.layer_id] = snap.before_rgba.copy()
        for layer in doc.paint_layers:
            if layer.layer_id == snap.layer_id and layer.strokes:
                if layer.strokes[-1].stroke_id == snap.stroke.stroke_id:
                    layer.strokes.pop()
        self._redo_stack.append(snap)
        return snap

    def redo_stroke(self, doc: TextureDocument) -> StrokeSnapshot | None:
        if not self._redo_stack:
            return None
        snap = self._redo_stack.pop()
        self._buffers[snap.layer_id] = snap.after_rgba.copy()
        for layer in doc.paint_layers:
            if layer.layer_id == snap.layer_id:
                layer.strokes.append(snap.stroke)
        self._undo_stack.append(snap)
        return snap

    def duplicate_layer_buffer(self, src_layer_id: str, dst_layer_id: str) -> None:
        """Copy pixel buffer when duplicating a PaintLayer."""
        src = self.ensure_layer_buffer(src_layer_id)
        self._buffers[dst_layer_id] = src.copy()

    @staticmethod
    def _apply_blend_mode(dst_rgb: np.ndarray, src_rgb: np.ndarray, mode: str) -> np.ndarray:
        """Blend [0, 255] RGB arrays using normal/multiply/screen/overlay."""
        d = dst_rgb / 255.0
        s = src_rgb / 255.0
        if mode == "multiply":
            blended = d * s
        elif mode == "screen":
            blended = 1.0 - (1.0 - d) * (1.0 - s)
        elif mode == "overlay":
            blended = np.where(d < 0.5, 2.0 * d * s, 1.0 - 2.0 * (1.0 - d) * (1.0 - s))
        else:
            blended = s
        return np.clip(blended * 255.0, 0.0, 255.0)

    def _composite_group_buffer(
        self,
        layers: list[PaintLayer],
        parent_id: str | None,
    ) -> np.ndarray:
        """Recursively composite child layers of `parent_id` into a float32 RGBA buffer."""
        acc = np.zeros((self.height, self.width, 4), dtype=np.float32)
        children = [
            lyr
            for lyr in sorted(layers, key=lambda x: x.order)
            if lyr.parent_group_id == parent_id and lyr.visible
        ]
        for layer in children:
            if layer.is_group:
                src = self._composite_group_buffer(layers, layer.layer_id)
            else:
                buf = self._buffers.get(layer.layer_id)
                if buf is None:
                    continue
                src = buf.astype(np.float32)

            src_a = (src[..., 3:4] / 255.0) * layer.opacity
            dst_a = acc[..., 3:4] / 255.0
            out_a = src_a + dst_a * (1.0 - src_a)
            safe_out_a = np.where(out_a > 1e-6, out_a, 1.0)

            blended_rgb = self._apply_blend_mode(acc[..., :3], src[..., :3], layer.blend_mode)
            acc[..., :3] = np.where(
                out_a > 1e-6,
                (blended_rgb * src_a + acc[..., :3] * dst_a * (1.0 - src_a)) / safe_out_a,
                0.0,
            )
            acc[..., 3:4] = np.clip(out_a * 255.0, 0.0, 255.0)
        return acc

    def composite(
        self,
        base_image: Image.Image,
        doc: TextureDocument,
        domain: SkinUVDomain,
    ) -> Image.Image:
        """Composite visible PaintLayers & groups for `domain` in order over `base_image`."""
        base_rgba = base_image.convert("RGBA").resize(
            (self.width, self.height), Image.Resampling.BILINEAR
        )
        canvas = np.array(base_rgba, dtype=np.float32)

        domain_layers = [lyr for lyr in doc.paint_layers if lyr.uv_domain == domain]
        top_level = [
            lyr
            for lyr in sorted(domain_layers, key=lambda x: x.order)
            if lyr.parent_group_id is None and lyr.visible
        ]
        for layer in top_level:
            if layer.is_group:
                src = self._composite_group_buffer(domain_layers, layer.layer_id)
            else:
                buf = self._buffers.get(layer.layer_id)
                if buf is None:
                    continue
                src = buf.astype(np.float32)
            src_a = (src[..., 3:4] / 255.0) * layer.opacity
            blended_rgb = self._apply_blend_mode(canvas[..., :3], src[..., :3], layer.blend_mode)
            canvas[..., :3] = blended_rgb * src_a + canvas[..., :3] * (1.0 - src_a)
            canvas[..., 3:4] = np.clip(src_a * 255.0 + canvas[..., 3:4] * (1.0 - src_a), 0.0, 255.0)

        return Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8), mode="RGBA")

    def pick_color(
        self,
        base_image: Image.Image,
        doc: TextureDocument,
        domain: SkinUVDomain,
        uv: UVCoordinate2D,
    ) -> tuple[int, int, int, int]:
        """Sample the composited RGBA color at UV coordinate."""
        comp = self.composite(base_image, doc, domain)
        px, py = uv_to_pixel(uv.u, uv.v, self.width, self.height)
        r, g, b, a = comp.getpixel((int(round(px)), int(round(py))))
        return int(r), int(g), int(b), int(a)
