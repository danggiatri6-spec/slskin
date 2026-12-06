"""Creator workspace data structures for 2D/3D painting, UV mapping, and AI edit plans.

Note: PaintLayer represents an actual user-painted layer inside TextureDocument,
distinct from SkinLayer which represents semantic skin asset layers in SkinAsset.
"""

from __future__ import annotations

from datetime import UTC, datetime
from enum import Enum
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field

from slskin_core.assets import EditOperation, ProtectionRegion, SkinUVDomain, TextureResolution


class UVCoordinate2D(BaseModel):
    """Normalized 2D UV coordinate in [0.0, 1.0]."""

    u: float = Field(ge=0.0, le=1.0)
    v: float = Field(ge=0.0, le=1.0)


class SurfacePoint3D(BaseModel):
    """3D mesh surface sample linked to its 2D UV coordinate."""

    x: float
    y: float
    z: float
    nx: float = 0.0
    ny: float = 0.0
    nz: float = 1.0
    uv: UVCoordinate2D | None = None
    face_index: int | None = None


class BrushToolType(str, Enum):
    """Reserved 2D/3D painting tools in Creator."""

    BRUSH = "brush"
    ERASER = "eraser"
    EYEDROPPER = "eyedropper"


class BrushSettings(BaseModel):
    """Configuration for 2D/3D paint strokes."""

    tool: BrushToolType = BrushToolType.BRUSH
    size_px: float = Field(default=24.0, ge=1.0, le=512.0)
    opacity: float = Field(default=0.85, ge=0.0, le=1.0)
    hardness: float = Field(default=0.7, ge=0.0, le=1.0)
    flow: float = Field(default=1.0, ge=0.0, le=1.0)
    color_rgba: tuple[int, int, int, int] = (218, 172, 146, 255)


class PaintStroke(BaseModel):
    """Recorded 2D/3D paint stroke for non-destructive replay and undo."""

    stroke_id: str = Field(default_factory=lambda: f"stroke_{uuid4().hex[:10]}")
    layer_id: str
    uv_domain: SkinUVDomain = SkinUVDomain.HEAD
    brush: BrushSettings = Field(default_factory=BrushSettings)
    points_2d: list[UVCoordinate2D] = Field(default_factory=list)
    points_3d: list[SurfacePoint3D] = Field(default_factory=list)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))


class PaintLayer(BaseModel):
    """User-editable painting layer or group in Creator (distinct from semantic SkinLayer)."""

    layer_id: str = Field(default_factory=lambda: f"paint_{uuid4().hex[:10]}")
    name: str
    uv_domain: SkinUVDomain = SkinUVDomain.HEAD
    order: int = 0
    visible: bool = True
    opacity: float = Field(default=1.0, ge=0.0, le=1.0)
    blend_mode: str = Field(default="normal", description="normal | multiply | screen | overlay")
    locked: bool = False
    lock_alpha: bool = False
    is_group: bool = False
    parent_group_id: str | None = None
    raster_ref: str | None = Field(
        default=None, description="Optional path/URI to rasterized RGBA layer buffer."
    )
    strokes: list[PaintStroke] = Field(default_factory=list)


class SelectionMask(BaseModel):
    """User-drawn or AI-generated selection region in UV or 3D surface space."""

    mask_id: str = Field(default_factory=lambda: f"sel_{uuid4().hex[:10]}")
    name: str = "Active Selection"
    mode: str = Field(
        default="polygon",
        description="rectangle | polygon | brush | surface_3d",
    )
    uv_domain: SkinUVDomain = SkinUVDomain.HEAD
    polygon_uv: list[UVCoordinate2D] = Field(default_factory=list)
    brush_points_uv: list[UVCoordinate2D] = Field(default_factory=list)
    brush_radius_px: float = Field(default=28.0, ge=2.0, le=256.0)
    face_indices_3d: list[int] = Field(default_factory=list)
    raster_mask_ref: str | None = None
    inverted: bool = False
    dilate_erode_px: int = Field(default=0, ge=-64, le=64)
    feather_px: int = Field(default=8, ge=0, le=128)


class UVMapping(BaseModel):
    """UV layout metadata for a specific SL body/head domain."""

    domain: SkinUVDomain
    resolution: TextureResolution = TextureResolution.RES_1024
    uv_bounds: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)
    island_names: list[str] = Field(default_factory=list)
    seam_edge_count: int = 0


class TextureDocument(BaseModel):
    """Creator 2D/3D texture workspace document managing PaintLayers, UV mappings, and masks."""

    doc_id: str = Field(default_factory=lambda: f"tdoc_{uuid4().hex[:10]}")
    resolution: TextureResolution = TextureResolution.RES_1024
    active_domain: SkinUVDomain = SkinUVDomain.HEAD
    uv_mappings: dict[str, UVMapping] = Field(
        default_factory=lambda: {
            SkinUVDomain.HEAD.value: UVMapping(
                domain=SkinUVDomain.HEAD, island_names=["face_front", "scalp", "neck_collar"]
            ),
            SkinUVDomain.UPPER_BODY.value: UVMapping(
                domain=SkinUVDomain.UPPER_BODY, island_names=["torso_front", "torso_back", "arms"]
            ),
            SkinUVDomain.LOWER_BODY.value: UVMapping(
                domain=SkinUVDomain.LOWER_BODY, island_names=["pelvis", "legs", "feet"]
            ),
        }
    )
    paint_layers: list[PaintLayer] = Field(
        default_factory=lambda: [
            PaintLayer(name="Base Paint", uv_domain=SkinUVDomain.HEAD, order=0),
        ]
    )
    active_selection: SelectionMask | None = None
    protection_masks: list[ProtectionRegion] = Field(default_factory=list)

    def _reindex_layers(self) -> None:
        for idx, layer in enumerate(self.paint_layers):
            layer.order = idx

    def add_paint_layer(self, name: str, uv_domain: SkinUVDomain | None = None) -> PaintLayer:
        layer = PaintLayer(
            name=name,
            uv_domain=uv_domain or self.active_domain,
            order=len(self.paint_layers),
        )
        self.paint_layers.append(layer)
        self._reindex_layers()
        return layer

    def remove_paint_layer(self, layer_id: str) -> bool:
        before = len(self.paint_layers)
        self.paint_layers = [lyr for lyr in self.paint_layers if lyr.layer_id != layer_id]
        self._reindex_layers()
        return len(self.paint_layers) < before

    def set_layer_visibility(self, layer_id: str, visible: bool) -> None:
        for layer in self.paint_layers:
            if layer.layer_id == layer_id:
                layer.visible = visible
                return
        raise KeyError(f"Unknown PaintLayer: {layer_id}")

    def set_layer_opacity(self, layer_id: str, opacity: float) -> None:
        clamped = max(0.0, min(1.0, opacity))
        for layer in self.paint_layers:
            if layer.layer_id == layer_id:
                layer.opacity = clamped
                return
        raise KeyError(f"Unknown PaintLayer: {layer_id}")

    def move_layer(self, layer_id: str, direction: int) -> bool:
        """Move a layer by -1 (up/earlier) or +1 (down/later). Returns True if moved."""
        idx = next((i for i, lyr in enumerate(self.paint_layers) if lyr.layer_id == layer_id), None)
        if idx is None:
            return False
        new_idx = idx + direction
        if new_idx < 0 or new_idx >= len(self.paint_layers):
            return False
        self.paint_layers[idx], self.paint_layers[new_idx] = (
            self.paint_layers[new_idx],
            self.paint_layers[idx],
        )
        self._reindex_layers()
        return True

    def reorder_layer(self, layer_id: str, new_index: int) -> bool:
        """Move a layer to an explicit index (for drag-and-drop reordering)."""
        idx = next((i for i, lyr in enumerate(self.paint_layers) if lyr.layer_id == layer_id), None)
        if idx is None:
            return False
        clamped = max(0, min(len(self.paint_layers) - 1, new_index))
        layer = self.paint_layers.pop(idx)
        self.paint_layers.insert(clamped, layer)
        self._reindex_layers()
        return True

    def rename_layer(self, layer_id: str, new_name: str) -> None:
        for layer in self.paint_layers:
            if layer.layer_id == layer_id:
                layer.name = new_name.strip() or layer.name
                return
        raise KeyError(f"Unknown PaintLayer: {layer_id}")

    def duplicate_layer(self, layer_id: str) -> PaintLayer:
        src = next((lyr for lyr in self.paint_layers if lyr.layer_id == layer_id), None)
        if src is None:
            raise KeyError(f"Unknown PaintLayer: {layer_id}")
        copy = src.model_copy(deep=True)
        copy.layer_id = f"paint_{uuid4().hex[:10]}"
        copy.name = f"{src.name} Copy"
        copy.strokes = []
        self.paint_layers.append(copy)
        self._reindex_layers()
        return copy

    def create_group(self, name: str, uv_domain: SkinUVDomain | None = None) -> PaintLayer:
        group = PaintLayer(
            name=name,
            uv_domain=uv_domain or self.active_domain,
            order=len(self.paint_layers),
            is_group=True,
        )
        self.paint_layers.append(group)
        self._reindex_layers()
        return group

    def assign_to_group(self, layer_id: str, group_id: str | None) -> None:
        for layer in self.paint_layers:
            if layer.layer_id == layer_id:
                layer.parent_group_id = group_id
                return
        raise KeyError(f"Unknown PaintLayer: {layer_id}")

    def set_layer_blend_mode(self, layer_id: str, blend_mode: str) -> None:
        if blend_mode not in ("normal", "multiply", "screen", "overlay"):
            raise ValueError(f"Unsupported blend mode: {blend_mode}")
        for layer in self.paint_layers:
            if layer.layer_id == layer_id:
                layer.blend_mode = blend_mode
                return
        raise KeyError(f"Unknown PaintLayer: {layer_id}")

    def set_layer_lock(self, layer_id: str, locked: bool) -> None:
        for layer in self.paint_layers:
            if layer.layer_id == layer_id:
                layer.locked = locked
                return
        raise KeyError(f"Unknown PaintLayer: {layer_id}")

    def set_layer_lock_alpha(self, layer_id: str, lock_alpha: bool) -> None:
        for layer in self.paint_layers:
            if layer.layer_id == layer_id:
                layer.lock_alpha = lock_alpha
                return
        raise KeyError(f"Unknown PaintLayer: {layer_id}")

    @classmethod
    def with_default_templates(
        cls,
        resolution: TextureResolution = TextureResolution.RES_1024,
        uv_domain: SkinUVDomain = SkinUVDomain.HEAD,
    ) -> TextureDocument:
        """Create a TextureDocument pre-populated with the 9 standard SL skin/makeup layers."""
        template_names = (
            "Skin Base",
            "Skin Details",
            "Eyebrows",
            "Eyelashes",
            "Eyeliner",
            "Eyeshadow",
            "Lips",
            "Freckles",
            "Makeup",
        )
        layers = [
            PaintLayer(name=name, uv_domain=uv_domain, order=idx)
            for idx, name in enumerate(template_names)
        ]
        return cls(resolution=resolution, active_domain=uv_domain, paint_layers=layers)


class AIEditCategory(str, Enum):
    """Extended AI Appearance Engine categories required by M1."""

    SKIN_TEXTURE = "SKIN_TEXTURE"
    MAKEUP = "MAKEUP"
    MESH_GEOMETRY = "MESH_GEOMETRY"
    MORPH = "MORPH"
    MATERIAL = "MATERIAL"
    COMBINED_APPEARANCE = "COMBINED_APPEARANCE"


class AIEditPlan(BaseModel):
    """Extended structured AI edit plan with masks, strength, model ID, and version tracking."""

    plan_id: str = Field(default_factory=lambda: f"aiplan_{uuid4().hex[:10]}")
    categories: list[AIEditCategory] = Field(default_factory=list)
    selection_mask: SelectionMask | None = None
    protection_mask: list[ProtectionRegion] = Field(default_factory=list)
    editable_mask_ref: str | None = None
    target_uv_regions: list[str] = Field(default_factory=list)
    original_prompt: str
    strength: float = Field(default=0.75, ge=0.0, le=1.0)
    model_id: str = Field(default="mock-inpaint-v0")
    generation_params: dict[str, Any] = Field(default_factory=dict)
    edit_constraints: dict[str, Any] = Field(default_factory=dict)
    source_texture_ref: str | None = None
    result_texture_ref: str | None = None
    preview_result: dict[str, Any] = Field(
        default_factory=lambda: {"status": "plan_only", "is_mock_preview": True}
    )
    task_status: str = Field(default="planned")
    source_revision: str | None = None
    operations: list[EditOperation] = Field(default_factory=list)
    explanation: str = ""
    # M6 multi-turn & structured router fields
    intent: str = ""
    target_region: str = ""
    operation: str = ""
    prompt: str = ""
    preserve_features: list[str] = Field(default_factory=list)
    model: str = ""
    revision_id: str | None = None
    planner_mode: str = "rule_fallback"
    requires_selection_mask: bool = True
