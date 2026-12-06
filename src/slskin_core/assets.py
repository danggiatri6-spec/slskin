"""Unified asset data models for slskin.

Defines:
- SkinAsset: Multi-domain (head/upper/lower) SL UV layered textures & protection masks.
- MeshAsset: Bento-compatible 3D mesh topology & sparse bone weights (max 4 bones/vertex).
- MorphAsset: Parametric facial/body morph targets for non-destructive slider & AI edits.
- MaterialAsset: Surface shading & PBR/SL material properties (roughness, specular, normal).
- AppearanceState: Complete, serializable snapshot of an avatar's appearance.
- EditOperation: Structured atomic edit operations for local & AI Appearance Engine.
"""

from __future__ import annotations

from datetime import UTC, datetime
from enum import Enum
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator


class TextureResolution(int, Enum):
    """Supported Second Life skin texture export resolutions."""

    RES_1024 = 1024
    RES_2048 = 2048


class SkinUVDomain(str, Enum):
    """Standard Second Life UV texture domains."""

    HEAD = "head"
    UPPER_BODY = "upper_body"
    LOWER_BODY = "lower_body"
    EYES = "eyes"


class SkinLayerRole(str, Enum):
    """Semantic role of a texture layer in the non-destructive skin stack."""

    BASE_TEMPLATE = "base_template"
    PHOTO_PROJECTION = "photo_projection"
    FEATHER_BLEND = "feather_blend"
    SKIN_DETAIL = "skin_detail"
    MAKEUP = "makeup"
    PROTECTION_MASK = "protection_mask"


class EditDomain(str, Enum):
    """Semantic target domain for AI Appearance Engine routing."""

    SKIN_TEXTURE = "skin_texture"
    MESH_GEOMETRY = "mesh_geometry"
    MORPH_TARGET = "morph_target"
    MAKEUP = "makeup"
    GLOBAL_APPEARANCE = "global_appearance"


class EditOperationType(str, Enum):
    """Fine-grained atomic operation types."""

    INPAINT_TEXTURE = "inpaint_texture"
    HARMONIZE_COLOR = "harmonize_color"
    BLEND_FEATHER = "blend_feather"
    DEFORM_MESH = "deform_mesh"
    UPDATE_MORPH = "update_morph"
    APPLY_MAKEUP = "apply_makeup"
    UPDATE_MATERIAL = "update_material"
    COMPOSITE_APPEARANCE = "composite_appearance"


class ProtectionRegion(BaseModel):
    """Named anatomical or mask-based region protected from modification."""

    region_id: str
    name: str
    domain: SkinUVDomain | None = None
    mask_ref: str | None = Field(
        default=None,
        description="Optional URI/path to grayscale protection mask (white=protected).",
    )
    strength: float = Field(default=1.0, ge=0.0, le=1.0)


class SkinLayer(BaseModel):
    """Single non-destructive layer inside a UV domain's texture stack."""

    layer_id: str = Field(default_factory=lambda: uuid4().hex[:12])
    name: str
    role: SkinLayerRole
    uv_domain: SkinUVDomain
    texture_ref: str | None = Field(
        default=None, description="Relative path or asset URI to RGBA/RGB PNG/TGA image."
    )
    alpha_mask_ref: str | None = Field(
        default=None, description="Optional valid-skin or feathering alpha mask URI."
    )
    opacity: float = Field(default=1.0, ge=0.0, le=1.0)
    visible: bool = True
    blend_mode: str = Field(
        default="normal", description="normal | multiply | soft_light | lab_match"
    )
    metadata: dict[str, Any] = Field(default_factory=dict)


class SkinAsset(BaseModel):
    """Unified multi-domain SL skin texture & UV stack."""

    asset_id: str = Field(default_factory=lambda: f"skin_{uuid4().hex[:10]}")
    resolution: TextureResolution = TextureResolution.RES_1024
    layers: list[SkinLayer] = Field(default_factory=list)
    color_profile: dict[str, float] = Field(
        default_factory=lambda: {"lab_l": 70.0, "lab_a": 12.0, "lab_b": 18.0},
        description="Target skin tone in CIELAB for cross-domain (head/body) harmonization.",
    )
    seam_feather_px: int = Field(default=24, ge=0, le=256)

    def layers_for_domain(self, domain: SkinUVDomain) -> list[SkinLayer]:
        """Return visible and hidden layers belonging to a specific SL UV domain."""
        return [layer for layer in self.layers if layer.uv_domain == domain]


class BoneWeight(BaseModel):
    """Single bone influence on a mesh vertex."""

    bone_name: str
    weight: float = Field(gt=0.0, le=1.0)


class MeshAsset(BaseModel):
    """SL Bento-compatible 3D mesh asset metadata and geometry references."""

    asset_id: str = Field(default_factory=lambda: f"mesh_{uuid4().hex[:10]}")
    name: str = "sl_bento_head"
    rig_profile: str = Field(default="sl_bento_v1")
    vertex_count: int = Field(default=0, ge=0)
    face_count: int = Field(default=0, ge=0)
    geometry_ref: str | None = Field(
        default=None, description="Path/URI to mesh buffer (.npz / .obj / .dae)."
    )
    bone_names: list[str] = Field(
        default_factory=lambda: ["mHead", "mFaceRoot", "mFaceNoseBase", "mFaceJaw"],
        description="Referenced SL Bento skeleton bones.",
    )
    max_influences_per_vertex: int = Field(default=4, ge=1, le=4)
    has_uv_head: bool = True


class MorphTarget(BaseModel):
    """Single parametric morph target (shape key) for facial/body sliders."""

    name: str
    label: str
    category: str = Field(default="face", description="face | nose | lips | eyes | jaw | body")
    value: float = Field(default=0.0, ge=-1.0, le=1.0)
    min_value: float = -1.0
    max_value: float = 1.0
    delta_ref: str | None = Field(
        default=None, description="Optional path/URI to sparse vertex displacement array."
    )


class MorphAsset(BaseModel):
    """Collection of independent facial & body morph targets."""

    asset_id: str = Field(default_factory=lambda: f"morph_{uuid4().hex[:10]}")
    targets: dict[str, MorphTarget] = Field(default_factory=dict)

    def set_value(self, name: str, value: float) -> float:
        """Clamp and update a morph target value, returning the applied value."""
        if name not in self.targets:
            raise KeyError(f"Unknown morph target: {name}")
        target = self.targets[name]
        clamped = max(target.min_value, min(target.max_value, value))
        target.value = clamped
        return clamped


class MaterialAsset(BaseModel):
    """Material & surface shading parameters (SL Materials / PBR compatible)."""

    asset_id: str = Field(default_factory=lambda: f"mat_{uuid4().hex[:10]}")
    name: str = "sl_skin_default"
    roughness: float = Field(default=0.55, ge=0.0, le=1.0)
    specular_intensity: float = Field(default=0.18, ge=0.0, le=1.0)
    subsurface_weight: float = Field(default=0.25, ge=0.0, le=1.0)
    normal_map_ref: str | None = None
    specular_map_ref: str | None = None
    pore_detail_strength: float = Field(default=0.5, ge=0.0, le=1.0)


class EditOperation(BaseModel):
    """Structured atomic edit operation produced locally or by the AI Appearance Engine."""

    op_id: str = Field(default_factory=lambda: f"op_{uuid4().hex[:10]}")
    domain: EditDomain
    op_type: EditOperationType
    target_regions: list[str] = Field(
        default_factory=list,
        description="Semantic or UV regions to modify (e.g. ['nose_bridge'], ['cheeks']).",
    )
    protected_regions: list[ProtectionRegion] = Field(
        default_factory=list,
        description="Regions that MUST remain unchanged (e.g. nose_ala, facial_landmarks).",
    )
    parameters: dict[str, Any] = Field(default_factory=dict)
    prompt_clause: str | None = Field(
        default=None, description="Original natural-language clause mapped to this operation."
    )

    @field_validator("target_regions")
    @classmethod
    def _strip_regions(cls, values: list[str]) -> list[str]:
        return [v.strip() for v in values if v.strip()]


class AppearanceState(BaseModel):
    """Complete unified state of an avatar project at a given revision."""

    schema_version: str = "1.0.0"
    project_id: str = Field(default_factory=lambda: f"proj_{uuid4().hex[:10]}")
    project_name: str = "Untitled SL Avatar"
    revision_id: str = Field(default_factory=lambda: f"rev_{uuid4().hex[:10]}")
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    skin: SkinAsset = Field(default_factory=SkinAsset)
    mesh: MeshAsset = Field(default_factory=MeshAsset)
    morphs: MorphAsset = Field(default_factory=MorphAsset)
    material: MaterialAsset = Field(default_factory=MaterialAsset)
    active_protections: list[ProtectionRegion] = Field(default_factory=list)
    texture_doc: Any = Field(
        default=None,
        description="Optional Creator TextureDocument (PaintLayers, UVMapping, SelectionMask).",
    )
    workflow_origin: str = Field(
        default="creator",
        description="Project origin workspace: 'creator' | 'photo2skin'.",
    )
    conversation_context: list[dict[str, str]] = Field(
        default_factory=list,
        description="Multi-turn natural-language dialogue history for iterative appearance edits.",
    )


def create_default_appearance_state(
    project_name: str = "Default SL Avatar",
    workflow_origin: str = "creator",
) -> AppearanceState:
    """Create a starter AppearanceState with standard SL morph targets and base skin layers."""
    from slskin_core.creator import TextureDocument

    morphs = MorphAsset(
        targets={
            "nose_bridge_height": MorphTarget(
                name="nose_bridge_height", label="Nose Bridge Height", category="nose", value=0.0
            ),
            "nose_ala_width": MorphTarget(
                name="nose_ala_width", label="Nose Wing Width", category="nose", value=0.0
            ),
            "lip_thickness": MorphTarget(
                name="lip_thickness", label="Lip Thickness", category="lips", value=0.0
            ),
            "jaw_width": MorphTarget(
                name="jaw_width", label="Jaw Width", category="jaw", value=0.0
            ),
            "cheek_fullness": MorphTarget(
                name="cheek_fullness", label="Cheek Fullness", category="face", value=0.0
            ),
        }
    )
    skin = SkinAsset(
        resolution=TextureResolution.RES_1024,
        layers=[
            SkinLayer(
                name="SL Head Base Template",
                role=SkinLayerRole.BASE_TEMPLATE,
                uv_domain=SkinUVDomain.HEAD,
            ),
            SkinLayer(
                name="SL Upper Body Base Template",
                role=SkinLayerRole.BASE_TEMPLATE,
                uv_domain=SkinUVDomain.UPPER_BODY,
            ),
            SkinLayer(
                name="SL Lower Body Base Template",
                role=SkinLayerRole.BASE_TEMPLATE,
                uv_domain=SkinUVDomain.LOWER_BODY,
            ),
        ],
    )
    return AppearanceState(
        project_name=project_name,
        skin=skin,
        morphs=morphs,
        texture_doc=TextureDocument(),
        workflow_origin=workflow_origin,
    )
