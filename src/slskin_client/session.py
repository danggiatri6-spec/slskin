"""Shared project session connecting Photo2Skin and Creator workspaces."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from slskin_core.assets import (
    AppearanceState,
    SkinUVDomain,
    TextureResolution,
    create_default_appearance_state,
)
from slskin_core.brush_engine import BrushDefinition, BrushEngine, BrushPresetRegistry
from slskin_core.builtin_avatars import AvatarGender, generate_builtin_sl_avatar
from slskin_core.creator import BrushSettings, PaintLayer, TextureDocument
from slskin_core.history import HistoryDAG
from slskin_core.mesh.llm_importer import load_native_sl_avatar
from slskin_core.mesh.mesh_model import SLMeshData
from slskin_core.morph.morph_engine import MorphEngine
from slskin_core.paint_engine import PaintEngine
from slskin_core.photo2skin.detector_factory import (
    create_face_detector,
    create_landmark_detector,
)
from slskin_core.photo2skin.photo2skin_pipeline import Photo2SkinPipeline, Photo2SkinResult
from slskin_core.photo2skin.photo_alignment import (
    MeshUVCalibrationProfile,
    mesh_uv_fingerprint,
)
from slskin_core.photo2skin.photo_parser import PhotoInput
from slskin_core.project_io import load_project, save_project
from slskin_core.test_assets import generate_test_uv_texture


class ProjectSession:
    """Shared asset, texture, PaintEngine, and revision history session across workspaces."""

    def __init__(self, initial_state: AppearanceState | None = None) -> None:
        state = initial_state or create_default_appearance_state(
            project_name="Blank Creator Project",
            workflow_origin="creator",
        )
        if state.texture_doc is None:
            state.texture_doc = TextureDocument()
        self.history = HistoryDAG(state)
        res = int(self.texture_doc.resolution.value)
        self.paint_engine = PaintEngine(width=res, height=res)
        self.brush_registry = BrushPresetRegistry()
        self.brush_engine = BrushEngine(self.paint_engine)
        self.active_preset: BrushDefinition = self.brush_registry.get("basic_brush")
        self.brush = BrushSettings()
        self.active_paint_layer_id: str | None = (
            self.texture_doc.paint_layers[0].layer_id if self.texture_doc.paint_layers else None
        )
        self._base_textures: dict[SkinUVDomain, Image.Image] = {}
        self._rebuild_base_textures(res)
        self.active_mesh: SLMeshData = self._build_default_mesh_data()
        self.morph_engine = MorphEngine(self.active_mesh.positions, self.active_mesh.faces)
        self.photo_inputs: list[tuple[PhotoInput, Image.Image]] = []
        landmark_detector = create_landmark_detector()
        self.photo2skin_pipeline = Photo2SkinPipeline(
            face_detector=create_face_detector(landmark_detector),
            landmark_detector=landmark_detector,
        )
        self.last_photo2skin_result: Photo2SkinResult | None = None
        self.head_mesh_calibration_profile: MeshUVCalibrationProfile | None = None

    def _build_proxy_mesh_data(self) -> SLMeshData:
        return generate_builtin_sl_avatar("female")

    def _build_default_mesh_data(self) -> SLMeshData:
        """Prefer the official SL system avatar; use the loft proxy only as a fallback."""
        try:
            return load_native_sl_avatar("female")
        except FileNotFoundError:
            return self._build_proxy_mesh_data()

    def set_builtin_avatar(self, gender: AvatarGender) -> SLMeshData:
        try:
            mesh = load_native_sl_avatar(gender)
        except FileNotFoundError:
            mesh = generate_builtin_sl_avatar(gender)
        self.set_active_mesh(mesh)
        return mesh

    def set_active_mesh(self, mesh: SLMeshData) -> None:
        # A calibration is tied to exact geometry, UVs, topology and normals.
        # Never reuse anchors after changing to a different mesh.
        if self.head_mesh_calibration_profile is not None:
            try:
                fingerprint = mesh_uv_fingerprint(mesh)
            except (AttributeError, TypeError, ValueError):
                self.head_mesh_calibration_profile = None
            else:
                if fingerprint != self.head_mesh_calibration_profile.mesh_fingerprint:
                    self.head_mesh_calibration_profile = None
        self.active_mesh = mesh
        self.morph_engine = MorphEngine(
            mesh.positions, mesh.faces, mesh_profile_id=mesh.profile.profile_id
        )

    def set_base_texture(self, domain: SkinUVDomain, img: Image.Image) -> None:
        self._base_textures[domain] = img.convert("RGBA")

    def _rebuild_base_textures(self, res: int) -> None:
        self._base_textures = {
            SkinUVDomain.HEAD: generate_test_uv_texture(SkinUVDomain.HEAD, size=res),
            SkinUVDomain.UPPER_BODY: generate_test_uv_texture(SkinUVDomain.UPPER_BODY, size=res),
            SkinUVDomain.LOWER_BODY: generate_test_uv_texture(SkinUVDomain.LOWER_BODY, size=res),
        }

    @property
    def state(self) -> AppearanceState:
        return self.history.current_state

    @property
    def texture_doc(self) -> TextureDocument:
        if isinstance(self.state.texture_doc, dict):
            self.state.texture_doc = TextureDocument.model_validate(self.state.texture_doc)
        elif self.state.texture_doc is None:
            self.state.texture_doc = TextureDocument()
        return self.state.texture_doc

    def get_active_paint_layer(self) -> PaintLayer | None:
        doc = self.texture_doc
        if not doc.paint_layers:
            return None
        for layer in doc.paint_layers:
            if layer.layer_id == self.active_paint_layer_id:
                return layer
        self.active_paint_layer_id = doc.paint_layers[0].layer_id
        return doc.paint_layers[0]

    def get_base_texture(self, domain: SkinUVDomain) -> Image.Image:
        res = int(self.texture_doc.resolution.value)
        if domain not in self._base_textures or self._base_textures[domain].width != res:
            self._base_textures[domain] = generate_test_uv_texture(domain, size=res)
        return self._base_textures[domain]

    def get_preview_texture(self, domain: SkinUVDomain) -> Image.Image:
        """Return composited RGBA texture (base template + visible PaintLayers)."""
        base = self.get_base_texture(domain)
        return self.paint_engine.composite(base, self.texture_doc, domain)

    def create_blank_creator_project(self, name: str = "Blank Creator Project") -> AppearanceState:
        state = create_default_appearance_state(project_name=name, workflow_origin="creator")
        self.history = HistoryDAG(state)
        res = int(self.texture_doc.resolution.value)
        self.paint_engine = PaintEngine(width=res, height=res)
        self.brush_engine = BrushEngine(self.paint_engine)
        self.active_paint_layer_id = (
            self.texture_doc.paint_layers[0].layer_id if self.texture_doc.paint_layers else None
        )
        return self.state

    def create_template_creator_project(
        self, name: str = "Creator Template Project"
    ) -> AppearanceState:
        """Create a Creator project pre-populated with the 9 standard SL skin/makeup layers."""
        state = create_default_appearance_state(project_name=name, workflow_origin="creator")
        state.texture_doc = TextureDocument.with_default_templates()
        self.history = HistoryDAG(state)
        res = int(self.texture_doc.resolution.value)
        self.paint_engine = PaintEngine(width=res, height=res)
        self.brush_engine = BrushEngine(self.paint_engine)
        self.active_paint_layer_id = self.texture_doc.paint_layers[0].layer_id
        return self.state

    def create_photo2skin_project(
        self,
        name: str = "Photo2Skin Project",
        resolution: TextureResolution = TextureResolution.RES_1024,
    ) -> AppearanceState:
        state = create_default_appearance_state(project_name=name, workflow_origin="photo2skin")
        state.skin.resolution = resolution
        if isinstance(state.texture_doc, TextureDocument):
            state.texture_doc.resolution = resolution
        self.history = HistoryDAG(state)
        res = int(resolution.value)
        self.paint_engine = PaintEngine(width=res, height=res)
        if not self._base_textures:
            self._rebuild_base_textures(res)
        else:
            for dom in (SkinUVDomain.HEAD, SkinUVDomain.UPPER_BODY, SkinUVDomain.LOWER_BODY):
                if dom in self._base_textures:
                    img = self._base_textures[dom]
                    if img.size != (res, res):
                        self._base_textures[dom] = img.resize(
                            (res, res), Image.Resampling.BILINEAR
                        )
                else:
                    self._base_textures[dom] = generate_test_uv_texture(dom, size=res)
        self.active_paint_layer_id = (
            self.texture_doc.paint_layers[0].layer_id if self.texture_doc.paint_layers else None
        )
        return self.state

    def save_to_dir(self, project_dir: str | Path) -> Path:
        return save_project(
            project_dir,
            self.state,
            self.paint_engine,
            base_textures=self._base_textures,
        )

    def load_from_dir(self, project_dir: str | Path) -> AppearanceState:
        state, engine = load_project(project_dir)
        self.history = HistoryDAG(state)
        self.paint_engine = engine
        self.brush_engine = BrushEngine(self.paint_engine)
        self._rebuild_base_textures(engine.width)
        base_dir = Path(project_dir) / "base_textures"
        for domain in (
            SkinUVDomain.HEAD,
            SkinUVDomain.UPPER_BODY,
            SkinUVDomain.LOWER_BODY,
        ):
            texture_path = base_dir / f"{domain.value}.png"
            if texture_path.is_file():
                try:
                    with Image.open(texture_path) as source:
                        self._base_textures[domain] = source.convert("RGBA").resize(
                            (engine.width, engine.height), Image.Resampling.LANCZOS
                        )
                except OSError:
                    # Keep a generated fallback if an optional base texture is corrupt.
                    pass
        self.active_paint_layer_id = (
            self.texture_doc.paint_layers[0].layer_id if self.texture_doc.paint_layers else None
        )
        return self.state
