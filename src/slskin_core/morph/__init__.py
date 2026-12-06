"""Real vertex Morph Engine for SL Mesh geometry deformation."""

from slskin_core.morph.morph_blender import blend_morph_positions
from slskin_core.morph.morph_engine import MorphEngine
from slskin_core.morph.morph_history import MorphHistory
from slskin_core.morph.morph_mask import build_spatial_vertex_mask
from slskin_core.morph.morph_registry import MorphRegistry, create_builtin_editor_morphs
from slskin_core.morph.morph_target import MorphMetadata, VertexMorphTarget
from slskin_core.morph.morph_validator import MorphValidationResult, validate_morphed_mesh

__all__ = [
    "MorphEngine",
    "MorphHistory",
    "MorphMetadata",
    "MorphRegistry",
    "MorphValidationResult",
    "VertexMorphTarget",
    "blend_morph_positions",
    "build_spatial_vertex_mask",
    "create_builtin_editor_morphs",
    "validate_morphed_mesh",
]
