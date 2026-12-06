"""SL Mesh data models, validation, DAE/OBJ import, skeleton/weights, and serialization."""

from slskin_core.mesh.mesh_importer import import_dae_mesh, import_obj_mesh, import_sl_mesh
from slskin_core.mesh.mesh_model import CoordinateSystemMeta, MeshDomain, SLMeshData
from slskin_core.mesh.mesh_profile import MeshValidationReport, SLMeshProfile
from slskin_core.mesh.mesh_serializer import load_mesh_bundle, save_mesh_bundle
from slskin_core.mesh.mesh_transform import transform_mesh_coordinates
from slskin_core.mesh.mesh_validator import validate_mesh_topology
from slskin_core.mesh.skeleton import SkeletonHierarchy, SkeletonJoint
from slskin_core.mesh.skin_weights import SkinWeightTable, VertexWeightEntry
from slskin_core.mesh.uv_mapping import MeshUVMapping

__all__ = [
    "CoordinateSystemMeta",
    "MeshDomain",
    "MeshUVMapping",
    "MeshValidationReport",
    "SLMeshData",
    "SLMeshProfile",
    "SkeletonHierarchy",
    "SkeletonJoint",
    "SkinWeightTable",
    "VertexWeightEntry",
    "import_dae_mesh",
    "import_obj_mesh",
    "import_sl_mesh",
    "load_mesh_bundle",
    "save_mesh_bundle",
    "transform_mesh_coordinates",
    "validate_mesh_topology",
]
