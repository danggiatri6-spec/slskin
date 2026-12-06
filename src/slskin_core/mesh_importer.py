"""Backward-compatible facade re-exporting from slskin_core.mesh."""

from slskin_core.mesh.mesh_importer import (
    compute_file_sha256,
    import_dae_mesh,
    import_obj_mesh,
    import_sl_mesh,
)
from slskin_core.mesh.mesh_model import SLMeshData as ImportedMeshData
from slskin_core.mesh.mesh_profile import MeshValidationReport, SLMeshProfile

__all__ = [
    "ImportedMeshData",
    "MeshValidationReport",
    "SLMeshProfile",
    "compute_file_sha256",
    "import_dae_mesh",
    "import_obj_mesh",
    "import_sl_mesh",
]
