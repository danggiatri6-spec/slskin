"""Second Life asset manifest and SHA256 integrity verification."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field

from slskin_core.mesh_importer import compute_file_sha256


class SLAssetEntry(BaseModel):
    """Manifest entry for an external Second Life or third-party Bento asset."""

    asset_id: str
    name: str
    category: str  # "sl_official" | "third_party_bento"
    license_notice: str
    relative_path: str
    expected_sha256: str | None = None
    present_locally: bool = False


class SLAssetManifest(BaseModel):
    """Inventory of legal SL System/Bento reference assets."""

    schema_version: str = "1.0.0"
    entries: list[SLAssetEntry] = Field(default_factory=list)


def verify_asset_sha256(file_path: str | Path, expected_sha256: str) -> bool:
    """Verify SHA256 digest of a user-imported SL asset."""
    actual = compute_file_sha256(file_path)
    return actual.lower() == expected_sha256.strip().lower()


def create_default_asset_manifest() -> SLAssetManifest:
    """Create honest manifest documenting that no external SL assets are bundled."""
    return SLAssetManifest(
        entries=[
            SLAssetEntry(
                asset_id="sl_official_system_head",
                name="Second Life Official System Avatar Head (OBJ/DAE)",
                category="sl_official",
                license_notice=(
                    "Linden Lab Second Life Avatar Reference; "
                    "user must supply from official SL wiki/SDK."
                ),
                relative_path="assets/sl_official/sl_system_head.obj",
                present_locally=False,
            ),
            SLAssetEntry(
                asset_id="third_party_bento_head",
                name="Third-Party Bento Mesh Head Dev Kit (DAE/OBJ)",
                category="third_party_bento",
                license_notice=(
                    "Subject to third-party creator Dev Kit license (e.g. Lelutka/Catwa/Genus); "
                    "not redistributed with slskin."
                ),
                relative_path="assets/third_party_bento/bento_head.dae",
                present_locally=False,
            ),
        ]
    )
