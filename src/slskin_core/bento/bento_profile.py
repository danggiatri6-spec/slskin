"""BentoProfile metadata distinguishing official vs third-party vs test skeletons."""

from __future__ import annotations

from pydantic import BaseModel

from slskin_core.bento.skeleton_validator import SkeletonValidationReport


class BentoProfile(BaseModel):
    profile_id: str
    skeleton_type: str  # sl_official_bento | third_party_bento | custom | test
    official_verified: bool = False
    validation: SkeletonValidationReport
