"""HTTP and WebSocket communication contracts between local client and cloud AI service."""

from __future__ import annotations

from enum import Enum
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field

from slskin_core.assets import AppearanceState, EditDomain, EditOperation, ProtectionRegion


class JobStatus(str, Enum):
    """Lifecycle states for asynchronous cloud AI jobs."""

    QUEUED = "queued"
    PLANNING = "planning"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"


class AppearanceEditRequest(BaseModel):
    """Client -> Cloud request for natural-language appearance editing."""

    request_id: str = Field(default_factory=lambda: f"req_{uuid4().hex[:10]}")
    prompt: str = Field(min_length=1, description="User natural-language instruction.")
    state: AppearanceState
    explicit_protections: list[ProtectionRegion] = Field(default_factory=list)
    preview_image_b64: str | None = Field(
        default=None, description="Optional base64 PNG snapshot from the local 3D viewport."
    )
    dry_run_plan_only: bool = Field(
        default=False,
        description="If true, return only the structured EditOperation plan.",
    )


class AppearanceEditPlan(BaseModel):
    """Structured output of the AI Appearance Engine intent planner."""

    plan_id: str = Field(default_factory=lambda: f"plan_{uuid4().hex[:10]}")
    prompt: str
    operations: list[EditOperation]
    requires_cloud_gpu: bool = False
    explanation: str = ""


class AppearanceEditResponse(BaseModel):
    """Cloud -> Client result after planning/executing an appearance edit."""

    job_id: str
    status: JobStatus
    plan: AppearanceEditPlan
    updated_state: AppearanceState | None = None
    backend_name: str = "mock-appearance-v0"
    warnings: list[str] = Field(default_factory=list)


class JobStatusUpdate(BaseModel):
    """WebSocket progress event streamed from cloud to client."""

    job_id: str
    status: JobStatus
    progress: float = Field(ge=0.0, le=1.0)
    message: str = ""


class InpaintRequest(BaseModel):
    """Client -> Cloud request for masked local AI inpainting."""

    request_id: str = Field(default_factory=lambda: f"inpaint_{uuid4().hex[:10]}")
    source_image_b64: str
    editable_mask_b64: str
    protection_mask_b64: str | None = None
    reference_image_b64: str | None = None
    prompt: str = Field(min_length=1)
    edit_domain: EditDomain = EditDomain.SKIN_TEXTURE
    strength: float = Field(default=0.65, ge=0.0, le=1.0)
    preserve_features: list[str] = Field(default_factory=list)
    uv_seam_repair: bool = True
    source_revision: str | None = None


class InpaintResponse(BaseModel):
    """Cloud -> Client result for masked local AI inpainting."""

    job_id: str
    status: JobStatus
    preview_image_b64: str | None = None
    result_image_b64: str | None = None
    execution_metadata: dict[str, Any] = Field(default_factory=dict)
