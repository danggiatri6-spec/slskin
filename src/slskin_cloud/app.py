"""FastAPI application for the slskin Cloud AI Service."""

from __future__ import annotations

from uuid import uuid4

import uvicorn
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect

from slskin_cloud.engine import AppearanceBackend, IntentRouter, MockAppearanceBackend
from slskin_cloud.engine.inpaint import (
    InpaintingBackend,
    LocalInpaintingBackend,
    MockInpaintingBackend,
    OpenAIImageInpaintingBackend,
    RemoteInpaintingBackend,
    encode_b64_image,
)
from slskin_cloud.engine.provider_registry import ProviderNotConfiguredError, ProviderRegistry
from slskin_core.creator import AIEditPlan
from slskin_core.protocol import (
    AppearanceEditRequest,
    AppearanceEditResponse,
    InpaintRequest,
    InpaintResponse,
    JobStatus,
    JobStatusUpdate,
)

app = FastAPI(
    title="slskin Cloud AI Service",
    version="0.1.0",
    description="Pluggable AI Appearance Engine HTTP/WebSocket API for slskin.",
)

_BACKENDS: dict[str, AppearanceBackend] = {}
_DEFAULT_BACKEND_NAME = "mock-appearance-v0"
_INPAINT_BACKENDS: dict[str, InpaintingBackend] = {}
_DEFAULT_INPAINT_BACKEND = "mock-inpaint-v0"
_PROVIDER_REGISTRY = ProviderRegistry()
_JOBS: dict[str, AppearanceEditResponse | InpaintResponse] = {}


def register_backend(backend: AppearanceBackend, *, set_default: bool = False) -> None:
    """Register a pluggable AI model backend."""
    global _DEFAULT_BACKEND_NAME
    _BACKENDS[backend.name] = backend
    if set_default:
        _DEFAULT_BACKEND_NAME = backend.name


def get_backend(name: str | None = None) -> AppearanceBackend:
    target = name or _DEFAULT_BACKEND_NAME
    if target not in _BACKENDS:
        raise HTTPException(status_code=404, detail=f"Unknown AI backend: {target}")
    return _BACKENDS[target]


register_backend(MockAppearanceBackend(), set_default=True)


def register_inpaint_backend(backend: InpaintingBackend, *, set_default: bool = False) -> None:
    """Register a pluggable masked inpainting backend."""
    global _DEFAULT_INPAINT_BACKEND
    _INPAINT_BACKENDS[backend.model_id] = backend
    if set_default:
        _DEFAULT_INPAINT_BACKEND = backend.model_id


def get_inpaint_backend(model_id: str | None = None) -> InpaintingBackend:
    target = model_id or _DEFAULT_INPAINT_BACKEND
    if target not in _INPAINT_BACKENDS:
        raise HTTPException(status_code=404, detail=f"Unknown inpaint backend: {target}")
    return _INPAINT_BACKENDS[target]


register_inpaint_backend(MockInpaintingBackend(), set_default=True)
register_inpaint_backend(OpenAIImageInpaintingBackend(), set_default=False)
register_inpaint_backend(RemoteInpaintingBackend(), set_default=False)
register_inpaint_backend(LocalInpaintingBackend(), set_default=False)


@app.get("/health")
async def health() -> dict[str, object]:
    """Health check endpoint."""
    return {
        "status": "ok",
        "service": "slskin-cloud",
        "version": app.version,
        "default_backend": _DEFAULT_BACKEND_NAME,
    }


@app.get("/v1/backends")
async def list_backends() -> dict[str, object]:
    """List available pluggable AI backends."""
    return {
        "default": _DEFAULT_BACKEND_NAME,
        "backends": list(_BACKENDS.keys()),
    }


@app.post("/v1/appearance/edit", response_model=AppearanceEditResponse)
async def edit_appearance(
    request: AppearanceEditRequest,
    backend: str | None = None,
) -> AppearanceEditResponse:
    """Plan and optionally execute a natural-language appearance edit."""
    engine = get_backend(backend)
    job_id = f"job_{uuid4().hex[:10]}"
    plan = await engine.plan(request)

    if request.dry_run_plan_only:
        resp = AppearanceEditResponse(
            job_id=job_id,
            status=JobStatus.SUCCEEDED,
            plan=plan,
            updated_state=None,
            backend_name=engine.name,
        )
    else:
        updated_state = await engine.execute(request, plan)
        resp = AppearanceEditResponse(
            job_id=job_id,
            status=JobStatus.SUCCEEDED,
            plan=plan,
            updated_state=updated_state,
            backend_name=engine.name,
        )

    _JOBS[job_id] = resp
    return resp


@app.post("/v1/appearance/ai-plan", response_model=AIEditPlan)
async def create_ai_edit_plan(request: AppearanceEditRequest) -> AIEditPlan:
    """Return an extended M1 AIEditPlan without executing heavy GPU inference."""
    router = IntentRouter()
    return router.build_ai_edit_plan(request)


@app.get("/v1/inpaint-backends")
async def list_inpaint_backends() -> dict[str, object]:
    """List pluggable masked inpainting backends."""
    return {
        "default": _DEFAULT_INPAINT_BACKEND,
        "backends": list(_INPAINT_BACKENDS.keys()),
    }


@app.get("/v1/providers")
async def get_provider_readiness() -> dict[str, object]:
    """Return configured external AI providers or PROVIDER_NOT_CONFIGURED."""
    try:
        active = _PROVIDER_REGISTRY.get_active_provider()
        return {
            "status": "CONFIGURED",
            "active_provider": active.model_dump(),
            "providers": [p.model_dump() for p in _PROVIDER_REGISTRY.list_providers()],
        }
    except ProviderNotConfiguredError as exc:
        return {
            "status": exc.code,
            "message": str(exc),
            "providers": [],
        }


@app.post("/v1/appearance/inpaint", response_model=InpaintResponse)
async def inpaint_appearance(
    request: InpaintRequest,
    backend: str | None = None,
) -> InpaintResponse:
    """Execute masked local AI inpainting strictly within editable_mask."""
    engine = get_inpaint_backend(backend)
    job_id = f"job_{uuid4().hex[:10]}"
    try:
        result_img, metadata = await engine.inpaint(request)
    except NotImplementedError as exc:
        raise HTTPException(status_code=501, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        resp = InpaintResponse(
            job_id=job_id,
            status=JobStatus.FAILED,
            execution_metadata={"error": str(exc), "model_id": engine.model_id},
        )
        _JOBS[job_id] = resp
        return resp

    b64_result = encode_b64_image(result_img)
    resp = InpaintResponse(
        job_id=job_id,
        status=JobStatus.SUCCEEDED,
        preview_image_b64=b64_result,
        result_image_b64=b64_result,
        execution_metadata=metadata,
    )
    _JOBS[job_id] = resp
    return resp


@app.get("/v1/jobs/{job_id}")
async def get_job(job_id: str) -> AppearanceEditResponse | InpaintResponse:
    """Retrieve a previously submitted appearance edit job."""
    if job_id not in _JOBS:
        raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
    return _JOBS[job_id]


@app.websocket("/v1/ws/jobs/{job_id}")
async def job_progress_ws(websocket: WebSocket, job_id: str) -> None:
    """Stream job progress updates over WebSocket."""
    await websocket.accept()
    try:
        if job_id in _JOBS:
            job = _JOBS[job_id]
            update = JobStatusUpdate(
                job_id=job_id,
                status=job.status,
                progress=1.0 if job.status == JobStatus.SUCCEEDED else 0.5,
                message=f"Job {job_id} status: {job.status.value}",
            )
        else:
            update = JobStatusUpdate(
                job_id=job_id,
                status=JobStatus.QUEUED,
                progress=0.0,
                message=f"Job {job_id} queued.",
            )
        await websocket.send_json(update.model_dump())
        await websocket.close()
    except WebSocketDisconnect:
        return


def run_dev() -> None:
    """Run local development ASGI server."""
    uvicorn.run("slskin_cloud.app:app", host="127.0.0.1", port=8000, reload=True)
