"""Tests for Cloud FastAPI service, WebSocket progress, and AI Appearance Engine routing."""

from fastapi.testclient import TestClient

from slskin_cloud.app import app
from slskin_core.assets import EditDomain, create_default_appearance_state
from slskin_core.protocol import AppearanceEditRequest, JobStatus

client = TestClient(app)


def test_health_and_backends() -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["default_backend"] == "mock-appearance-v0"

    backends_resp = client.get("/v1/backends")
    assert backends_resp.status_code == 200
    assert "mock-appearance-v0" in backends_resp.json()["backends"]


def test_intent_routing_protects_nose_ala() -> None:
    state = create_default_appearance_state()
    req = AppearanceEditRequest(prompt="鼻梁更加立体，但不要改变鼻翼", state=state)
    resp = client.post("/v1/appearance/edit", json=req.model_dump(mode="json"))
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == JobStatus.SUCCEEDED.value
    ops = body["plan"]["operations"]
    assert any(op["domain"] == EditDomain.MESH_GEOMETRY.value for op in ops)
    mesh_op = next(op for op in ops if op["domain"] == EditDomain.MESH_GEOMETRY.value)
    assert any(p["region_id"] == "nose_ala" for p in mesh_op["protected_regions"])

    # Verify job lookup & WebSocket status stream
    job_id = body["job_id"]
    job_resp = client.get(f"/v1/jobs/{job_id}")
    assert job_resp.status_code == 200
    with client.websocket_connect(f"/v1/ws/jobs/{job_id}") as ws:
        ws_msg = ws.receive_json()
        assert ws_msg["job_id"] == job_id
        assert ws_msg["status"] == JobStatus.SUCCEEDED.value


def test_intent_routing_distinguishes_domains() -> None:
    state = create_default_appearance_state()

    # Makeup / freckles
    r1 = client.post(
        "/v1/appearance/edit",
        json=AppearanceEditRequest(
            prompt="增加自然雀斑", state=state, dry_run_plan_only=True
        ).model_dump(mode="json"),
    )
    assert r1.status_code == 200
    assert r1.json()["plan"]["operations"][0]["domain"] == EditDomain.MAKEUP.value

    # Color harmonization preserving facial landmarks
    r2 = client.post(
        "/v1/appearance/edit",
        json=AppearanceEditRequest(
            prompt="保留五官，只改变肤色", state=state, dry_run_plan_only=True
        ).model_dump(mode="json"),
    )
    assert r2.status_code == 200
    op2 = r2.json()["plan"]["operations"][0]
    assert op2["domain"] == EditDomain.SKIN_TEXTURE.value
    assert any(p["region_id"] == "facial_landmarks" for p in op2["protected_regions"])
