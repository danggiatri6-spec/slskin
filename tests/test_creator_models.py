"""Serialization, deserialization, and functional tests for M1 Creator models and AIEditPlan."""

from fastapi.testclient import TestClient

from slskin_cloud.app import app
from slskin_core.assets import (
    SkinLayer,
    SkinLayerRole,
    SkinUVDomain,
    create_default_appearance_state,
)
from slskin_core.creator import (
    AIEditCategory,
    AIEditPlan,
    BrushSettings,
    BrushToolType,
    PaintLayer,
    PaintStroke,
    SelectionMask,
    SurfacePoint3D,
    TextureDocument,
    UVCoordinate2D,
    UVMapping,
)
from slskin_core.protocol import AppearanceEditRequest


def test_creator_models_roundtrip_serialization() -> None:
    brush = BrushSettings(tool=BrushToolType.BRUSH, size_px=18.0, opacity=0.75)
    pt2d = UVCoordinate2D(u=0.45, v=0.52)
    pt3d = SurfacePoint3D(x=0.1, y=0.2, z=0.65, uv=pt2d, face_index=12)
    stroke = PaintStroke(
        layer_id="paint_1",
        uv_domain=SkinUVDomain.HEAD,
        brush=brush,
        points_2d=[pt2d],
        points_3d=[pt3d],
    )
    paint_layer = PaintLayer(
        layer_id="paint_1",
        name="Freckles Paint",
        uv_domain=SkinUVDomain.HEAD,
        order=1,
        opacity=0.8,
        strokes=[stroke],
    )
    sel = SelectionMask(
        name="Cheek Region",
        uv_domain=SkinUVDomain.HEAD,
        polygon_uv=[UVCoordinate2D(u=0.3, v=0.4), UVCoordinate2D(u=0.6, v=0.5)],
    )
    uv_map = UVMapping(domain=SkinUVDomain.HEAD, island_names=["face_front"])
    doc = TextureDocument(
        uv_mappings={SkinUVDomain.HEAD.value: uv_map},
        paint_layers=[paint_layer],
        active_selection=sel,
    )

    raw_json = doc.model_dump_json()
    restored = TextureDocument.model_validate_json(raw_json)
    assert restored.paint_layers[0].name == "Freckles Paint"
    assert restored.paint_layers[0].strokes[0].points_3d[0].uv == pt2d
    assert restored.active_selection is not None
    assert restored.active_selection.name == "Cheek Region"


def test_paint_layer_distinct_from_skin_layer() -> None:
    skin_layer = SkinLayer(
        name="Semantic Base",
        role=SkinLayerRole.BASE_TEMPLATE,
        uv_domain=SkinUVDomain.HEAD,
    )
    paint_layer = PaintLayer(name="User Brush Layer", uv_domain=SkinUVDomain.HEAD)
    assert type(skin_layer) is not type(paint_layer)
    assert hasattr(skin_layer, "role")
    assert hasattr(paint_layer, "strokes")


def test_texture_document_layer_operations() -> None:
    doc = TextureDocument()
    assert len(doc.paint_layers) == 1
    l2 = doc.add_paint_layer("Blush")
    assert len(doc.paint_layers) == 2
    assert doc.paint_layers[1].order == 1

    assert doc.move_layer(l2.layer_id, -1) is True
    assert doc.paint_layers[0].layer_id == l2.layer_id
    assert doc.paint_layers[0].order == 0

    doc.set_layer_visibility(l2.layer_id, False)
    assert doc.paint_layers[0].visible is False

    doc.set_layer_opacity(l2.layer_id, 0.42)
    assert doc.paint_layers[0].opacity == 0.42

    assert doc.remove_paint_layer(l2.layer_id) is True
    assert len(doc.paint_layers) == 1


def test_ai_edit_plan_roundtrip_and_cloud_endpoint() -> None:
    state = create_default_appearance_state()
    req = AppearanceEditRequest(
        prompt="鼻梁更加立体，但不要改变鼻翼，同时让皮肤材质更哑光",
        state=state,
        dry_run_plan_only=True,
    )
    client = TestClient(app)
    resp = client.post("/v1/appearance/ai-plan", json=req.model_dump(mode="json"))
    assert resp.status_code == 200
    plan = AIEditPlan.model_validate(resp.json())
    assert AIEditCategory.MESH_GEOMETRY in plan.categories
    assert AIEditCategory.MATERIAL in plan.categories
    assert AIEditCategory.COMBINED_APPEARANCE in plan.categories
    assert any(p.region_id == "nose_ala" for p in plan.protection_mask)
    assert plan.source_revision == state.revision_id
