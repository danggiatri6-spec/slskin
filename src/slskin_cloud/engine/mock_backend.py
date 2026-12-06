"""Lightweight deterministic M0 backend for end-to-end protocol & client testing."""

from __future__ import annotations

from slskin_cloud.engine.base import AppearanceBackend
from slskin_cloud.engine.router import IntentRouter
from slskin_core.assets import (
    AppearanceState,
    EditOperationType,
    SkinLayer,
    SkinLayerRole,
    SkinUVDomain,
)
from slskin_core.protocol import AppearanceEditPlan, AppearanceEditRequest


class MockAppearanceBackend(AppearanceBackend):
    """Executes structured plans deterministically without GPU inference."""

    def __init__(self) -> None:
        self._router = IntentRouter()

    @property
    def name(self) -> str:
        return "mock-appearance-v0"

    async def plan(self, request: AppearanceEditRequest) -> AppearanceEditPlan:
        return self._router.build_plan(request)

    async def execute(
        self, request: AppearanceEditRequest, plan: AppearanceEditPlan
    ) -> AppearanceState:
        state = request.state.model_copy(deep=True)
        state.conversation_context.append({"role": "user", "content": request.prompt})

        for op in plan.operations:
            for prot in op.protected_regions:
                if all(p.region_id != prot.region_id for p in state.active_protections):
                    state.active_protections.append(prot)

            if op.op_type == EditOperationType.UPDATE_MORPH:
                morph_name = op.parameters.get("morph_name")
                delta = float(op.parameters.get("delta", 0.0))
                if morph_name and morph_name in state.morphs.targets:
                    current = state.morphs.targets[morph_name].value
                    state.morphs.set_value(morph_name, current + delta)

            elif op.op_type == EditOperationType.DEFORM_MESH:
                # Mirror nose bridge projection into morph if available during M0
                if "nose_bridge_height" in state.morphs.targets:
                    current = state.morphs.targets["nose_bridge_height"].value
                    delta = float(op.parameters.get("bridge_projection", 0.15))
                    state.morphs.set_value("nose_bridge_height", current + delta)

            elif op.op_type == EditOperationType.APPLY_MAKEUP:
                style = str(op.parameters.get("style", "makeup_overlay"))
                opacity = float(op.parameters.get("opacity", 0.5))
                state.skin.layers.append(
                    SkinLayer(
                        name=f"AI Makeup: {style}",
                        role=SkinLayerRole.MAKEUP,
                        uv_domain=SkinUVDomain.HEAD,
                        opacity=opacity,
                        metadata={"source": self.name, "op_id": op.op_id},
                    )
                )

            elif op.op_type == EditOperationType.HARMONIZE_COLOR:
                lab_delta = op.parameters.get("lab_delta", {})
                for k, v in lab_delta.items():
                    if k in state.skin.color_profile:
                        state.skin.color_profile[k] += float(v)

        state.conversation_context.append({"role": "assistant", "content": plan.explanation})
        return state
