"""Multi-turn LLM Intent Router for M6 Real AI Skin Creation Engine."""

from __future__ import annotations

from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field

from slskin_cloud.engine.providers import LLMProvider
from slskin_cloud.engine.router import IntentRouter
from slskin_core.assets import AppearanceState, EditDomain, EditOperation, EditOperationType
from slskin_core.creator import AIEditCategory, AIEditPlan, SelectionMask
from slskin_core.protocol import AppearanceEditRequest


class ConversationTurn(BaseModel):
    """Single user/assistant turn in a multi-turn appearance editing session."""

    turn_id: str = Field(default_factory=lambda: f"turn_{uuid4().hex[:8]}")
    user_prompt: str
    intent: str
    target_region: str
    operation: str
    strength: float
    preserve_features: list[str] = Field(default_factory=list)
    revision_id: str | None = None
    planner_mode: str = "rule_fallback"


class ConversationContext(BaseModel):
    """Persistent multi-turn context tracking preserved features and active targets."""

    session_id: str = Field(default_factory=lambda: f"ctx_{uuid4().hex[:8]}")
    turns: list[ConversationTurn] = Field(default_factory=list)
    accumulated_preserved_features: list[str] = Field(default_factory=list)
    last_target_region: str = ""
    last_operation: str = ""
    last_intent: str = ""
    last_strength: float = 0.65
    active_revision_id: str | None = None

    def append_turn(self, turn: ConversationTurn) -> None:
        self.turns.append(turn)
        for feat in turn.preserve_features:
            if feat not in self.accumulated_preserved_features:
                self.accumulated_preserved_features.append(feat)
        if turn.target_region:
            self.last_target_region = turn.target_region
        if turn.operation:
            self.last_operation = turn.operation
        if turn.intent:
            self.last_intent = turn.intent
        self.last_strength = turn.strength
        if turn.revision_id:
            self.active_revision_id = turn.revision_id


_SYSTEM_PROMPT = """You are SLSkin's AI Appearance Intent Router.
Convert the user's natural language skin/makeup/morph edit request into a strict JSON object:
{
  "intent": "skin_texture|eyebrows|eyelashes|makeup|pores_wrinkles|morph|skin_tone|multi_target",
  "target_region": "under_eye|forehead|eyebrows|eyelashes|cheeks|nose_bridge|chin|jaw|head",
  "operation": "inpaint_smooth|inpaint_detail|apply_makeup|adjust_tone|deform_morph|multi_edit",
  "prompt": "concise English image-edit instruction",
  "strength": 0.1..1.0,
  "preserve_features": ["pores", "facial_landmarks", "nose_ala", ...],
  "morph_targets": {"nose_bridge_height": 0.2, ...}
}
Never emit raw vertex coordinates. Respect prior turns and preserve_features."""


class LLMIntentRouter:
    """Multi-turn intent router supporting live LLMProvider or deterministic rule fallback."""

    def __init__(self, llm_provider: LLMProvider | None = None) -> None:
        self.llm_provider = llm_provider
        self._base_router = IntentRouter()

    async def route(
        self,
        prompt: str,
        state: AppearanceState,
        context: ConversationContext | None = None,
        *,
        selection_mask: SelectionMask | None = None,
        model_id: str = "gpt-image-1",
    ) -> tuple[AIEditPlan, ConversationContext]:
        ctx = context or ConversationContext()
        revision_id = f"rev_{uuid4().hex[:10]}"

        parsed: dict[str, Any] | None = None
        planner_mode = "rule_fallback"
        if (
            self.llm_provider is not None
            and not self.llm_provider.is_mock
            and self.llm_provider.has_credentials()
        ):
            messages = self._build_messages(prompt, ctx)
            parsed = await self.llm_provider.complete_json(messages)
            planner_mode = "llm"

        if parsed is None:
            parsed = self._rule_parse(prompt, ctx)

        # Merge accumulated preserved features so multi-turn protections are never lost
        merged_preserve: list[str] = list(ctx.accumulated_preserved_features)
        for feat in parsed.get("preserve_features", []):
            if feat not in merged_preserve:
                merged_preserve.append(str(feat))

        intent = str(parsed.get("intent", "skin_texture"))
        target_region = str(parsed.get("target_region", "head"))
        operation = str(parsed.get("operation", "inpaint_smooth"))
        strength = max(0.05, min(1.0, float(parsed.get("strength", 0.6))))
        refined_prompt = str(parsed.get("prompt", prompt))

        # Guardrail: LLM cannot bypass Mask Engine to overwrite the entire texture unmasked
        requires_mask = intent != "morph"
        effective_selection = selection_mask or (
            state.texture_doc.active_selection if state.texture_doc else None
        )

        req = AppearanceEditRequest(prompt=prompt, state=state)
        base_plan = self._base_router.build_ai_edit_plan(req)
        base_plan.intent = intent
        base_plan.target_region = target_region
        base_plan.operation = operation
        base_plan.prompt = refined_prompt
        base_plan.strength = strength
        base_plan.selection_mask = effective_selection
        base_plan.preserve_features = merged_preserve
        base_plan.model = model_id
        base_plan.model_id = model_id
        base_plan.revision_id = revision_id
        base_plan.source_revision = ctx.active_revision_id or state.revision_id
        base_plan.planner_mode = planner_mode
        base_plan.requires_selection_mask = requires_mask
        base_plan.edit_constraints["mask_bypass_forbidden"] = True
        base_plan.edit_constraints["preserve_features"] = merged_preserve

        morph_targets = parsed.get("morph_targets") or {}
        if morph_targets:
            base_plan.categories.append(AIEditCategory.MORPH)
            for m_name, m_delta in morph_targets.items():
                base_plan.operations.append(
                    EditOperation(
                        domain=EditDomain.MORPH_TARGET,
                        op_type=EditOperationType.UPDATE_MORPH,
                        target_regions=[target_region],
                        parameters={"morph_name": m_name, "delta": float(m_delta)},
                        prompt_clause=prompt,
                    )
                )

        ctx.append_turn(
            ConversationTurn(
                user_prompt=prompt,
                intent=intent,
                target_region=target_region,
                operation=operation,
                strength=strength,
                preserve_features=merged_preserve,
                revision_id=revision_id,
                planner_mode=planner_mode,
            )
        )
        return base_plan, ctx

    @staticmethod
    def _build_messages(prompt: str, ctx: ConversationContext) -> list[dict[str, str]]:
        history_summary = [
            {
                "user": t.user_prompt,
                "intent": t.intent,
                "target_region": t.target_region,
                "strength": t.strength,
                "preserve_features": t.preserve_features,
            }
            for t in ctx.turns[-6:]
        ]
        return [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Prior turns: {history_summary}\n"
                    f"Accumulated preserve_features: {ctx.accumulated_preserved_features}\n"
                    f"Current request: {prompt}"
                ),
            },
        ]

    @staticmethod
    def _rule_parse(prompt: str, ctx: ConversationContext) -> dict[str, Any]:
        lower = prompt.lower()
        preserve: list[str] = []
        if any(k in prompt for k in ("毛孔", "保留毛孔")) or "pore" in lower:
            preserve.append("pores")
        if any(k in prompt for k in ("五官", "保留五官")) or "landmark" in lower:
            preserve.append("facial_landmarks")
        if any(k in prompt for k in ("鼻翼", "不要改变鼻翼")) or "nostril" in lower:
            preserve.append("nose_ala")

        # Multi-turn follow-up detection (e.g. "再减少一点，但保留毛孔")
        is_followup = any(k in prompt for k in ("再", "更", "一点", "继续", "more", "slightly"))

        morph_targets: dict[str, float] = {}
        if any(k in prompt for k in ("鼻梁", "nose bridge")):
            morph_targets["nose_bridge_height"] = 0.2
        if any(k in prompt for k in ("下巴", "下颌", "chin", "jaw")):
            is_slim = any(k in prompt for k in ("瘦", "窄", "slim"))
            morph_targets["jaw_width"] = -0.15 if is_slim else 0.15
        if any(k in prompt for k in ("颧骨", "cheekbone")):
            morph_targets["cheekbone_prominence"] = 0.18

        has_skin = any(
            k in prompt
            for k in ("细纹", "皱纹", "毛孔", "肤色", "雀斑", "妆", "眉", "睫毛", "暖")
        ) or any(
            k in lower
            for k in ("wrinkle", "pore", "skin tone", "warm", "eyebrow", "eyelash", "makeup")
        )

        if morph_targets and has_skin:
            return {
                "intent": "multi_target",
                "target_region": "head",
                "operation": "multi_edit",
                "prompt": f"Multi-target appearance edit: {prompt}",
                "strength": 0.65,
                "preserve_features": preserve,
                "morph_targets": morph_targets,
            }
        if morph_targets:
            region = "nose_bridge" if "nose_bridge_height" in morph_targets else (
                "cheekbones" if "cheekbone_prominence" in morph_targets else "chin"
            )
            return {
                "intent": "morph",
                "target_region": region,
                "operation": "deform_morph",
                "prompt": prompt,
                "strength": 0.5,
                "preserve_features": preserve,
                "morph_targets": morph_targets,
            }

        if any(k in prompt for k in ("眉", "eyebrow")):
            return {
                "intent": "eyebrows",
                "target_region": "eyebrows",
                "operation": "inpaint_detail",
                "prompt": f"Refine natural eyebrow hair detail: {prompt}",
                "strength": 0.6,
                "preserve_features": preserve,
            }
        if any(k in prompt for k in ("睫毛", "eyelash")):
            return {
                "intent": "eyelashes",
                "target_region": "eyelashes",
                "operation": "inpaint_detail",
                "prompt": f"Refine upper and lower eyelashes: {prompt}",
                "strength": 0.6,
                "preserve_features": preserve,
            }
        if any(k in prompt for k in ("雀斑", "妆", "口红", "眼影")) or any(
            k in lower for k in ("freckle", "makeup", "lipstick", "eyeshadow")
        ):
            return {
                "intent": "makeup",
                "target_region": "cheeks",
                "operation": "apply_makeup",
                "prompt": f"Apply subtle cosmetic layer: {prompt}",
                "strength": 0.55,
                "preserve_features": preserve,
            }
        if any(k in prompt for k in ("肤色", "暖", "冷", "提亮")) or any(
            k in lower for k in ("skin tone", "warm", "cool", "brighten")
        ):
            return {
                "intent": "skin_tone",
                "target_region": "head",
                "operation": "adjust_tone",
                "prompt": f"Adjust skin tone naturally: {prompt}",
                "strength": 0.45,
                "preserve_features": preserve,
            }
        if any(k in prompt for k in ("眼下", "细纹", "皱纹", "毛孔")) or any(
            k in lower for k in ("under eye", "wrinkle", "fine line", "pore")
        ):
            region = "under_eye" if any(k in prompt for k in ("眼下", "under eye")) else "head"
            return {
                "intent": "pores_wrinkles",
                "target_region": region,
                "operation": "inpaint_smooth",
                "prompt": f"Smooth fine lines while preserving natural skin grain: {prompt}",
                "strength": 0.55,
                "preserve_features": preserve,
            }

        if is_followup and ctx.last_target_region:
            new_strength = min(0.95, round(ctx.last_strength + 0.15, 2))
            return {
                "intent": ctx.last_intent or "skin_texture",
                "target_region": ctx.last_target_region,
                "operation": ctx.last_operation or "inpaint_smooth",
                "prompt": f"Refine previous {ctx.last_target_region} edit: {prompt}",
                "strength": new_strength,
                "preserve_features": preserve,
            }

        return {
            "intent": "skin_texture",
            "target_region": "head",
            "operation": "inpaint_smooth",
            "prompt": prompt,
            "strength": 0.6,
            "preserve_features": preserve,
        }
