"""Rule-assisted / LLM-pluggable intent router for the AI Appearance Engine.

Strictly separates edits into:
- skin_texture (local inpainting, wrinkle smoothing, blemish removal, color harmonization)
- mesh_geometry (3D regional deformation with explicit protection masks)
- morph_target (parametric slider updates)
- makeup (non-destructive overlay layers like freckles or lipstick)
- global_appearance (coordinated multi-domain edits preserving real skin texture)
"""

from __future__ import annotations

from slskin_core.assets import (
    EditDomain,
    EditOperation,
    EditOperationType,
    ProtectionRegion,
    SkinUVDomain,
)
from slskin_core.creator import AIEditCategory, AIEditPlan, SelectionMask
from slskin_core.protocol import AppearanceEditPlan, AppearanceEditRequest


class IntentRouter:
    """Translates natural-language appearance requests into structured EditOperations."""

    def build_plan(self, request: AppearanceEditRequest) -> AppearanceEditPlan:
        prompt = request.prompt.strip()
        lower = prompt.lower()
        ops: list[EditOperation] = []
        requires_gpu = False

        # 1. Mesh geometry / Morph with protection (e.g. "鼻梁更加立体，但不要改变鼻翼", "鼻梁高度")
        if any(k in prompt for k in ("鼻梁", "立体", "鼻翼", "高度")) or "nose bridge" in lower:
            protected = list(request.explicit_protections)
            if "鼻翼" in prompt or "nostril" in lower or "不要改变鼻翼" in prompt:
                protected.append(
                    ProtectionRegion(
                        region_id="nose_ala",
                        name="Nose Wings / Ala",
                        domain=SkinUVDomain.HEAD,
                    )
                )
            if "高度" in prompt or "height" in lower:
                ops.append(
                    EditOperation(
                        domain=EditDomain.MORPH_TARGET,
                        op_type=EditOperationType.UPDATE_MORPH,
                        target_regions=["nose_bridge"],
                        protected_regions=protected,
                        parameters={"morph_name": "nose_bridge_height", "delta": 0.2},
                        prompt_clause=prompt,
                    )
                )
            else:
                ops.append(
                    EditOperation(
                        domain=EditDomain.MESH_GEOMETRY,
                        op_type=EditOperationType.DEFORM_MESH,
                        target_regions=["nose_bridge"],
                        protected_regions=protected,
                        parameters={"bridge_projection": 0.25},
                        prompt_clause=prompt,
                    )
                )

        # 2. Morph target edits (e.g. "修改嘴唇厚度", "下颌")
        if any(k in prompt for k in ("嘴唇", "唇厚", "下颌", "下巴", "lip", "jaw")):
            target_morph = (
                "lip_thickness" if any(k in prompt for k in ("嘴唇", "唇", "lip")) else "jaw_width"
            )
            delta = -0.15 if any(k in prompt for k in ("薄", "窄", "slim", "thin")) else 0.2
            ops.append(
                EditOperation(
                    domain=EditDomain.MORPH_TARGET,
                    op_type=EditOperationType.UPDATE_MORPH,
                    target_regions=["lips" if target_morph == "lip_thickness" else "jaw"],
                    protected_regions=list(request.explicit_protections),
                    parameters={"morph_name": target_morph, "delta": delta},
                    prompt_clause=prompt,
                )
            )

        # 3. Makeup edits (e.g. "增加自然雀斑")
        if any(k in prompt for k in ("雀斑", "妆", "freckle", "makeup")):
            ops.append(
                EditOperation(
                    domain=EditDomain.MAKEUP,
                    op_type=EditOperationType.APPLY_MAKEUP,
                    target_regions=["cheeks", "nose_bridge"],
                    protected_regions=list(request.explicit_protections),
                    parameters={"style": "natural_freckles", "opacity": 0.45},
                    prompt_clause=prompt,
                )
            )
            requires_gpu = True

        # 4. Skin color harmonization (e.g. "保留五官，只改变肤色", "身体与脸部肤色一致")
        if any(k in prompt for k in ("肤色", "skin tone", "一致")):
            protected = list(request.explicit_protections)
            if "保留五官" in prompt or "preserve" in lower:
                protected.append(
                    ProtectionRegion(
                        region_id="facial_landmarks",
                        name="Facial Landmarks (Eyes/Nose/Lips)",
                        domain=SkinUVDomain.HEAD,
                    )
                )
            domains = ["head", "upper_body", "lower_body"] if "身体" in prompt else ["head"]
            ops.append(
                EditOperation(
                    domain=EditDomain.SKIN_TEXTURE,
                    op_type=EditOperationType.HARMONIZE_COLOR,
                    target_regions=domains,
                    protected_regions=protected,
                    parameters={
                        "match_head_to_body": "身体" in prompt,
                        "lab_delta": {"lab_l": 3.0},
                    },
                    prompt_clause=prompt,
                )
            )

        # 5. Skin texture local edits (e.g. "减少眼下细纹，但保留原有眼睛形状和肤色", "去掉斑点")
        if any(
            k in prompt
            for k in ("斑点", "皱纹", "细纹", "眼下", "细腻", "blemish", "wrinkle", "smooth")
        ):
            protected = list(request.explicit_protections)
            protected.append(
                ProtectionRegion(
                    region_id="eyes_lips_contour",
                    name="Eye & Lip Contours",
                    domain=SkinUVDomain.HEAD,
                )
            )
            if "眼睛形状" in prompt or "eye_shape" in lower:
                protected.append(
                    ProtectionRegion(
                        region_id="facial_landmarks",
                        name="Eye Shape & Landmarks",
                        domain=SkinUVDomain.HEAD,
                    )
                )
            target_regions = (
                ["eye_area", "left_eye_area", "right_eye_area"]
                if any(k in prompt for k in ("眼", "eye"))
                else ["face_skin"]
            )
            op_name = (
                "wrinkle_reduction"
                if any(k in prompt for k in ("细纹", "皱纹", "wrinkle"))
                else "skin_refinement"
            )
            preserve = ["pores"]
            if "眼睛形状" in prompt or "eye_shape" in lower:
                preserve.append("eye_shape")
            if "肤色" in prompt or "skin_tone" in lower:
                preserve.append("skin_tone")
            ops.append(
                EditOperation(
                    domain=EditDomain.SKIN_TEXTURE,
                    op_type=EditOperationType.INPAINT_TEXTURE,
                    target_regions=target_regions,
                    protected_regions=protected,
                    parameters={
                        "operation": op_name,
                        "preserve": preserve,
                        "preserve_pores": True,
                        "strength": 0.4,
                    },
                    prompt_clause=prompt,
                )
            )
            requires_gpu = True

        # 6. Global appearance fallback (e.g. "整体外观更加年轻")
        if not ops or any(k in prompt for k in ("整体", "年轻", "younger", "overall")):
            if not any(op.domain == EditDomain.GLOBAL_APPEARANCE for op in ops):
                ops.append(
                    EditOperation(
                        domain=EditDomain.GLOBAL_APPEARANCE,
                        op_type=EditOperationType.COMPOSITE_APPEARANCE,
                        target_regions=["face_skin", "soft_tissue"],
                        protected_regions=list(request.explicit_protections),
                        parameters={"preserve_real_skin_texture": True, "rejuvenate_level": 0.3},
                        prompt_clause=prompt,
                    )
                )

        return AppearanceEditPlan(
            prompt=prompt,
            operations=ops,
            requires_cloud_gpu=requires_gpu,
            explanation=f"Routed prompt into {len(ops)} structured operation(s).",
        )

    def build_ai_edit_plan(
        self,
        request: AppearanceEditRequest,
        selection_mask: SelectionMask | None = None,
    ) -> AIEditPlan:
        """Build an extended M1 AIEditPlan distinguishing all 6 AI edit categories."""
        base_plan = self.build_plan(request)
        lower = request.prompt.lower()
        categories: list[AIEditCategory] = []

        domain_to_cat = {
            EditDomain.SKIN_TEXTURE: AIEditCategory.SKIN_TEXTURE,
            EditDomain.MAKEUP: AIEditCategory.MAKEUP,
            EditDomain.MESH_GEOMETRY: AIEditCategory.MESH_GEOMETRY,
            EditDomain.MORPH_TARGET: AIEditCategory.MORPH,
            EditDomain.GLOBAL_APPEARANCE: AIEditCategory.COMBINED_APPEARANCE,
        }
        for op in base_plan.operations:
            cat = domain_to_cat.get(op.domain)
            if cat and cat not in categories:
                categories.append(cat)

        if any(k in request.prompt for k in ("质感", "光泽", "粗糙", "材质")) or any(
            k in lower for k in ("material", "roughness", "specular", "matte")
        ):
            if AIEditCategory.MATERIAL not in categories:
                categories.append(AIEditCategory.MATERIAL)

        if len(categories) > 1 and AIEditCategory.COMBINED_APPEARANCE not in categories:
            categories.append(AIEditCategory.COMBINED_APPEARANCE)

        protections: list[ProtectionRegion] = list(request.explicit_protections)
        target_regions: list[str] = []
        for op in base_plan.operations:
            for region in op.target_regions:
                if region not in target_regions:
                    target_regions.append(region)
            for prot in op.protected_regions:
                if all(p.region_id != prot.region_id for p in protections):
                    protections.append(prot)

        preserve_list: list[str] = []
        for op in base_plan.operations:
            for item in op.parameters.get("preserve", []):
                if item not in preserve_list:
                    preserve_list.append(item)

        return AIEditPlan(
            categories=categories or [AIEditCategory.COMBINED_APPEARANCE],
            selection_mask=selection_mask,
            protection_mask=protections,
            target_uv_regions=target_regions,
            original_prompt=request.prompt,
            edit_constraints={
                "preserve_protected_regions": True,
                "preserve": preserve_list,
                "requires_cloud_gpu": base_plan.requires_cloud_gpu,
                "plan_only_m1": True,
            },
            preview_result={
                "status": "plan_only",
                "is_mock_preview": True,
                "summary": base_plan.explanation,
            },
            source_revision=request.state.revision_id,
            operations=base_plan.operations,
            explanation=base_plan.explanation,
        )
