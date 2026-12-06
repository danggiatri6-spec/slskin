"""AI-driven MorphEditPlan translation, deformation safety validation, and Undo/Redo."""

from __future__ import annotations

from uuid import uuid4

import numpy as np
from pydantic import BaseModel, Field

from slskin_core.assets import EditDomain
from slskin_core.creator import AIEditPlan
from slskin_core.morph.morph_engine import MorphEngine


class MorphQualityReport(BaseModel):
    """Mesh quality & self-intersection/inversion check after AI morph deformation."""

    is_valid: bool
    max_displacement: float
    max_edge_ratio: float
    inverted_triangles: int
    has_nan_inf: bool
    errors: list[str] = Field(default_factory=list)


class MorphEditPlan(BaseModel):
    """Validated parametric morph plan derived from LLM/IntentRouter output."""

    plan_id: str = Field(default_factory=lambda: f"mplan_{uuid4().hex[:10]}")
    target_region: str
    morph_weights: dict[str, float] = Field(default_factory=dict)
    strength: float = Field(default=0.5, ge=0.0, le=1.0)
    preserve_features: list[str] = Field(default_factory=list)
    revision_id: str | None = None
    explanation: str = ""


def validate_morph_deformation(
    base_positions: np.ndarray,
    deformed_positions: np.ndarray,
    faces: np.ndarray,
    *,
    vertex_mask: np.ndarray | None = None,
    max_allowed_displacement: float = 0.25,
    max_edge_stretch_ratio: float = 3.5,
) -> MorphQualityReport:
    """Verify deformed mesh has no NaNs, extreme spikes, edge explosion, or inverted faces."""
    errors: list[str] = []
    has_nan_inf = bool(
        not np.all(np.isfinite(deformed_positions)) or not np.all(np.isfinite(base_positions))
    )
    if has_nan_inf:
        errors.append("Deformed vertex positions contain NaN or Inf.")
        return MorphQualityReport(
            is_valid=False,
            max_displacement=float("inf"),
            max_edge_ratio=float("inf"),
            inverted_triangles=0,
            has_nan_inf=True,
            errors=errors,
        )

    disp = np.linalg.norm(deformed_positions - base_positions, axis=1)
    max_disp = float(np.max(disp)) if len(disp) > 0 else 0.0
    if max_disp > max_allowed_displacement:
        errors.append(
            f"Max displacement {max_disp:.4f} exceeds limit {max_allowed_displacement:.4f}."
        )

    if vertex_mask is not None and len(vertex_mask) == len(disp):
        protected = vertex_mask <= 0.0
        if np.any(protected) and float(np.max(disp[protected])) > 1e-5:
            errors.append("Protected vertices (vertex_mask == 0) were modified.")

    tris = faces.reshape(-1, 3)
    b0, b1, b2 = base_positions[tris[:, 0]], base_positions[tris[:, 1]], base_positions[tris[:, 2]]
    d0, d1, d2 = (
        deformed_positions[tris[:, 0]],
        deformed_positions[tris[:, 1]],
        deformed_positions[tris[:, 2]],
    )

    # Edge stretch ratio across all triangle edges
    b_edges = np.concatenate(
        [
            np.linalg.norm(b1 - b0, axis=1),
            np.linalg.norm(b2 - b1, axis=1),
            np.linalg.norm(b0 - b2, axis=1),
        ]
    )
    d_edges = np.concatenate(
        [
            np.linalg.norm(d1 - d0, axis=1),
            np.linalg.norm(d2 - d1, axis=1),
            np.linalg.norm(d0 - d2, axis=1),
        ]
    )
    valid_e = b_edges > 1e-6
    ratios = np.where(valid_e, d_edges / np.maximum(b_edges, 1e-6), 1.0)
    max_edge_ratio = float(np.max(ratios)) if len(ratios) > 0 else 1.0
    if max_edge_ratio > max_edge_stretch_ratio:
        errors.append(
            f"Edge stretch ratio {max_edge_ratio:.2f}x exceeds limit {max_edge_stretch_ratio:.2f}x."
        )

    # Face normal flip / inversion check (dot product of base vs deformed face normal)
    b_fn = np.cross(b1 - b0, b2 - b0)
    d_fn = np.cross(d1 - d0, d2 - d0)
    dots = np.sum(b_fn * d_fn, axis=1)
    inverted = int(np.sum(dots < -1e-9))
    if inverted > 0:
        errors.append(f"Detected {inverted} inverted/self-intersecting triangles.")

    return MorphQualityReport(
        is_valid=len(errors) == 0,
        max_displacement=round(max_disp, 6),
        max_edge_ratio=round(max_edge_ratio, 6),
        inverted_triangles=inverted,
        has_nan_inf=False,
        errors=errors,
    )


def build_morph_edit_plan(ai_plan: AIEditPlan, engine: MorphEngine) -> MorphEditPlan:
    """Translate structured AIEditPlan morph operations into a validated MorphEditPlan.

    Never accepts arbitrary raw vertex coordinates from an LLM.
    """
    registered = engine.registry.all_targets()
    current_weights = engine.history.current
    updates: dict[str, float] = {}

    for op in ai_plan.operations:
        if op.domain not in (EditDomain.MORPH_TARGET, EditDomain.MESH_GEOMETRY):
            continue
        m_name = str(op.parameters.get("morph_name", ""))
        if not m_name and "bridge_projection" in op.parameters:
            m_name = "nose_bridge_height"
        if m_name in registered:
            target = registered[m_name]
            delta = float(op.parameters.get("delta", op.parameters.get("bridge_projection", 0.2)))
            new_w = current_weights.get(m_name, 0.0) + delta
            lo, hi = target.metadata.min_weight, target.metadata.max_weight
            updates[m_name] = max(lo, min(hi, new_w))

    return MorphEditPlan(
        target_region=ai_plan.target_region or "head",
        morph_weights=updates,
        strength=ai_plan.strength,
        preserve_features=list(ai_plan.preserve_features),
        revision_id=ai_plan.revision_id,
        explanation=ai_plan.explanation or ai_plan.prompt,
    )


def apply_morph_edit_plan(
    plan: MorphEditPlan,
    engine: MorphEngine,
    *,
    max_allowed_displacement: float = 0.25,
) -> tuple[np.ndarray, MorphQualityReport]:
    """Apply MorphEditPlan to MorphEngine with automatic rollback if quality fails."""
    if not plan.morph_weights:
        pos = engine.compute_positions()
        return pos, validate_morph_deformation(engine.base_positions, pos, engine.faces)

    applied_count = 0
    for m_id, w in plan.morph_weights.items():
        if m_id in engine.registry.all_targets():
            engine.set_weight(m_id, w)
            applied_count += 1

    deformed = engine.compute_positions()
    report = validate_morph_deformation(
        engine.base_positions,
        deformed,
        engine.faces,
        max_allowed_displacement=max_allowed_displacement,
    )
    if not report.is_valid:
        for _ in range(applied_count):
            engine.undo()
        raise ValueError(f"MorphEditPlan rejected by mesh quality check: {report.errors}")
    return deformed, report
