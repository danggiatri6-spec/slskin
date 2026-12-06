"""Skin weight processor checking zero-weights, unknown joints, and 4-bone limits."""

from __future__ import annotations

from pydantic import BaseModel, Field

from slskin_core.bento.weight_normalizer import normalize_vertex_weights
from slskin_core.mesh.skeleton import SkeletonHierarchy
from slskin_core.mesh.skin_weights import SkinWeightTable, VertexWeightEntry


class WeightProcessingReport(BaseModel):
    vertex_count: int
    zero_weight_vertices: int = 0
    truncated_vertices: int = 0
    unknown_joints: list[str] = Field(default_factory=list)
    is_valid: bool = True


def process_skin_weights(
    table: SkinWeightTable,
    skeleton: SkeletonHierarchy,
    *,
    zero_weight_policy: str = "error",  # "error" | "assign_root"
) -> tuple[SkinWeightTable, WeightProcessingReport]:
    """Validate and normalize all vertex weights to <= 4 influences summing to 1.0."""
    valid_joints = set(skeleton.joint_names())
    root_joint = skeleton.joints[0].name if skeleton.joints else None
    fallback = root_joint if zero_weight_policy == "assign_root" else None

    out_entries: list[VertexWeightEntry] = []
    zero_count = 0
    truncated_count = 0
    unknown_found: set[str] = set()

    for entry in table.entries:
        for j in entry.joint_names:
            if j not in valid_joints:
                unknown_found.add(j)
        if len(entry.joint_names) > 4:
            truncated_count += 1
        if not any(w > 1e-7 for w in entry.weights):
            zero_count += 1
        norm = normalize_vertex_weights(entry, max_influences=4, fallback_joint=fallback)
        out_entries.append(norm)

    if len(out_entries) < table.vertex_count and zero_weight_policy == "assign_root" and fallback:
        missing = table.vertex_count - len(out_entries)
        zero_count += missing
        for _ in range(missing):
            out_entries.append(VertexWeightEntry(joint_names=[fallback], weights=[1.0]))

    if zero_weight_policy == "error" and zero_count > 0:
        is_valid = False
    else:
        is_valid = len(unknown_found) == 0

    new_table = SkinWeightTable(
        vertex_count=len(out_entries),
        entries=out_entries,
        bind_shape_matrix=list(table.bind_shape_matrix),
    )
    return new_table, WeightProcessingReport(
        vertex_count=len(out_entries),
        zero_weight_vertices=zero_count,
        truncated_vertices=truncated_count,
        unknown_joints=sorted(unknown_found),
        is_valid=is_valid,
    )
