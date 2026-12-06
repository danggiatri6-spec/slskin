"""Per-vertex skin weight normalization (max 4 influences, sum == 1.0)."""

from __future__ import annotations

from slskin_core.mesh.skin_weights import VertexWeightEntry


def normalize_vertex_weights(
    entry: VertexWeightEntry,
    *,
    max_influences: int = 4,
    fallback_joint: str | None = None,
) -> VertexWeightEntry:
    """Keep top `max_influences` positive weights and normalize so sum == 1.0."""
    pairs = [
        (j, float(w)) for j, w in zip(entry.joint_names, entry.weights, strict=False) if w > 1e-7
    ]
    if not pairs:
        if fallback_joint is not None:
            return VertexWeightEntry(joint_names=[fallback_joint], weights=[1.0])
        return VertexWeightEntry()

    # Merge duplicate joint influences on same vertex
    merged: dict[str, float] = {}
    for j, w in pairs:
        merged[j] = merged.get(j, 0.0) + w

    sorted_pairs = sorted(merged.items(), key=lambda kv: kv[1], reverse=True)[:max_influences]
    total = sum(w for _, w in sorted_pairs)
    if total <= 1e-8:
        return VertexWeightEntry()

    norm_joints = [j for j, _ in sorted_pairs]
    norm_weights = [round(w / total, 6) for _, w in sorted_pairs]
    # Exact sum correction on largest weight
    diff = 1.0 - sum(norm_weights)
    norm_weights[0] = round(norm_weights[0] + diff, 6)
    return VertexWeightEntry(joint_names=norm_joints, weights=norm_weights)
