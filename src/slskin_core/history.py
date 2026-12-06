"""Versioned edit history DAG supporting undo, redo, branching, and A/B comparison."""

from __future__ import annotations

from datetime import UTC, datetime
from uuid import uuid4

from pydantic import BaseModel, Field

from slskin_core.assets import AppearanceState, EditOperation


class RevisionNode(BaseModel):
    """Immutable snapshot node in the appearance edit history."""

    revision_id: str = Field(default_factory=lambda: f"rev_{uuid4().hex[:10]}")
    parent_id: str | None = None
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    source: str = Field(default="local", description="local | cloud_ai")
    summary: str = ""
    prompt: str | None = None
    operations: list[EditOperation] = Field(default_factory=list)
    state: AppearanceState


class HistoryDAG:
    """Manages multi-turn revisions, undo/redo stacks, and A/B before-after lookups."""

    def __init__(self, initial_state: AppearanceState) -> None:
        root = RevisionNode(
            revision_id=initial_state.revision_id,
            parent_id=None,
            source="local",
            summary="Initial project state",
            state=initial_state.model_copy(deep=True),
        )
        self._nodes: dict[str, RevisionNode] = {root.revision_id: root}
        self._current_id: str = root.revision_id
        self._redo_stack: list[str] = []

    @property
    def current_node(self) -> RevisionNode:
        return self._nodes[self._current_id]

    @property
    def current_state(self) -> AppearanceState:
        return self.current_node.state

    @property
    def can_undo(self) -> bool:
        return self.current_node.parent_id is not None

    @property
    def can_redo(self) -> bool:
        return len(self._redo_stack) > 0

    def commit(
        self,
        new_state: AppearanceState,
        summary: str,
        operations: list[EditOperation] | None = None,
        source: str = "local",
        prompt: str | None = None,
    ) -> RevisionNode:
        """Record a new revision branching from the current node."""
        rev_id = f"rev_{uuid4().hex[:10]}"
        copied_state = new_state.model_copy(deep=True)
        copied_state.revision_id = rev_id
        node = RevisionNode(
            revision_id=rev_id,
            parent_id=self._current_id,
            source=source,
            summary=summary,
            prompt=prompt,
            operations=list(operations or []),
            state=copied_state,
        )
        self._nodes[rev_id] = node
        self._current_id = rev_id
        self._redo_stack.clear()
        return node

    def undo(self) -> RevisionNode:
        """Step back to the parent revision."""
        parent_id = self.current_node.parent_id
        if parent_id is None:
            raise ValueError("Already at root revision; cannot undo.")
        self._redo_stack.append(self._current_id)
        self._current_id = parent_id
        return self.current_node

    def redo(self) -> RevisionNode:
        """Re-apply the most recently undone revision."""
        if not self._redo_stack:
            raise ValueError("No revision to redo.")
        next_id = self._redo_stack.pop()
        self._current_id = next_id
        return self.current_node

    def get_comparison_pair(
        self, baseline_revision_id: str | None = None
    ) -> tuple[RevisionNode, RevisionNode]:
        """Return (before, after) nodes for A/B viewport comparison."""
        after = self.current_node
        if baseline_revision_id is not None:
            if baseline_revision_id not in self._nodes:
                raise KeyError(f"Unknown revision_id: {baseline_revision_id}")
            return self._nodes[baseline_revision_id], after
        before_id = after.parent_id or after.revision_id
        return self._nodes[before_id], after

    def list_revisions(self) -> list[RevisionNode]:
        """Return all recorded revisions in creation order."""
        return list(self._nodes.values())
