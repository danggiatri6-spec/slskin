"""Undo/Redo history stack for vertex Morph weights."""

from __future__ import annotations


class MorphHistory:
    def __init__(self, initial_weights: dict[str, float] | None = None) -> None:
        self._undo: list[dict[str, float]] = []
        self._redo: list[dict[str, float]] = []
        self._current: dict[str, float] = dict(initial_weights or {})

    @property
    def current(self) -> dict[str, float]:
        return dict(self._current)

    @property
    def can_undo(self) -> bool:
        return len(self._undo) > 0

    @property
    def can_redo(self) -> bool:
        return len(self._redo) > 0

    def push(self, new_weights: dict[str, float]) -> None:
        self._undo.append(dict(self._current))
        self._current = dict(new_weights)
        self._redo.clear()

    def undo(self) -> dict[str, float]:
        if not self._undo:
            raise ValueError("Cannot undo morph; at initial state.")
        self._redo.append(dict(self._current))
        self._current = self._undo.pop()
        return dict(self._current)

    def redo(self) -> dict[str, float]:
        if not self._redo:
            raise ValueError("Cannot redo morph.")
        self._undo.append(dict(self._current))
        self._current = self._redo.pop()
        return dict(self._current)
