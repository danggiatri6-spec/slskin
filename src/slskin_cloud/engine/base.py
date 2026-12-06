"""Abstract base interface for pluggable cloud AI appearance backends."""

from __future__ import annotations

from abc import ABC, abstractmethod

from slskin_core.assets import AppearanceState
from slskin_core.protocol import AppearanceEditPlan, AppearanceEditRequest


class AppearanceBackend(ABC):
    """Pluggable AI model backend (e.g. Mock, Diffusion/Inpainting, VLM+3DGS)."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique identifier for this backend."""

    @abstractmethod
    async def plan(self, request: AppearanceEditRequest) -> AppearanceEditPlan:
        """Parse natural language + context into structured EditOperations."""

    @abstractmethod
    async def execute(
        self, request: AppearanceEditRequest, plan: AppearanceEditPlan
    ) -> AppearanceState:
        """Execute the planned operations and return an updated AppearanceState."""
