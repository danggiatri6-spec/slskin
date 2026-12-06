"""Pluggable AI Appearance Engine backends and intent routing."""

from slskin_cloud.engine.base import AppearanceBackend
from slskin_cloud.engine.mock_backend import MockAppearanceBackend
from slskin_cloud.engine.router import IntentRouter

__all__ = ["AppearanceBackend", "IntentRouter", "MockAppearanceBackend"]
