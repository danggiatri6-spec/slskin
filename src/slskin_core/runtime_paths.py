"""Runtime path resolution, portable/install mode, and log sanitization for Windows RC."""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

_SECRET_PATTERN = re.compile(r"(sk-[A-Za-z0-9_-]{8,}|Bearer\s+[A-Za-z0-9._-]+)")


def is_frozen() -> bool:
    """Return True when running inside a PyInstaller frozen bundle."""
    return bool(getattr(sys, "frozen", False))


def get_install_dir() -> Path:
    """Return the application install directory (never writes user data here in install mode)."""
    if is_frozen():
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[2]


def get_resource_root() -> Path:
    """Return bundled resource root (`sys._MEIPASS` when frozen, repo root in dev)."""
    if is_frozen() and hasattr(sys, "_MEIPASS"):
        return Path(str(getattr(sys, "_MEIPASS")))
    return Path(__file__).resolve().parents[2]


def is_portable_mode() -> bool:
    """True if SLSKIN_PORTABLE=1 or `portable.flag` sits beside the executable."""
    if os.environ.get("SLSKIN_PORTABLE", "").strip() == "1":
        return True
    return (get_install_dir() / "portable.flag").exists()


def get_user_data_dir() -> Path:
    """Return separated user data directory (AppData/Local in install mode, or portable)."""
    override = os.environ.get("SLSKIN_DATA_DIR", "").strip()
    if override:
        path = Path(override)
    elif is_portable_mode():
        path = get_install_dir() / "user_data"
    else:
        local_app = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        path = Path(local_app) / "SLSkin" / "data"
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_user_config_dir() -> Path:
    """Return separated user config directory (AppData/Roaming in install mode, or portable)."""
    override = os.environ.get("SLSKIN_CONFIG_DIR", "").strip()
    if override:
        path = Path(override)
    elif is_portable_mode():
        path = get_install_dir() / "user_config"
    else:
        roaming_app = os.environ.get("APPDATA") or str(Path.home() / "AppData" / "Roaming")
        path = Path(roaming_app) / "SLSkin" / "config"
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_user_log_dir() -> Path:
    """Return user log directory."""
    path = get_user_data_dir() / "logs"
    path.mkdir(parents=True, exist_ok=True)
    return path


def sanitize_log_message(message: str) -> str:
    """Redact API keys or Bearer tokens before writing logs or diagnostics."""
    return _SECRET_PATTERN.sub("[REDACTED_CREDENTIAL]", message)
