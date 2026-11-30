"""Writable application paths for source runs and the portable executable."""

import sys
from pathlib import Path

FROZEN = getattr(sys, "frozen", False)
APP_DIR = (
    Path(sys.executable).resolve().parent
    if FROZEN
    else Path(__file__).resolve().parent.parent
)
WORKSPACE_DIR = APP_DIR / "workspace" if FROZEN else APP_DIR / "NiceGUI" / "workspace"
LEGACY_SESSIONS_DIR = (
    APP_DIR / "legacy_sessions" if FROZEN else APP_DIR / "workspace" / "sessions"
)
