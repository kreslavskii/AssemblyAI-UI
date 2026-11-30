"""Portable data must be writable and independent of the unpacked code path."""

import runpy
import sys
from pathlib import Path

from NiceGUI import app, paths


def test_source_run_keeps_existing_sessions() -> None:
    root = Path(paths.__file__).resolve().parent.parent
    assert paths.WORKSPACE_DIR == root / "NiceGUI" / "workspace"
    assert paths.LEGACY_SESSIONS_DIR == root / "workspace" / "sessions"


def test_frozen_run_stores_data_beside_executable(monkeypatch, tmp_path) -> None:
    executable = tmp_path / "Portable с пробелами" / "AssemblyAI.exe"
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(executable))
    values = runpy.run_path(paths.__file__)
    assert values["WORKSPACE_DIR"] == executable.parent / "workspace"
    assert values["LEGACY_SESSIONS_DIR"] == executable.parent / "legacy_sessions"


def test_frozen_fingerprint_uses_executable(monkeypatch, tmp_path) -> None:
    executable = tmp_path / "AssemblyAI.exe"
    monkeypatch.setattr(app, "FROZEN", True)
    monkeypatch.setattr(sys, "executable", str(executable))
    assert app._source_files() == [executable]
