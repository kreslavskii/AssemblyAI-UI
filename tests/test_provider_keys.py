"""Provider keys are optional at startup and required only on use."""

from __future__ import annotations

import pytest

from src import config


def test_settings_load_without_provider_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "load_config_env_files", lambda: None)
    monkeypatch.setattr(config, "ensure_env_file", lambda: config.Path("missing.env"))
    monkeypatch.delenv("ASSEMBLYAI_API_KEY", raising=False)
    monkeypatch.delenv("DEEPGRAM_API_KEY", raising=False)
    monkeypatch.delenv("deepgram_API_KEY", raising=False)
    monkeypatch.setattr(
        config,
        "Settings",
        lambda: type(
            "EmptySettings",
            (),
            {"assemblyai_api_key": "", "deepgram_api_key": ""},
        )(),
    )
    config.get_settings.cache_clear()
    settings = config.get_settings()
    assert settings.assemblyai_api_key == ""
    assert settings.deepgram_api_key == ""


def test_selected_provider_requires_its_own_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        config,
        "get_settings",
        lambda: config.Settings(
            assemblyai_api_key="assembly-key",
            deepgram_api_key="",
        ),
    )
    assert config.require_provider_api_key("assemblyai") == "assembly-key"
    with pytest.raises(config.ConfigurationError, match="DEEPGRAM_API_KEY"):
        config.require_provider_api_key("deepgram")
