"""Application configuration loaded from environment variables."""

__all__ = (
    "ApiKeyState",
    "ConfigurationError",
    "Settings",
    "ensure_env_file",
    "get_api_key_state",
    "get_settings",
    "load_config_env_files",
    "require_provider_api_key",
    "save_api_keys",
)

import os
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv, set_key
from pydantic_settings import BaseSettings, SettingsConfigDict

_APP_CONFIG_DIR_NAME = "AssemblyAI"
_PLACEHOLDER_API_KEYS = {
    "your_api_key_here",
    "your_key_here",
    "paste_your_assemblyai_key_here",
}


class ConfigurationError(RuntimeError):
    """User-fixable configuration problem."""


@dataclass(frozen=True)
class ApiKeyState:
    """Status of API keys without exposing their values."""

    assemblyai_configured: bool
    deepgram_configured: bool
    openai_configured: bool
    portable_env_file: Path
    user_env_file: Path


def _app_dir() -> Path:
    """Return the app directory for source and frozen builds."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def _default_env_file() -> Path:
    """Return the .env file location for source and frozen builds."""
    return _app_dir() / ".env"


def _env_example_file() -> Path:
    """Return the .env.example file location for source and frozen builds."""
    return _app_dir() / ".env.example"


def _user_config_dir() -> Path:
    """Return a writable per-user configuration directory."""
    config_root = os.getenv("APPDATA") or os.getenv("LOCALAPPDATA")
    if config_root:
        return Path(config_root) / _APP_CONFIG_DIR_NAME
    return Path.home() / f".{_APP_CONFIG_DIR_NAME.lower()}"


def _user_env_file() -> Path:
    """Return the per-user .env file location."""
    return _user_config_dir() / ".env"


def ensure_env_file() -> Path:
    """Create .env from .env.example when the app has no .env yet."""
    env_file = _default_env_file()
    if env_file.exists():
        return env_file

    example_file = _env_example_file()
    try:
        if example_file.exists():
            env_file.write_text(
                example_file.read_text(encoding="utf-8"),
                encoding="utf-8",
            )
    except OSError:
        # Portable builds may live in a read-only folder. The UI saves keys to
        # a per-user config file, so failing to create local .env is non-fatal.
        pass
    return env_file


def _missing_api_key_message(provider: str, env_file: Path) -> str:
    """Return a concise setup instruction for a provider API key."""
    variable = {
        "assemblyai": "ASSEMBLYAI_API_KEY",
        "deepgram": "DEEPGRAM_API_KEY",
    }[provider]
    return (
        f"Не задан {variable}. "
        "Нажмите кнопку API в правом верхнем углу интерфейса и сохраните ключ. "
        f"Файл portable-конфигурации: {env_file}"
    )


def _is_placeholder_api_key(value: str) -> bool:
    """Return whether the value is empty or still a template placeholder."""
    normalized = value.strip()
    return not normalized or normalized.lower() in _PLACEHOLDER_API_KEYS


class Settings(BaseSettings):
    """Global application settings."""

    model_config = SettingsConfigDict(
        env_file=(_default_env_file(), _user_env_file()),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    assemblyai_api_key: str = ""
    deepgram_api_key: str = ""


def load_config_env_files() -> None:
    """Load portable and per-user .env files into process environment."""
    ensure_env_file()
    load_dotenv(_default_env_file(), override=False)
    user_env_file = _user_env_file()
    if user_env_file.exists():
        load_dotenv(user_env_file, override=True)


def _env_key_configured(value: str | None) -> bool:
    """Return whether an API key value is non-empty and not a placeholder."""
    return bool(value and not _is_placeholder_api_key(value))


def get_api_key_state() -> ApiKeyState:
    """Return API key status for the UI without exposing secrets."""
    load_config_env_files()
    settings = Settings()
    legacy_deepgram_key = os.getenv("deepgram_API_KEY", "")
    deepgram_key = settings.deepgram_api_key or legacy_deepgram_key
    openai_api_key = os.getenv("OPENAI_API_KEY", "")
    return ApiKeyState(
        assemblyai_configured=_env_key_configured(settings.assemblyai_api_key),
        deepgram_configured=_env_key_configured(deepgram_key),
        openai_configured=_env_key_configured(openai_api_key),
        portable_env_file=_default_env_file(),
        user_env_file=_user_env_file(),
    )


def save_api_keys(
    *,
    assemblyai_api_key: str | None = None,
    deepgram_api_key: str | None = None,
    openai_api_key: str | None = None,
) -> ApiKeyState:
    """Save provided API keys to a writable per-user .env file."""
    user_env_file = _user_env_file()
    user_env_file.parent.mkdir(parents=True, exist_ok=True)
    if not user_env_file.exists():
        user_env_file.write_text("", encoding="utf-8")

    assemblyai_value = (assemblyai_api_key or "").strip()
    if assemblyai_value:
        set_key(
            user_env_file,
            "ASSEMBLYAI_API_KEY",
            assemblyai_value,
            quote_mode="never",
        )
        os.environ["ASSEMBLYAI_API_KEY"] = assemblyai_value

    deepgram_value = (deepgram_api_key or "").strip()
    if deepgram_value:
        set_key(
            user_env_file,
            "DEEPGRAM_API_KEY",
            deepgram_value,
            quote_mode="never",
        )
        os.environ["DEEPGRAM_API_KEY"] = deepgram_value

    openai_value = (openai_api_key or "").strip()
    if openai_value:
        set_key(
            user_env_file,
            "OPENAI_API_KEY",
            openai_value,
            quote_mode="never",
        )
        os.environ["OPENAI_API_KEY"] = openai_value

    get_settings.cache_clear()
    return get_api_key_state()


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return settings without requiring any provider key at startup."""
    ensure_env_file()
    load_config_env_files()
    settings = Settings()
    settings.assemblyai_api_key = (
        "" if _is_placeholder_api_key(settings.assemblyai_api_key)
        else settings.assemblyai_api_key.strip()
    )
    legacy_deepgram_key = os.getenv("deepgram_API_KEY", "")
    deepgram_value = settings.deepgram_api_key or legacy_deepgram_key
    settings.deepgram_api_key = (
        "" if _is_placeholder_api_key(deepgram_value) else deepgram_value.strip()
    )
    return settings


def require_provider_api_key(provider: str) -> str:
    """Return the selected provider key or raise a user-facing error."""
    settings = get_settings()
    value = {
        "assemblyai": settings.assemblyai_api_key,
        "deepgram": settings.deepgram_api_key,
    }.get(provider)
    if value is None:
        raise ValueError(f"Неизвестный поставщик распознавания: {provider}")
    if not value:
        raise ConfigurationError(
            _missing_api_key_message(provider, _default_env_file())
        )
    return value
