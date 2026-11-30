"""Small application-owned transcript model shared by UI and exporters."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Utterance:
    """A displayable speech segment returned by one ASR provider."""

    speaker: str
    text: str
    start_ms: int | None
    end_ms: int | None
    channel: int | None = None


@dataclass
class TranscriptionResult:
    """Provider-independent data required by the application shell."""

    full_text: str
    utterances: list[Utterance] = field(default_factory=list)
    raw_response: dict | None = None
    warnings: list[str] = field(default_factory=list)
    provider: str = "assemblyai"
    model: str | None = None
    model_version: str | None = None
    request_id: str | None = None
    duration_ms: int | None = None
    channels: int | None = None
    metadata: dict = field(default_factory=dict)
