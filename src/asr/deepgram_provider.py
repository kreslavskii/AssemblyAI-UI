"""Independent Deepgram Nova-3 batch transcription provider."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from deepgram import (
    DeepgramClient,
    DeepgramClientEnvironment,
    ListenV1Response,
)
from deepgram.core import RequestOptions

from src.asr.models import TranscriptionResult, Utterance
from src.config import require_provider_api_key

logger = logging.getLogger(__name__)

_ALLOWED_ENDPOINTS = {
    "api.deepgram.com",
    "api.eu.deepgram.com",
    "api.au.deepgram.com",
}
_ALLOWED_DIARIZE_MODELS = {"latest", "v2", "v1"}


class DeepgramResponseError(RuntimeError):
    """The provider returned a response unusable by the application."""


def _milliseconds(value: object) -> int | None:
    if value is None:
        return None
    return round(float(value) * 1000)


def _speaker_key(channel: int | None, speaker: object, multichannel: bool) -> str:
    speaker_text = str(speaker)
    if multichannel:
        return f"{channel or 0}:{speaker_text}"
    return speaker_text


def _model_metadata(metadata: dict[str, Any]) -> tuple[str | None, str | None]:
    model_info = metadata.get("model_info")
    if not isinstance(model_info, dict) or not model_info:
        return None, None
    first = next(iter(model_info.values()))
    if not isinstance(first, dict):
        return None, None
    return first.get("name"), first.get("version")


def _append_or_merge_utterance(
    utterances: list[Utterance],
    utterance: Utterance,
) -> None:
    """Merge adjacent provider segments attributed to the same speaker."""
    if not utterances:
        utterances.append(utterance)
        return

    previous = utterances[-1]
    if (
        previous.speaker != utterance.speaker
        or previous.channel != utterance.channel
    ):
        utterances.append(utterance)
        return

    utterances[-1] = Utterance(
        speaker=previous.speaker,
        text=f"{previous.text.rstrip()} {utterance.text.lstrip()}".strip(),
        start_ms=(
            previous.start_ms
            if previous.start_ms is not None
            else utterance.start_ms
        ),
        end_ms=(
            utterance.end_ms
            if utterance.end_ms is not None
            else previous.end_ms
        ),
        channel=previous.channel,
    )


def normalize_deepgram_response(
    raw: dict[str, Any],
    *,
    diarization_required: bool,
    multichannel: bool,
    requested_language: str | None,
    requested_diarize_model: str = "v2",
    requested_numerals: bool = False,
    requested_smart_format: bool = True,
    requested_utt_split: float | None = 0.8,
) -> TranscriptionResult:
    """Convert a Deepgram response to the application-owned transcript model."""
    metadata = raw.get("metadata") if isinstance(raw.get("metadata"), dict) else {}
    results = raw.get("results") if isinstance(raw.get("results"), dict) else {}
    channels_data = results.get("channels")
    if not isinstance(channels_data, list):
        raise DeepgramResponseError("Deepgram не вернул список каналов.")

    full_text_parts: list[str] = []
    any_speaker = False
    any_alternative = False
    for channel_data in channels_data:
        if not isinstance(channel_data, dict):
            continue
        alternatives = channel_data.get("alternatives")
        if not isinstance(alternatives, list) or not alternatives:
            continue
        alternative = alternatives[0]
        if not isinstance(alternative, dict):
            continue
        any_alternative = True
        transcript = str(alternative.get("transcript") or "").strip()
        if transcript:
            full_text_parts.append(transcript)
        words = alternative.get("words")
        if isinstance(words, list):
            any_speaker = any(
                isinstance(word, dict) and word.get("speaker") is not None
                for word in words
            ) or any_speaker

    if not any_alternative:
        raise DeepgramResponseError("Deepgram не вернул вариант распознавания.")

    utterances: list[Utterance] = []
    provider_utterances = results.get("utterances")
    if isinstance(provider_utterances, list):
        for item in provider_utterances:
            if not isinstance(item, dict):
                continue
            text = str(item.get("transcript") or "").strip()
            if not text:
                continue
            channel = int(item.get("channel") or 0)
            speaker = item.get("speaker")
            if speaker is not None:
                any_speaker = True
            elif not diarization_required:
                speaker = 0
            else:
                continue
            _append_or_merge_utterance(
                utterances,
                Utterance(
                    speaker=_speaker_key(channel, speaker, multichannel),
                    text=text,
                    start_ms=_milliseconds(item.get("start")),
                    end_ms=_milliseconds(item.get("end")),
                    channel=channel,
                ),
            )

    if diarization_required and not any_speaker:
        raise DeepgramResponseError(
            "Deepgram вернул успешный ответ без меток спикеров при включённой "
            "диаризации."
        )

    full_text = "\n".join(full_text_parts).strip()
    if not full_text and not utterances:
        raise DeepgramResponseError("Deepgram вернул пустую стенограмму.")

    model_name, model_version = _model_metadata(metadata)
    duration = metadata.get("duration")
    channels_count = metadata.get("channels")
    return TranscriptionResult(
        full_text=full_text,
        utterances=utterances,
        raw_response=raw,
        provider="deepgram",
        model=model_name or "nova-3",
        model_version=model_version,
        request_id=(
            str(metadata["request_id"]) if metadata.get("request_id") else None
        ),
        duration_ms=_milliseconds(duration),
        channels=(int(channels_count) if channels_count is not None else None),
        metadata={
            "requested_model": "nova-3",
            "requested_language": requested_language,
            "requested_diarize_model": (
                requested_diarize_model if diarization_required else None
            ),
            "requested_numerals": requested_numerals,
            "requested_smart_format": requested_smart_format,
            "requested_utt_split": requested_utt_split,
            "multichannel": multichannel,
            "mip_opt_out": True,
        },
    )


def _client(api_key: str, endpoint: str) -> DeepgramClient:
    host = endpoint.strip().lower().removeprefix("https://").rstrip("/")
    if host not in _ALLOWED_ENDPOINTS:
        raise ValueError("Разрешены только официальные адреса Deepgram: US, EU и AU.")
    if host == "api.deepgram.com":
        return DeepgramClient(api_key=api_key)
    environment = DeepgramClientEnvironment(
        base=f"https://{host}",
        production=f"wss://{host}",
        agent="wss://agent.deepgram.com",
        agent_rest="https://agent.deepgram.com",
    )
    return DeepgramClient(api_key=api_key, environment=environment)


def transcribe_file(
    file_path: str | Path,
    *,
    language: str | None,
    speakers_expected: int | None,
    multichannel: bool,
    keyterms: list[str] | None,
    profanity_filter: bool,
    diarize_model: str = "v2",
    numerals: bool = False,
    smart_format: bool = True,
    utterance_split: float | None = 0.8,
    endpoint: str = "api.deepgram.com",
) -> TranscriptionResult:
    """Transcribe one prepared local file with Deepgram Nova-3."""
    if diarize_model not in _ALLOWED_DIARIZE_MODELS:
        raise ValueError(f"Неизвестная модель диаризации Deepgram: {diarize_model}.")
    api_key = require_provider_api_key("deepgram")
    diarization_required = speakers_expected != 1
    options: dict[str, Any] = {
        "model": "nova-3",
        "smart_format": smart_format,
        "numerals": numerals,
        "utterances": True,
        "mip_opt_out": True,
        "multichannel": multichannel,
        "profanity_filter": profanity_filter,
        "request_options": RequestOptions(
            timeout_in_seconds=300,
            max_retries=3,
        ),
    }
    if language:
        options["language"] = language
    else:
        options["detect_language"] = True
    if diarization_required:
        options["diarize_model"] = diarize_model
    if utterance_split is not None:
        options["utt_split"] = float(utterance_split)
    if keyterms:
        options["keyterm"] = keyterms

    try:
        response = _client(api_key, endpoint).listen.v1.media.transcribe_file(
            request=Path(file_path).read_bytes(),
            **options,
        )
    except Exception as exc:
        logger.warning("Deepgram request failed: %s", type(exc).__name__)
        raise RuntimeError(
            "Deepgram не смог обработать файл. Проверьте ключ, доступ модели, "
            "параметры и состояние счёта."
        ) from None
    if not isinstance(response, ListenV1Response):
        raise DeepgramResponseError(
            f"Deepgram вернул неожиданный тип ответа: {type(response).__name__}."
        )
    raw = response.model_dump(mode="json")
    return normalize_deepgram_response(
        raw,
        diarization_required=diarization_required,
        multichannel=multichannel,
        requested_language=language,
        requested_diarize_model=diarize_model,
        requested_numerals=numerals,
        requested_smart_format=smart_format,
        requested_utt_split=utterance_split,
    )
