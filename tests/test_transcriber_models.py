"""Verify model migration using the installed SDK without calling paid APIs."""

# Test inputs are synthetic; they are not recordings or research results.

from pathlib import Path
from types import SimpleNamespace

import assemblyai as aai
import pytest

from src import transcriber


@pytest.mark.parametrize(
    ("label", "expected"),
    [
        ("Assembly STT-3.7", ["assemblyai-stt-3-7"]),
        ("AssemblyAI-STT-3.7", ["assemblyai-stt-3-7"]),
        (
            "AssemblyAI-STT-3.7 + Universal-2 (по языку)",
            ["assemblyai-stt-3-7"],
        ),
        (
            "AssemblyAI-STT-3.7 + Universal-2 (fallback)",
            ["assemblyai-stt-3-7"],
        ),
        ("Universal-3 Pro", ["assemblyai-stt-3-7"]),
        ("Universal-3.5 Pro", ["assemblyai-stt-3-7"]),
        (
            "Universal-3 Pro + Universal-2 (fallback)",
            ["assemblyai-stt-3-7"],
        ),
        (
            "Universal-3.5 Pro + Universal-2 (fallback)",
            ["assemblyai-stt-3-7"],
        ),
        ("Universal-2", ["universal-2"]),
        (None, ["universal-2"]),
    ],
)
def test_sdk_serializes_requested_model_route(
    label: str | None, expected: list[str],
) -> None:
    """The SDK serializes the explicit choice, including historical labels."""
    config, warnings = transcriber._build_transcription_config(model_key=label)
    payload = config.raw.model_dump(exclude_none=True)
    assert payload["speech_models"] == expected
    assert transcriber._requested_speech_models(label) == expected
    assert warnings == []


@pytest.mark.parametrize("language", ["ru", "en", "ko", "ja", "zh", None])
@pytest.mark.parametrize("disfluencies", [True, False])
def test_stt37_honors_checkbox_and_prompt_for_supported_languages(
    language: str | None, disfluencies: bool,
) -> None:
    """Russian and autodetection must not inherit the old English-only guard."""
    config, warnings = transcriber._build_transcription_config(
        model_key="Assembly STT-3.7",
        language=language,
        disfluencies=disfluencies,
        prompt="  Interview about medicine.  ",
        temperature=0.2,
        remove_audio_tags="all",
    )
    payload = config.raw.model_dump(exclude_none=True)
    assert payload["disfluencies"] is disfluencies
    assert payload["prompt"] == "Interview about medicine."
    assert payload["temperature"] == 0.2
    assert payload["remove_audio_tags"] == "all"
    if language is None:
        assert payload["language_detection"] is True
        assert "language_code" not in payload
    else:
        assert payload["language_code"] == language
        assert not payload.get("language_detection")
    assert warnings == []


def test_stt37_russian_keyterms_take_precedence_over_prompt() -> None:
    """Russian STT receives cleaned keyterms using the existing precedence."""
    config, warnings = transcriber._build_transcription_config(
        model_key="Assembly STT-3.7",
        language="ru",
        keyterms_prompt=["  Тестовый термин  ", ""],
        prompt="Interview context",
    )
    payload = config.raw.model_dump(exclude_none=True)
    assert payload["keyterms_prompt"] == ["Тестовый термин"]
    assert "prompt" not in payload
    assert payload["disfluencies"] is False
    assert warnings == []


@pytest.mark.parametrize("disfluencies", [True, False])
def test_stt37_unsupported_language_omits_language_specific_hints(
    disfluencies: bool,
) -> None:
    """Unsupported hints are omitted without adding a reserve model."""
    config, warnings = transcriber._build_transcription_config(
        model_key="Assembly STT-3.7",
        language="uk",
        disfluencies=disfluencies,
        keyterms_prompt=["term"],
        prompt="Context",
    )
    payload = config.raw.model_dump(exclude_none=True)
    assert payload["speech_models"] == ["assemblyai-stt-3-7"]
    assert payload["disfluencies"] is False
    assert "keyterms_prompt" not in payload
    assert "prompt" not in payload
    assert bool(warnings) is disfluencies


@pytest.mark.parametrize("language", ["ru", "en", None])
def test_universal2_keeps_existing_language_restrictions(language: str | None) -> None:
    """The migration must not enable unsupported U2 options."""
    config, warnings = transcriber._build_transcription_config(
        model_key="Universal-2",
        language=language,
        disfluencies=True,
        keyterms_prompt=["term"],
        prompt="Context",
    )
    payload = config.raw.model_dump(exclude_none=True)
    assert payload["speech_models"] == ["universal-2"]
    assert "prompt" not in payload
    if language == "en":
        assert payload["disfluencies"] is True
        assert payload["keyterms_prompt"] == ["term"]
        assert warnings == []
    else:
        assert "disfluencies" not in payload
        assert "keyterms_prompt" not in payload
        assert warnings


def test_unknown_model_does_not_silently_choose_another_model() -> None:
    """A misspelled model cannot silently select a different model."""
    with pytest.raises(ValueError, match="Неизвестная модель"):
        transcriber._build_transcription_config(model_key="AssemblyAI-STT-typo")


@pytest.mark.parametrize(
    ("label", "language", "used"),
    [
        ("Assembly STT-3.7", "ru", "assemblyai-stt-3-7"),
        ("AssemblyAI-STT-3.7 + Universal-2 (по языку)", "ru", "assemblyai-stt-3-7"),
        ("Assembly STT-3.7", None, "assemblyai-stt-3-7"),
        ("Universal-2", None, "universal-2"),
        ("Assembly STT-3.7", "uk", "universal-2"),
        ("Assembly STT-3.7", "ru", None),
    ],
)
def test_request_is_submitted_once_and_result_uses_reported_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    label: str,
    language: str | None,
    used: str | None,
) -> None:
    """One model is requested; actual model identity comes from the response."""
    source = tmp_path / "source.wav"
    source.write_bytes(b"test audio")
    raw = {"speech_model_used": used} if used else {"text": "transcript"}
    transcript = SimpleNamespace(
        status=aai.TranscriptStatus.completed,
        error=None,
        id="test-id",
        text="transcript",
        words=[],
        utterances=[],
        json_response=raw,
    )
    submitted: list[dict] = []

    class FakeTranscriber:
        def submit(self, path: str, config: aai.TranscriptionConfig) -> SimpleNamespace:
            assert path == str(source)
            submitted.append(config.raw.model_dump(exclude_none=True))
            return transcript

    monkeypatch.setattr(transcriber, "_init_client", lambda: None)
    monkeypatch.setattr(transcriber, "_prepare_media_for_upload", lambda p: (p, None))
    monkeypatch.setattr(transcriber, "_wait_for_transcript", lambda t: t)
    monkeypatch.setattr(transcriber.aai, "Transcriber", FakeTranscriber)
    result = transcriber.transcribe_file(source, language=language, model_key=label)
    assert len(submitted) == 1
    assert submitted[0]["speech_models"] == (
        ["universal-2"] if label == "Universal-2" else ["assemblyai-stt-3-7"]
    )
    if language is None:
        assert submitted[0]["language_detection"] is True
    else:
        assert submitted[0]["language_code"] == language
    assert result.model == used
    assert result.raw_response == raw
