"""Offline tests for the independent Deepgram Nova-3 provider."""

# Test inputs are synthetic; they are not recordings or research results.

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.asr import deepgram_provider
from src.asr.deepgram_provider import (
    DeepgramResponseError,
    normalize_deepgram_response,
)
from src.asr.models import TranscriptionResult, Utterance
from src.transcriber import export_json, export_srt

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures" / "deepgram_nova3"


def _fixture(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def test_diarized_response_preserves_provider_identity_and_speakers() -> None:
    result = normalize_deepgram_response(
        _fixture("batch_ru_diarize_v2.json"),
        diarization_required=True,
        multichannel=False,
        requested_language="ru",
    )
    assert result.provider == "deepgram"
    assert result.model == "general-nova-3"
    assert result.model_version == "2025-09-24.28817"
    assert result.request_id == "fixture-batch-ru-diarize-v2"
    assert {item.speaker for item in result.utterances} == {"0", "1"}
    assert result.metadata["requested_diarize_model"] == "v2"


def test_single_speaker_mode_accepts_response_without_speaker_labels() -> None:
    raw = _fixture("batch_ru_baseline.json")
    for utterance in raw["results"]["utterances"]:
        utterance.pop("speaker", None)
    result = normalize_deepgram_response(
        raw,
        diarization_required=False,
        multichannel=False,
        requested_language="ru",
    )
    assert {item.speaker for item in result.utterances} == {"0"}
    assert result.metadata["requested_diarize_model"] is None


def test_missing_speaker_labels_fail_when_diarization_is_required() -> None:
    raw = _fixture("batch_ru_baseline.json")
    for utterance in raw["results"]["utterances"]:
        utterance.pop("speaker", None)
    with pytest.raises(DeepgramResponseError, match="без меток спикеров"):
        normalize_deepgram_response(
            raw,
            diarization_required=True,
            multichannel=False,
            requested_language="ru",
        )


def test_multichannel_speaker_keys_are_channel_scoped() -> None:
    result = normalize_deepgram_response(
        _fixture("batch_multichannel.json"),
        diarization_required=True,
        multichannel=True,
        requested_language="ru",
    )
    assert {item.speaker for item in result.utterances} == {"0:0", "1:0"}


def test_adjacent_utterances_from_same_speaker_are_merged() -> None:
    raw = _fixture("batch_ru_diarize_v2.json")
    raw["results"]["utterances"] = [
        {
            "start": 0.0,
            "end": 1.0,
            "channel": 0,
            "speaker": 1,
            "transcript": "То",
        },
        {
            "start": 1.1,
            "end": 2.0,
            "channel": 0,
            "speaker": 1,
            "transcript": "есть если мы говорим про",
        },
        {
            "start": 2.1,
            "end": 3.0,
            "channel": 0,
            "speaker": 1,
            "transcript": "примеры,",
        },
        {
            "start": 3.1,
            "end": 4.0,
            "channel": 0,
            "speaker": 0,
            "transcript": "Понятно.",
        },
        {
            "start": 4.1,
            "end": 5.0,
            "channel": 0,
            "speaker": 1,
            "transcript": "Продолжу.",
        },
    ]

    result = normalize_deepgram_response(
        raw,
        diarization_required=True,
        multichannel=False,
        requested_language="ru",
    )

    assert result.utterances == [
        Utterance("1", "То есть если мы говорим про примеры,", 0, 3000, 0),
        Utterance("0", "Понятно.", 3100, 4000, 0),
        Utterance("1", "Продолжу.", 4100, 5000, 0),
    ]
    assert len(result.raw_response["results"]["utterances"]) == 5


def test_same_speaker_on_different_channels_is_not_merged() -> None:
    raw = _fixture("batch_multichannel.json")
    result = normalize_deepgram_response(
        raw,
        diarization_required=True,
        multichannel=True,
        requested_language="ru",
    )

    assert len(result.utterances) == 2
    assert [item.speaker for item in result.utterances] == ["0:0", "1:0"]


def test_empty_alternatives_are_an_explicit_error() -> None:
    with pytest.raises(DeepgramResponseError, match="вариант распознавания"):
        normalize_deepgram_response(
            _fixture("batch_empty_alternatives.json"),
            diarization_required=True,
            multichannel=False,
            requested_language="ru",
        )


def test_json_export_contains_app_document_and_immutable_provider_raw(
    tmp_path: Path,
) -> None:
    raw = _fixture("batch_ru_diarize_v2.json")
    result = normalize_deepgram_response(
        raw,
        diarization_required=True,
        multichannel=False,
        requested_language="ru",
    )
    output = tmp_path / "transcript.json"
    export_json(result, output)
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["provider"] == "deepgram"
    assert payload["utterances"][1]["speaker"] == "1"
    assert payload["provider_raw"] == raw


def test_srt_refuses_to_invent_missing_timestamps(tmp_path: Path) -> None:
    result = TranscriptionResult(
        full_text="Текст",
        provider="deepgram",
        utterances=[Utterance("0", "Текст", None, None)],
    )
    with pytest.raises(ValueError, match="временные отметки"):
        export_srt(result, tmp_path / "transcript.srt")


@pytest.mark.parametrize(
    ("speakers_expected", "expected_diarizer"),
    [(None, "v2"), (1, None), (2, "v2"), (7, "v2")],
)
def test_speaker_count_controls_only_diarization(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    speakers_expected: int | None,
    expected_diarizer: str | None,
) -> None:
    captured: dict = {}
    raw = _fixture("batch_ru_diarize_v2.json")

    class FakeResponse:
        def model_dump(self, *, mode: str) -> dict:
            assert mode == "json"
            return raw

    class FakeMedia:
        def transcribe_file(self, **kwargs: object) -> FakeResponse:
            captured.update(kwargs)
            return FakeResponse()

    class FakeClient:
        listen = type(
            "Listen",
            (),
            {"v1": type("V1", (), {"media": FakeMedia()})()},
        )()

    monkeypatch.setattr(deepgram_provider, "require_provider_api_key", lambda _: "key")
    monkeypatch.setattr(deepgram_provider, "_client", lambda *_: FakeClient())
    monkeypatch.setattr(
        deepgram_provider,
        "ListenV1Response",
        FakeResponse,
    )
    audio = tmp_path / "meeting.wav"
    audio.write_bytes(b"audio")

    deepgram_provider.transcribe_file(
        audio,
        language="ru",
        speakers_expected=speakers_expected,
        multichannel=False,
        keyterms=None,
        profanity_filter=False,
    )
    assert captured.get("diarize_model") == expected_diarizer
    assert "speakers_expected" not in captured


@pytest.mark.parametrize(
    ("utterance_split", "expected_present"),
    [(1.4, True), (None, False)],
)
def test_nova_formatting_and_utterance_options_are_forwarded(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    utterance_split: float | None,
    expected_present: bool,
) -> None:
    captured: dict = {}
    raw = _fixture("batch_ru_diarize_v2.json")

    class FakeResponse:
        def model_dump(self, *, mode: str) -> dict:
            assert mode == "json"
            return raw

    class FakeMedia:
        def transcribe_file(self, **kwargs: object) -> FakeResponse:
            captured.update(kwargs)
            return FakeResponse()

    class FakeClient:
        listen = type(
            "Listen",
            (),
            {"v1": type("V1", (), {"media": FakeMedia()})()},
        )()

    monkeypatch.setattr(deepgram_provider, "require_provider_api_key", lambda _: "key")
    monkeypatch.setattr(deepgram_provider, "_client", lambda *_: FakeClient())
    monkeypatch.setattr(deepgram_provider, "ListenV1Response", FakeResponse)
    audio = tmp_path / "meeting.wav"
    audio.write_bytes(b"audio")

    result = deepgram_provider.transcribe_file(
        audio,
        language="ru",
        speakers_expected=2,
        multichannel=False,
        keyterms=["Nova", "Иван Петров"],
        profanity_filter=False,
        diarize_model="latest",
        numerals=True,
        smart_format=False,
        utterance_split=utterance_split,
    )

    assert captured["diarize_model"] == "latest"
    assert captured["numerals"] is True
    assert captured["smart_format"] is False
    assert captured["keyterm"] == ["Nova", "Иван Петров"]
    assert ("utt_split" in captured) is expected_present
    if expected_present:
        assert captured["utt_split"] == 1.4
    assert result.metadata["requested_diarize_model"] == "latest"
    assert result.metadata["requested_numerals"] is True
    assert result.metadata["requested_smart_format"] is False
    assert result.metadata["requested_utt_split"] == utterance_split
