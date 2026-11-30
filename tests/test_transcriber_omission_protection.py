import subprocess
from pathlib import Path

import assemblyai as aai
import httpx
import pytest

from src import transcriber


def test_experimental_protection_is_disabled_by_default() -> None:
    defaults = transcriber.transcribe_file.__kwdefaults__
    assert defaults is not None
    assert defaults["precompression"] is False


@pytest.mark.parametrize(
    "model_key",
    [
        "Universal-2",
        "Assembly STT-3.7",
        "Nova-3",
        None,
    ],
)
def test_precompression_is_model_independent(model_key: str | None) -> None:
    del model_key
    assert transcriber._should_apply_precompression(
        enabled=True,
        multichannel=False,
    )
    assert not transcriber._should_apply_precompression(
        enabled=True,
        multichannel=True,
    )
    assert not transcriber._should_apply_precompression(
        enabled=False,
        multichannel=False,
    )


def test_conditioning_renders_one_mono_pcm_stream(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "source.mp3"
    source.write_bytes(b"source")
    output_dir = tmp_path / "conditioned"

    def fake_mkdtemp(*, prefix: str) -> str:
        assert prefix == "asr_conditioned_"
        output_dir.mkdir()
        return str(output_dir)

    calls: list[list[str]] = []

    def fake_run(command: list[str], **kwargs: object) -> None:
        calls.append(command)
        assert kwargs == {
            "check": True,
            "capture_output": True,
            "text": True,
        }
        Path(command[-1]).write_bytes(b"0" * 45)

    monkeypatch.setattr(transcriber, "_ffmpeg_binary", lambda: "ffmpeg")
    monkeypatch.setattr(transcriber.tempfile, "mkdtemp", fake_mkdtemp)
    monkeypatch.setattr(transcriber.subprocess, "run", fake_run)

    conditioned, metadata = transcriber._condition_audio_for_transcription(source)

    assert conditioned == output_dir / "downward_t08_m18_mono_16k.flac"
    assert len(calls) == 1
    command = calls[0]
    assert command[command.index("-af") + 1] == (
        transcriber._PRECOMPRESSION_FILTER
    )
    assert command[command.index("-ac") + 1] == "1"
    assert command[command.index("-ar") + 1] == "16000"
    assert command[command.index("-sample_fmt") + 1] == "s16"
    assert command[command.index("-c:a") + 1] == "flac"
    assert command.index("-af") < command.index("-ac")
    assert command.count("-map") == 1
    assert command[command.index("-map") + 1] == "0:a:0"
    assert "-vn" in command
    assert command[command.index("-map_metadata") + 1] == "-1"
    assert [item for item in command if item.lower().endswith(".mp3")] == [
        str(source)
    ]
    assert "aformat=" not in command[command.index("-af") + 1]
    assert metadata["preset"] == "downward_t08_m18"
    assert metadata["container"] == "flac"
    assert metadata["codec"] == "flac"
    assert metadata["sample_format"] == "s16"
    assert metadata["duration_preserving"] is True
    assert metadata["client_chunking"] is False
    assert metadata["posthoc_repair"] is False
    assert metadata["stt_requests"] == 1
    assert metadata["original_uploaded"] is False


def test_conditioning_failure_is_fail_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "source.wav"
    source.write_bytes(b"source")
    output_dir = tmp_path / "conditioned"

    def fake_mkdtemp(*, prefix: str) -> str:
        output_dir.mkdir()
        return str(output_dir)

    def fail_run(command: list[str], **kwargs: object) -> None:
        raise subprocess.CalledProcessError(1, command, stderr="decode failed")

    monkeypatch.setattr(transcriber, "_ffmpeg_binary", lambda: "ffmpeg")
    monkeypatch.setattr(transcriber.tempfile, "mkdtemp", fake_mkdtemp)
    monkeypatch.setattr(transcriber.subprocess, "run", fail_run)

    with pytest.raises(
        transcriber.PrecompressionError,
        match="Исходный файл не отправлен",
    ):
        transcriber._condition_audio_for_transcription(source)

    assert not output_dir.exists()


def test_missing_ffmpeg_is_fail_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "source.wav"
    source.write_bytes(b"source")
    monkeypatch.setattr(transcriber, "_ffmpeg_binary", lambda: None)

    with pytest.raises(
        transcriber.PrecompressionError,
        match="требует ffmpeg",
    ):
        transcriber._condition_audio_for_transcription(source)


def test_transcribe_submits_conditioned_audio_exactly_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "source.wav"
    source.write_bytes(b"source")
    conditioned_dir = tmp_path / "conditioned"
    conditioned_dir.mkdir()
    conditioned = conditioned_dir / "conditioned.wav"
    conditioned.write_bytes(b"conditioned")
    metadata = {
        "preset": "downward_t08_m18",
        "version": "test",
        "filter": transcriber._PRECOMPRESSION_FILTER,
        "container": "flac",
        "sample_format": "s16",
        "client_chunking": False,
        "posthoc_repair": False,
        "stt_requests": 1,
        "original_uploaded": False,
    }
    submitted: list[str] = []
    polling_calls: list[str] = []

    class FakeTranscript:
        def __init__(self) -> None:
            self.status = aai.TranscriptStatus.completed
            self.error = None
            self.id = "transcript-id"
            self.text = "текст"
            self.words: list = []
            self.utterances: list = []
            self.json_response: dict = {}

        def wait_for_completion(self):
            polling_calls.append(self.id)
            if len(polling_calls) == 1:
                raise httpx.RemoteProtocolError("Server disconnected")
            return self

    class FakeTranscriber:
        def submit(self, path: str, config: object) -> FakeTranscript:
            submitted.append(path)
            return FakeTranscript()

    monkeypatch.setattr(transcriber, "_init_client", lambda: None)
    monkeypatch.setattr(
        transcriber,
        "_build_transcription_config",
        lambda **kwargs: (object(), []),
    )
    monkeypatch.setattr(
        transcriber,
        "_prepare_media_for_upload",
        lambda path: pytest.fail("precompression must bypass MP3 preparation"),
    )
    monkeypatch.setattr(
        transcriber,
        "_condition_audio_for_transcription",
        lambda path: (conditioned, metadata),
    )
    monkeypatch.setattr(transcriber.aai, "Transcriber", FakeTranscriber)
    monkeypatch.setattr(transcriber.time, "sleep", lambda delay: None)

    result = transcriber.transcribe_file(
        source,
        language="ru",
        model_key="Universal-2",
        precompression=True,
    )

    assert polling_calls == ["transcript-id", "transcript-id"]

    assert submitted == [str(conditioned)]
    assert result.raw_response is not None
    assert result.raw_response["_client_audio_conditioning"] == metadata
    assert not conditioned_dir.exists()


def test_nova_submits_the_same_conditioned_audio_exactly_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.asr import deepgram_provider

    source = tmp_path / "source.wav"
    source.write_bytes(b"source")
    conditioned_dir = tmp_path / "conditioned"
    conditioned_dir.mkdir()
    conditioned = conditioned_dir / "conditioned.flac"
    conditioned.write_bytes(b"conditioned")
    metadata = {
        "preset": "downward_t08_m18",
        "version": "test",
        "filter": transcriber._PRECOMPRESSION_FILTER,
        "container": "flac",
    }
    submitted: list[Path] = []

    monkeypatch.setattr(
        transcriber,
        "_prepare_media_for_upload",
        lambda path: pytest.fail("precompression must bypass normal preparation"),
    )
    monkeypatch.setattr(
        transcriber,
        "_condition_audio_for_transcription",
        lambda path: (conditioned, metadata),
    )

    def fake_deepgram(path: Path, **kwargs: object) -> transcriber.TranscriptionResult:
        del kwargs
        submitted.append(path)
        return transcriber.TranscriptionResult(
            full_text="текст",
            raw_response={"provider": "deepgram"},
            provider="deepgram",
            model="nova-3",
        )

    monkeypatch.setattr(deepgram_provider, "transcribe_file", fake_deepgram)

    result = transcriber.transcribe_file(
        source,
        language="ru",
        model_key="Nova-3",
        precompression=True,
    )

    assert submitted == [conditioned]
    assert result.metadata["audio_conditioning"] == metadata
    assert result.raw_response == {"provider": "deepgram"}
    assert any("m18 применена" in warning for warning in result.warnings)
    assert not conditioned_dir.exists()


def test_multichannel_precompression_fails_before_api_call(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "source.wav"
    source.write_bytes(b"source")
    api_called = False

    class FakeTranscriber:
        def submit(self, path: str, config: object) -> None:
            del path, config
            nonlocal api_called
            api_called = True

    client_initialized = False

    def fake_init_client() -> None:
        nonlocal client_initialized
        client_initialized = True

    monkeypatch.setattr(transcriber, "_init_client", fake_init_client)
    monkeypatch.setattr(
        transcriber,
        "_build_transcription_config",
        lambda **kwargs: (object(), []),
    )
    monkeypatch.setattr(transcriber.aai, "Transcriber", FakeTranscriber)

    with pytest.raises(
        transcriber.PrecompressionError,
        match="Предкомпрессия недоступна в режиме Multichannel",
    ):
        transcriber.transcribe_file(
            source,
            model_key="Assembly STT-3.7",
            multichannel=True,
            precompression=True,
        )

    assert api_called is False
    assert client_initialized is False


def test_ffmpeg_failure_prevents_api_call(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "source.wav"
    source.write_bytes(b"source")
    api_called = False

    class FakeTranscriber:
        def submit(self, path: str, config: object) -> None:
            del path, config
            nonlocal api_called
            api_called = True

    monkeypatch.setattr(transcriber, "_init_client", lambda: None)
    monkeypatch.setattr(
        transcriber,
        "_build_transcription_config",
        lambda **kwargs: (object(), []),
    )
    monkeypatch.setattr(
        transcriber,
        "_condition_audio_for_transcription",
        lambda path: (_ for _ in ()).throw(
            transcriber.PrecompressionError("ffmpeg failed")
        ),
    )
    monkeypatch.setattr(transcriber.aai, "Transcriber", FakeTranscriber)

    with pytest.raises(transcriber.PrecompressionError, match="ffmpeg failed"):
        transcriber.transcribe_file(
            source,
            model_key="Universal-2",
            precompression=True,
        )

    assert api_called is False


def test_conditioned_temp_is_removed_when_api_raises(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "source.wav"
    source.write_bytes(b"source")
    conditioned_dir = tmp_path / "conditioned"
    conditioned_dir.mkdir()
    conditioned = conditioned_dir / "conditioned.flac"
    conditioned.write_bytes(b"conditioned")

    class FakeTranscriber:
        def submit(self, path: str, config: object) -> None:
            del path, config
            raise RuntimeError("API failure")

    monkeypatch.setattr(transcriber, "_init_client", lambda: None)
    monkeypatch.setattr(
        transcriber,
        "_build_transcription_config",
        lambda **kwargs: (object(), []),
    )
    monkeypatch.setattr(
        transcriber,
        "_condition_audio_for_transcription",
        lambda path: (conditioned, {"preset": "downward_t08_m18"}),
    )
    monkeypatch.setattr(transcriber.aai, "Transcriber", FakeTranscriber)

    with pytest.raises(RuntimeError, match="API failure"):
        transcriber.transcribe_file(
            source,
            model_key="Universal-2",
            precompression=True,
        )

    assert not conditioned_dir.exists()


def test_disabled_precompression_preserves_normal_media_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "source.wav"
    source.write_bytes(b"source")
    prepared_dir = tmp_path / "prepared"
    prepared_dir.mkdir()
    prepared = prepared_dir / "prepared.mp3"
    prepared.write_bytes(b"prepared")
    submitted: list[str] = []

    class FakeTranscript:
        def __init__(self) -> None:
            self.status = aai.TranscriptStatus.completed
            self.error = None
            self.id = "transcript-id"
            self.text = "текст"
            self.words: list = []
            self.utterances: list = []
            self.json_response: dict = {}

        def wait_for_completion(self):
            return self

    class FakeTranscriber:
        def submit(self, path: str, config: object) -> FakeTranscript:
            del config
            submitted.append(path)
            return FakeTranscript()

    monkeypatch.setattr(transcriber, "_init_client", lambda: None)
    monkeypatch.setattr(
        transcriber,
        "_build_transcription_config",
        lambda **kwargs: (object(), []),
    )
    monkeypatch.setattr(
        transcriber,
        "_prepare_media_for_upload",
        lambda path: (prepared, None),
    )
    monkeypatch.setattr(
        transcriber,
        "_condition_audio_for_transcription",
        lambda path: pytest.fail("conditioning must stay disabled"),
    )
    monkeypatch.setattr(transcriber.aai, "Transcriber", FakeTranscriber)

    result = transcriber.transcribe_file(
        source,
        model_key="Universal-2",
        precompression=False,
    )

    assert submitted == [str(prepared)]
    assert result.raw_response is not None
    assert "_client_audio_conditioning" not in result.raw_response
    assert not prepared_dir.exists()
