"""Behavioral checks for the isolated NiceGUI migration; no paid API calls."""

from __future__ import annotations

import json
import re
from dataclasses import asdict
from pathlib import Path

import pytest

from NiceGUI import backend
from src.asr.models import TranscriptionResult, Utterance
from src.postprocessor import (
    PostProcessingResult,
    PostProcessingTask,
    get_available_tasks,
)


def _task_label(task: PostProcessingTask) -> str:
    return next(label for label, value in get_available_tasks() if value == task)


def _result() -> TranscriptionResult:
    conditioning = {"preset": "downward_t08_m18", "version": "downward_t08_m18-v1"}
    return TranscriptionResult(
        full_text="Первый ответ. Второй ответ.",
        utterances=[
            Utterance("1:0", "Первый ответ.", 1234, 2789, channel=1),
            Utterance("0:1", "Второй ответ.", 4000, 6500, channel=0),
        ],
        raw_response={
            "metadata": {"request_id": "provider-request"},
            "results": {"utterances": [{"speaker": 0, "start": 1.234}]},
            "_client_audio_conditioning": conditioning,
        },
        warnings=["Предупреждение поставщика"],
        provider="deepgram",
        model="nova-3",
        model_version="version-1",
        request_id="provider-request",
        duration_ms=7000,
        channels=2,
        metadata={"requested_diarize_model": "v2", "audio_conditioning": conditioning},
    )


def _write_source(root: Path, *, legacy: bool = False) -> Path:
    source = root / "original-session"
    source.mkdir(parents=True)
    edit = "[Канал 2, Speaker 0]: Исправленный ответ."
    artifact = "# Ключевые темы\n\nСогласовали следующий шаг."
    result = asdict(_result())
    history = [
        {
            "task_label": _task_label(PostProcessingTask.FIX_PUNCTUATION),
            "text_before": "Первый ответ. Второй ответ.",
            "text_after": edit,
            "timestamp": "12:34:56",
            "kind": "edit",
        },
        {
            "task_label": _task_label(PostProcessingTask.SRBS_EXTRACTION),
            "text_before": edit,
            "text_after": artifact,
            "timestamp": "12:35:07",
            "kind": "edit" if legacy else "artifact",
        },
    ]
    payload = {
        "version": 1 if legacy else 3,
        "session_id": source.name,
        "created_at": "2025-01-02T12:30:00",
        "updated_at": "2025-01-02T12:35:07",
        "audio_file": "source.wav",
        "transcript_text": "Первый ответ. Второй ответ.",
        "processed_text": artifact if legacy else edit,
        "artifact_text": "" if legacy else artifact,
        "history": history,
        "keyterms_prompt_text": "протез, Иван Петров",
        "context_prompt": "Медицинское интервью",
        "speaker_mapping": {"1:0": "Врач"},
        "transcription_result": result,
        "full_transcript_json": str(source / "full_transcript.json"),
        "exports": {"txt": str(source / "transcript.txt")},
    }
    if legacy:
        for key in (
            "provider",
            "model",
            "model_version",
            "request_id",
            "duration_ms",
            "channels",
            "metadata",
        ):
            result.pop(key)
    else:
        payload["precompression"] = {
            "requested": True,
            "applied": True,
            "preset": "downward_t08_m18",
            "version": "downward_t08_m18-v1",
        }
    (source / "session.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (source / "full_transcript.json").write_text(
        json.dumps(result["raw_response"], ensure_ascii=False),
        encoding="utf-8",
    )
    (source / "transcript.txt").write_text("Исходный экспорт", encoding="utf-8")
    return source


def _snapshot(root: Path) -> dict[str, tuple[bytes, int]]:
    return {
        str(path.relative_to(root)): (path.read_bytes(), path.stat().st_mtime_ns)
        for path in root.rglob("*")
        if path.is_file()
    }


@pytest.fixture(autouse=True)
def _forbid_real_api_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    def forbidden(*_args, **_kwargs):
        pytest.fail("The migration tests must not call a real ASR or LLM provider")

    monkeypatch.setattr(backend, "transcribe_file", forbidden)
    monkeypatch.setattr(backend, "process_text", forbidden)


@pytest.fixture
def session(tmp_path: Path) -> backend.TranscriptionSession:
    return backend.TranscriptionSession(
        sessions_root=tmp_path / "NiceGUI" / "workspace" / "sessions",
        legacy_sessions_root=tmp_path / "original" / "workspace" / "sessions",
    )


@pytest.mark.parametrize("legacy", [False, True], ids=["v3", "legacy-v1"])
def test_import_is_read_only_and_save_copies_to_isolated_workspace(
    session: backend.TranscriptionSession,
    tmp_path: Path,
    legacy: bool,
) -> None:
    original_root = tmp_path / "original" / "workspace" / "sessions"
    source = _write_source(original_root, legacy=legacy)
    before = _snapshot(original_root)

    choices = session.list_sessions()
    assert str(source / "session.json") in choices
    session.load_session(source / "session.json")

    assert _snapshot(original_root) == before
    assert session.state.processed_text == "[Канал 2, Speaker 0]: Исправленный ответ."
    assert session.state.artifact_text.startswith("# Ключевые темы")
    assert [item.kind for item in session.state.history] == ["edit", "artifact"]
    saved_dir = session.save()

    assert saved_dir is not None
    assert saved_dir.is_relative_to(tmp_path / "NiceGUI" / "workspace" / "sessions")
    assert _snapshot(original_root) == before
    saved = json.loads((saved_dir / "session.json").read_text(encoding="utf-8"))
    assert saved["version"] == 3
    assert saved["created_at"] == "2025-01-02T12:30:00"
    assert saved["keyterms_prompt_text"] == "протез, Иван Петров"
    assert saved["context_prompt"] == "Медицинское интервью"
    assert saved["speaker_mapping"] == {"1:0": "Врач"}
    assert [item["timestamp"] for item in saved["history"]] == ["12:34:56", "12:35:07"]
    assert [item["kind"] for item in saved["history"]] == ["edit", "artifact"]
    assert saved["transcription_result"]["raw_response"] == _result().raw_response
    assert (
        saved["transcription_result"]["utterances"] == (asdict(_result())["utterances"])
    )
    if legacy:
        assert session.state.result.provider == "assemblyai"
    else:
        assert saved["transcription_result"] == asdict(_result())
        assert saved["precompression"] == {
            "requested": True,
            "applied": True,
            "preset": "downward_t08_m18",
            "version": "downward_t08_m18-v1",
        }
    raw_path = Path(saved["full_transcript_json"])
    assert raw_path.is_relative_to(saved_dir)
    assert json.loads(raw_path.read_text(encoding="utf-8")) == _result().raw_response
    reopened = backend.TranscriptionSession(
        sessions_root=saved_dir.parent,
        legacy_sessions_root=original_root,
    )
    reopened.load_session(saved_dir / "session.json")
    assert reopened.state.result == session.state.result
    assert reopened.state.history == session.state.history
    assert reopened.state.processed_text == session.state.processed_text
    assert reopened.state.context_prompt == session.state.context_prompt


def _active_session(session: backend.TranscriptionSession) -> None:
    session.state.result = _result()
    session.state.audio_file = "source.wav"
    session.state.transcript_text = (
        "[Канал 2, Speaker 0]: Первый ответ.\n\n[Канал 1, Speaker 1]: Второй ответ."
    )


def test_srt_retains_original_words_and_timestamps_after_edit_and_artifact(
    session: backend.TranscriptionSession,
) -> None:
    _active_session(session)
    session.state.processed_text = "Совершенно новый отредактированный текст."
    session.state.artifact_text = "Согласован следующий шаг."
    session.state.history = [
        backend.OperationHistoryItem("Правка", "before", session.state.processed_text),
        backend.OperationHistoryItem(
            "Реферат",
            session.state.processed_text,
            session.state.artifact_text,
            kind="artifact",
        ),
    ]
    session.rename_speakers({"1:0": "Врач", "0:1": "Пациент"})

    exported = session.export("srt").read_text(encoding="utf-8")

    assert "00:00:01,234 --> 00:00:02,789" in exported
    assert "00:00:04,000 --> 00:00:06,500" in exported
    assert "[Врач]: Первый ответ." in exported
    assert "[Пациент]: Второй ответ." in exported
    assert "Совершенно новый" not in exported
    assert "Согласован следующий" not in exported
    assert session.state.result == _result()


@pytest.mark.parametrize("last_kind", ["edit", "artifact"])
def test_text_and_json_exports_follow_last_operation(
    session: backend.TranscriptionSession,
    last_kind: str,
) -> None:
    _active_session(session)
    session.state.processed_text = "Полная исправленная расшифровка."
    session.state.artifact_text = "Отдельный реферат."
    session.state.history = [
        backend.OperationHistoryItem(
            "Правка",
            session.state.transcript_text,
            session.state.processed_text,
        )
    ]
    if last_kind == "artifact":
        session.state.history.append(
            backend.OperationHistoryItem(
                "Реферат",
                session.state.processed_text,
                session.state.artifact_text,
                kind="artifact",
            )
        )
    expected = (
        session.state.artifact_text
        if last_kind == "artifact"
        else session.state.processed_text
    )

    assert session.export("txt").read_text(encoding="utf-8") == expected
    payload = json.loads(session.export("json").read_text(encoding="utf-8"))
    assert payload["text"] == expected


def test_srt_without_timestamps_reports_problem_instead_of_inventing_them(
    session: backend.TranscriptionSession,
) -> None:
    _active_session(session)
    session.state.result.utterances[0] = Utterance("1:0", "Ответ", None, None)

    with pytest.raises(ValueError, match="времен"):
        session.export("srt")


def test_rename_is_idempotent_and_undo_keeps_current_speaker_names(
    session: backend.TranscriptionSession,
) -> None:
    _active_session(session)
    edited = "[Канал 2, Speaker 0]: Имя Врач встречается в тексте."
    session.state.processed_text = edited
    session.state.history = [
        backend.OperationHistoryItem("Правка", session.state.transcript_text, edited),
        backend.OperationHistoryItem("Реферат", edited, "Реферат", kind="artifact"),
    ]
    session.state.artifact_text = "Реферат"
    session.rename_speakers({"1:0": "Врач", "0:1": "Пациент"})
    first = session.state.processed_text
    session.rename_speakers({"1:0": "Врач", "0:1": "Пациент"})
    assert session.state.processed_text == first
    assert first == "[Врач]: Имя Врач встречается в тексте."

    session.rename_speakers({"1:0": "Хирург", "0:1": "Пациент"})
    session.undo()

    assert session.state.processed_text == "[Хирург]: Имя Врач встречается в тексте."
    assert session.state.artifact_text == ""
    assert "[Хирург]:" in session.state.transcript_text
    assert session.state.result == _result()


def test_postprocessing_chains_edits_while_artifacts_stay_separate_and_undo_restores(
    session: backend.TranscriptionSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _active_session(session)
    session.state.keyterms_prompt = "протез, Иван Петров"
    session.state.context_prompt = "Контекст интервью"
    original = session.state.transcript_text
    calls = []
    outputs = iter(["Первая правка", "Отдельный реферат", "Вторая правка"])

    def fake_process(text, task, **options):
        calls.append((text, task, options))
        return PostProcessingResult(text, next(outputs), task, success=True)

    monkeypatch.setattr(backend, "process_text", fake_process)
    edit = _task_label(PostProcessingTask.FIX_PUNCTUATION)
    artifact = _task_label(PostProcessingTask.SRBS_EXTRACTION)
    session.postprocess(edit, "Русский")
    session.postprocess(artifact, "Русский")
    session.postprocess(edit, "Русский")

    assert [call[0] for call in calls] == [original, "Первая правка", "Первая правка"]
    assert calls[0][2] == {
        "word_boost": ["протез", "Иван Петров"],
        "source_language": "Русский",
        "context_hint": "Контекст интервью",
    }
    assert [item.kind for item in session.state.history] == ["edit", "artifact", "edit"]
    session.undo()
    assert session.state.processed_text == "Первая правка"
    assert session.state.artifact_text == "Отдельный реферат"
    session.undo()
    assert session.state.processed_text == "Первая правка"
    assert session.state.artifact_text == ""
    session.restore()
    assert session.state.transcript_text == original
    assert session.state.processed_text == ""
    assert session.state.artifact_text == ""
    assert session.state.history == []
    assert session.state.result == _result()


@pytest.mark.parametrize("model", ["Universal-2", "Nova-3"])
def test_transcribe_passes_provider_options_and_records_precompression(
    session: backend.TranscriptionSession,
    monkeypatch: pytest.MonkeyPatch,
    model: str,
) -> None:
    _active_session(session)
    session.state.processed_text = "Старая правка"
    session.state.artifact_text = "Старый реферат"
    session.state.history = [backend.OperationHistoryItem("Старая операция", "a", "b")]
    calls = []

    def fake_transcribe(audio_file, **options):
        calls.append((audio_file, options))
        return _result()

    monkeypatch.setattr(backend, "transcribe_file", fake_transcribe)
    session.transcribe(
        {
            "audio_file": "new-source.wav",
            "language_label": "Русский",
            "speakers": 3,
            "model_label": model,
            "filter_profanity": True,
            "disfluencies": True,
            "multichannel": False,
            "keyterms_prompt_str": "протез, Иван Петров\nтермин",
            "temperature": 0.2,
            "remove_audio_tags_label": "Удалить все звуки и шумы",
            "min_speakers": 2,
            "max_speakers": 4,
            "remove_audio_tags_custom_str": "",
            "prompt": "Контекст источника",
            "flexible_speakers": True,
            "improved_diarization": True,
            "precompression": True,
            "nova_diarize_model_label": "Версия 1 (v1)",
            "nova_numerals": True,
            "nova_smart_format": False,
            "nova_utt_split_enabled": True,
            "nova_utt_split": 0.7,
        }
    )

    assert len(calls) == 1
    assert calls[0][0] == "new-source.wav"
    assert calls[0][1] == {
        "language": "ru",
        "speakers_expected": 3,
        "model_key": model,
        "filter_profanity": True,
        "disfluencies": True,
        "prompt": "Контекст источника",
        "multichannel": False,
        "keyterms_prompt": ["протез", "Иван Петров", "термин"],
        "temperature": 0.2,
        "remove_audio_tags": "all",
        "min_speakers_expected": 2,
        "max_speakers_expected": 4,
        "flexible_speakers": True,
        "use_two_stage_clustering": True,
        "diarization_method": "experimental",
        "precompression": True,
        "nova_diarize_model": "v1",
        "nova_numerals": True,
        "nova_smart_format": False,
        "nova_utt_split": 0.7,
    }
    assert session.state.processed_text == ""
    assert session.state.artifact_text == ""
    assert session.state.history == []
    assert session.state.keyterms_prompt == "протез, Иван Петров\nтермин"
    assert session.state.context_prompt == "Контекст источника"
    payload = json.loads((session.save() / "session.json").read_text(encoding="utf-8"))
    assert payload["precompression"]["requested"] is True
    assert payload["precompression"]["applied"] is True


@pytest.mark.parametrize("speakers", [("A", "B"), ("1:0", "0:1")])
def test_prepared_speaker_names_are_saved_with_new_result(
    session: backend.TranscriptionSession,
    monkeypatch: pytest.MonkeyPatch,
    speakers: tuple[str, str],
) -> None:
    """Prepared names follow appearance order, preserving the raw provider record."""
    first, second = speakers
    result = TranscriptionResult(
        "Первый ответ. Второй ответ.",
        utterances=[
            Utterance(first, "Первый ответ.", 0, 1000),
            Utterance(second, "Второй ответ.", 1000, 2000),
            Utterance(first, "Третий ответ.", 2000, 3000),
        ],
        raw_response={"utterances": [{"speaker": first}, {"speaker": second}]},
    )
    monkeypatch.setattr(backend, "transcribe_file", lambda *_args, **_kwargs: result)
    session.transcribe(
        {
            "audio_file": "source.wav",
            "speakers": 2,
            "speaker_names": [" Интервьюер ", "Респондент", "Не найден"],
        }
    )
    expected = {first: "Интервьюер", second: "Респондент"}
    assert session.state.speaker_mapping == expected
    assert "[Интервьюер]: Третий ответ." in session.state.transcript_text
    saved = json.loads(session.session_file.read_text(encoding="utf-8"))
    assert saved["speaker_mapping"] == expected
    assert saved["transcription_result"]["raw_response"] == result.raw_response
    reloaded = backend.TranscriptionSession(sessions_root=session.sessions_root)
    reloaded.load_session(session.session_file)
    assert reloaded.state.speaker_mapping == expected


def test_blank_prepared_speaker_name_keeps_its_position(
    session: backend.TranscriptionSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Leaving the first name blank must not assign the second name to it."""
    monkeypatch.setattr(backend, "transcribe_file", lambda *_args, **_kwargs: _result())
    session.transcribe(
        {"audio_file": "source.wav", "speaker_names": [" ", "Респондент"]}
    )
    assert session.state.speaker_mapping == {"0:1": "Респондент"}


def test_failed_transcription_keeps_successful_result(
    session: backend.TranscriptionSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _active_session(session)
    original = session.state.result
    session.state.processed_text = "Сохранённая работа"

    def fail(*_args, **_kwargs):
        raise RuntimeError("Provider unavailable")

    monkeypatch.setattr(backend, "transcribe_file", fail)
    with pytest.raises(RuntimeError, match="Provider unavailable"):
        session.transcribe({"audio_file": "new-source.wav"})

    assert session.state.result is original
    assert session.state.processed_text == "Сохранённая работа"


def test_sessions_do_not_share_mutable_state(tmp_path: Path) -> None:
    first = backend.TranscriptionSession(sessions_root=tmp_path / "sessions")
    second = backend.TranscriptionSession(sessions_root=tmp_path / "sessions")
    first.state.speaker_mapping["A"] = "Имя"
    first.state.history.append(backend.OperationHistoryItem("Правка", "a", "b"))

    assert second.state.speaker_mapping == {}
    assert second.state.history == []


def _with_edits(session: backend.TranscriptionSession) -> None:
    _active_session(session)
    session.state.processed_text = "Полная исправленная расшифровка."
    session.state.artifact_text = "Отдельный реферат."
    session.state.history = [
        backend.OperationHistoryItem(
            "Правка", session.state.transcript_text, session.state.processed_text
        ),
        backend.OperationHistoryItem(
            "Реферат",
            session.state.processed_text,
            session.state.artifact_text,
            kind="artifact",
        ),
    ]


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("processed", "Полная исправленная расшифровка."),
        ("artifact", "Отдельный реферат."),
    ],
)
def test_export_uses_the_explicitly_chosen_source(
    session: backend.TranscriptionSession, source: str, expected: str
) -> None:
    """The chosen text is exported regardless of the last operation."""
    _with_edits(session)

    assert session.export("txt", source).read_text(encoding="utf-8") == expected
    transcript = session.export("txt", "transcript").read_text(encoding="utf-8")
    assert "Первый ответ." in transcript
    assert "Полная исправленная" not in transcript


def test_export_rejects_missing_or_unknown_sources(
    session: backend.TranscriptionSession,
) -> None:
    """Exporting text that does not exist is explained, not invented."""
    _active_session(session)

    with pytest.raises(ValueError, match="Постобработка"):
        session.export("txt", "processed")
    with pytest.raises(ValueError, match="Реферата"):
        session.export("docx", "artifact")
    with pytest.raises(ValueError, match="источник"):
        session.export("txt", "summary")


def test_revert_to_keeps_steps_up_to_the_chosen_one(
    session: backend.TranscriptionSession,
) -> None:
    """Returning to a step drops later steps and restores its texts."""
    _with_edits(session)
    session.state.history.append(
        backend.OperationHistoryItem("Вторая правка", "x", "Вторая версия.")
    )
    session.state.processed_text = "Вторая версия."

    session.revert_to(1)

    assert [item.task_label for item in session.state.history] == ["Правка", "Реферат"]
    assert session.state.processed_text == "Полная исправленная расшифровка."
    assert session.state.artifact_text == "Отдельный реферат."
    with pytest.raises(ValueError, match="Шаг"):
        session.revert_to(7)


def test_review_reverts_only_rejected_changes_of_the_last_step(
    session: backend.TranscriptionSession,
) -> None:
    """Rejected LLM changes are restored; accepted ones stay."""
    _active_session(session)
    before = "[A]: раз два три.\n\n[B]: четыре пять."
    after = "[A]: раз ДВА три.\n\n[B]: четыре ПЯТЬ."
    session.state.processed_text = after
    session.state.history = [backend.OperationHistoryItem("Правка", before, after)]

    session.apply_review(0, after, {1})

    assert session.state.processed_text == "[A]: раз ДВА три.\n\n[B]: четыре пять."
    assert session.state.history[0].text_after == session.state.processed_text
    session.apply_review(0, after, set())
    assert session.state.processed_text == after
    session.state.history.append(backend.OperationHistoryItem("Ещё", after, "x"))
    with pytest.raises(ValueError, match="последнего"):
        session.apply_review(0, after, {0})


def test_source_correction_keeps_recognised_text_and_stops_after_editing(
    session: backend.TranscriptionSession,
) -> None:
    """Replies are corrected in the source only before post-processing."""
    _active_session(session)

    session.correct_utterance(1, "  Второй   исправленный ответ. ")

    assert session.state.result.utterances[1].text == "Второй исправленный ответ."
    assert session.original_utterance_text(1) == "Второй ответ."
    assert "Второй исправленный ответ." in session.state.transcript_text
    assert session.state.result.full_text == "Первый ответ. Второй исправленный ответ."
    session.correct_utterance(1, "Второй ответ.")
    assert session.original_utterance_text(1) is None
    assert "source_corrections" not in session.state.result.metadata
    session.state.processed_text = "Уже обработано."
    with pytest.raises(ValueError, match="обработанный"):
        session.correct_utterance(0, "Нельзя")


def test_source_deletion_preserves_audio_and_reindexes_corrections(
    session: backend.TranscriptionSession,
) -> None:
    """Deleting a reply updates exports and keeps corrections on the right reply."""
    _active_session(session)
    original = _result()
    session.correct_utterance(1, "Исправленный второй ответ.")

    session.correct_utterance(0, "")

    assert session.state.result.utterances == [
        Utterance("0:1", "Исправленный второй ответ.", 4000, 6500, channel=0)
    ]
    assert session.state.result.full_text == "Исправленный второй ответ."
    assert session.original_utterance_text(0) == "Второй ответ."
    assert session.state.result.raw_response == original.raw_response
    assert session.state.result.duration_ms == original.duration_ms
    saved = session.session_file
    session.load_session(saved)
    assert session.original_utterance_text(0) == "Второй ответ."
    assert "Первый ответ." not in session.export("txt", "transcript").read_text(
        encoding="utf-8"
    )

    session.correct_utterance(0, "")
    session.load_session(saved)

    assert session.state.result.utterances == []
    assert session.state.result.full_text == session.state.transcript_text == ""
    assert "source_corrections" not in session.state.result.metadata
    assert session.state.result.raw_response == original.raw_response


@pytest.mark.parametrize("index", [0, 1])
def test_processed_reply_deletion_is_saved_and_undoable(
    session: backend.TranscriptionSession, index: int
) -> None:
    """A deleted reply leaves no speaker label and is restored by undo."""
    _active_session(session)
    paragraphs = ["[Врач]: Первый ответ.", "[Пациент]: Второй ответ."]
    edited = "\n\n".join(paragraphs)
    session.state.processed_text = edited
    session.state.history = [
        backend.OperationHistoryItem("Правка", session.state.transcript_text, edited)
    ]

    session.correct_paragraph(index, "")
    session.load_session(session.session_file)

    assert session.state.processed_text == paragraphs[1 - index]
    assert session.state.history[-1].task_label == "Правки реплик (1)"
    assert session.state.history[-1].text_after == paragraphs[1 - index]
    assert (
        session.export("txt", "processed").read_text(encoding="utf-8")
        == (paragraphs[1 - index])
    )
    session.undo()
    assert session.state.processed_text == edited


def test_deleting_last_processed_reply_stays_empty_after_reload(
    session: backend.TranscriptionSession,
) -> None:
    """An empty editing result is retained without falling back to the source."""
    _active_session(session)
    edited = "[Врач]: Последний ответ."
    session.state.processed_text = edited
    session.state.history = [
        backend.OperationHistoryItem("Правка", session.state.transcript_text, edited)
    ]

    session.correct_paragraph(0, "")
    session.load_session(session.session_file)

    assert session.state.processed_text == ""
    assert session.state.history[-1].text_after == ""
    with pytest.raises(ValueError, match="обработанный"):
        session.correct_utterance(0, "Нельзя")
    session.undo()
    assert session.state.processed_text == edited


def test_corrections_of_edited_text_form_one_history_step(
    session: backend.TranscriptionSession,
) -> None:
    """Consecutive reply corrections are undone together."""
    _active_session(session)
    edited = "[Врач]: Первый ответ.\n\n[Пациент]: Второй ответ."
    session.state.processed_text = edited
    session.state.history = [
        backend.OperationHistoryItem("Правка", session.state.transcript_text, edited)
    ]

    session.correct_paragraph(0, "Первый исправленный ответ.")
    session.correct_paragraph(1, "Второй исправленный ответ.")

    assert session.state.processed_text == (
        "[Врач]: Первый исправленный ответ.\n\n[Пациент]: Второй исправленный ответ."
    )
    assert [item.task_label for item in session.state.history] == [
        "Правка",
        "Правки реплик (2)",
    ]
    session.undo()
    assert session.state.processed_text == edited
    with pytest.raises(ValueError, match="не найдена"):
        session.correct_paragraph(9, "Нет такой реплики")


def test_linked_recording_survives_save_and_reload(
    session: backend.TranscriptionSession, tmp_path: Path
) -> None:
    """The recording link is stored with the session for playback."""
    _active_session(session)
    recording = tmp_path / "interview.m4a"
    recording.write_bytes(b"audio")

    session.link_media(recording, "original")
    saved = session.save()
    reopened = backend.TranscriptionSession(
        sessions_root=saved.parent, legacy_sessions_root=tmp_path / "legacy"
    )
    reopened.load_session(saved / "session.json")

    assert reopened.state.media_path == str(recording)
    assert reopened.state.media_kind == "original"
    assert reopened.state.status == "Сессия открыта."
    assert reopened.session_file == saved / "session.json"
    with pytest.raises(ValueError, match="тип"):
        session.link_media(recording, "cloud")


def test_old_sessions_use_an_existing_source_file_for_playback(
    session: backend.TranscriptionSession, tmp_path: Path
) -> None:
    """Sessions saved before linking still find a recording that exists."""
    original_root = tmp_path / "original" / "workspace" / "sessions"
    source = _write_source(original_root)
    payload = json.loads((source / "session.json").read_text(encoding="utf-8"))
    recording = tmp_path / "source.wav"
    recording.write_bytes(b"audio")
    payload["audio_file"] = str(recording)
    (source / "session.json").write_text(
        json.dumps(payload, ensure_ascii=False), encoding="utf-8"
    )

    session.load_session(source / "session.json")

    assert session.state.media_path == str(recording)
    assert session.is_legacy
    assert "копией" in session.state.status
    assert str(source) not in session.state.status


def test_new_session_folders_have_readable_names(
    session: backend.TranscriptionSession,
) -> None:
    """Folder names carry seconds, not microseconds, and the source name."""
    _active_session(session)

    folder = session.save()

    assert re.fullmatch(r"\d{8}_\d{6}_source", folder.name)
    assert session.display_title() == "source.wav"
    entries = session.library_entries()
    assert [entry.title for entry in entries] == ["source.wav"]


def test_restart_restores_selected_session_instead_of_newest_recording(
    session: backend.TranscriptionSession, tmp_path: Path
) -> None:
    """An older interview keeps its history when a newer one-speaker clip exists."""
    source = _write_source(session.legacy_sessions_root)
    source = source.rename(source.with_name("20260101_090000_interview"))
    original = _snapshot(session.legacy_sessions_root)
    newer = session.sessions_root / "20261117_130000_clip" / "session.json"
    newer.parent.mkdir(parents=True)
    newer.write_text(
        json.dumps({"transcription_result": {"full_text": "Clip"}}),
        encoding="utf-8",
    )
    session.load_session(source / "session.json")

    restarted = backend.TranscriptionSession(
        sessions_root=session.sessions_root,
        legacy_sessions_root=session.legacy_sessions_root,
    )
    session.remember_session()
    entries = restarted.library_entries()
    assert entries[0].path == newer
    resumed = restarted.startup_path(entries)
    assert resumed == source / "session.json"
    restarted.load_session(resumed)
    assert restarted.state.history == session.state.history
    assert len(restarted.state.history) == 2
    assert restarted.state.processed_text == session.state.processed_text
    assert _snapshot(session.legacy_sessions_root) == original

    saved = restarted.save()
    assert restarted.startup_path(restarted.library_entries()) == saved / "session.json"
    marker = session.sessions_root.parent / "last_session.json"
    assert json.loads(marker.read_text(encoding="utf-8")) == {
        "root": "current",
        "directory": saved.name,
    }


@pytest.mark.parametrize(
    "marker",
    [
        "not json",
        "[]",
        "null",
        '{"root": "current", "directory": "deleted"}',
        '{"root": "current", "directory": "../outside"}',
        '{"root": [], "directory": "clip"}',
    ],
)
def test_invalid_resume_marker_does_not_hide_available_sessions(
    session: backend.TranscriptionSession, marker: str
) -> None:
    """A stale or damaged preference cannot prevent opening a valid session."""
    _active_session(session)
    saved = session.save()
    path = session.sessions_root.parent / "last_session.json"
    path.write_text(marker, encoding="utf-8")

    assert session.startup_path(session.library_entries()) == saved / "session.json"
    assert session.startup_path([]) is None


def test_unwritable_resume_marker_does_not_break_session_loading(
    session: backend.TranscriptionSession, monkeypatch, caplog
) -> None:
    """Reading an interview remains possible when only preferences are read-only."""
    source = _write_source(session.legacy_sessions_root)

    def cannot_write(*_args, **_kwargs) -> None:
        raise PermissionError("Read-only preference")

    monkeypatch.setattr(backend, "_write_json", cannot_write)
    session.load_session(source / "session.json")
    session.remember_session()

    assert session.state.result is not None
    assert len(session.state.history) == 2
    assert "Не удалось запомнить открытую сессию" in caplog.text
