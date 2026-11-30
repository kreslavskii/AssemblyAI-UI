"""Exercise UI events with NiceGUI's in-process user simulation."""

from __future__ import annotations

import asyncio
import json
import threading
import xml.etree.ElementTree as ET
from collections.abc import Callable
from dataclasses import asdict
from functools import partial
from pathlib import Path
from zipfile import ZipFile

import pytest
from nicegui import events, ui
from nicegui.elements.upload_files import SmallFileUpload
from nicegui.testing import user_simulation

from NiceGUI import app, backend
from src.asr.models import TranscriptionResult, Utterance
from src.postprocessor import PostProcessingResult


@pytest.fixture
def page_factory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Build real pages with isolated state and prohibit external mutations."""
    pages = []
    picks: list[str | None] = []

    def forbidden(*_args, **_kwargs):
        pytest.fail("UI tests must not call providers or save API keys")

    monkeypatch.setattr(backend, "transcribe_file", forbidden)
    monkeypatch.setattr(backend, "process_text", forbidden)
    monkeypatch.setattr(app, "save_api_keys", forbidden)

    def build():
        session = backend.TranscriptionSession(
            sessions_root=tmp_path / "trial" / "sessions",
            legacy_sessions_root=tmp_path / "source" / "sessions",
        )
        monkeypatch.setattr(session, "save", lambda: None)
        page = app.TranscriberPage(
            session,
            media_dir=tmp_path / "media",
            pick_file=lambda _initial: picks.pop(0) if picks else None,
            open_folder=lambda _folder: None,
        )
        page.build()
        for name, control in page.options.items():
            control.mark(name)
        page.context.mark("context")
        page.apply_button.mark("apply")
        page.keyterms.mark("keyterms")
        pages.append(page)

    return pages, build, picks


async def _eventually(predicate: Callable[[], bool]) -> None:
    async with asyncio.timeout(3):
        while not predicate():
            await asyncio.sleep(0.01)


def _with_result(page: app.TranscriberPage, text: str = "Расшифровка") -> None:
    page.session.state.result = TranscriptionResult(text)
    page.session.state.transcript_text = text


def _interview(page: app.TranscriberPage) -> None:
    result = TranscriptionResult(
        "Первый ответ. Второй ответ. Третий ответ.",
        utterances=[
            Utterance("A", "Первый ответ.", 0, 1000),
            Utterance("B", "Второй ответ.", 1000, 2000),
            Utterance("C", "Третий ответ.", 2000, 3000),
        ],
    )
    page.session.state.result = result
    page.session.state.transcript_text = page.session._transcript_display()


async def test_selector_offers_only_individual_models(page_factory) -> None:
    """Only individual models are selectable; Universal-2 remains the default."""
    pages, build, _picks = page_factory
    async with user_simulation(root=build) as user:
        await user.open("/")
        model = pages[-1].options["model_label"]
        assert model.value == "Universal-2"
        assert list(model.options) == [
            "Assembly STT-3.7",
            "Universal-2",
            "Nova-3",
        ]
        for label in model.options:
            user.find("model_label").trigger(
                "update:modelValue", {"value": model.options.index(label)}
            )
            assert model.value == label


async def test_each_page_has_independent_state_and_editable_fields(page_factory):
    pages, build, _picks = page_factory
    async with user_simulation(root=build) as user:
        await user.open("/")
        first = pages[-1]
        _with_result(first)
        first.session.state.processed_text = "Обработка"
        with user:
            first.refresh_state()
        user.find("context").type("Медицинское интервью")
        user.find("keyterms").type("протез, Иван Петров")
        user.find("Редактировать текстом").click()
        await _eventually(lambda: first.edit_mode)
        user.find("processed").type(" и ручная правка первой страницы")
        await _eventually(lambda: "ручная" in first.session.state.processed_text)

        await user.open("/")
        second = pages[-1]
        assert first is not second
        assert first.session is not second.session
        assert first.session.state.context_prompt == "Медицинское интервью"
        assert first.session.state.keyterms_prompt == "протез, Иван Петров"
        assert "ручная правка первой страницы" in first.session.state.processed_text
        assert second.session.state.context_prompt == ""
        assert second.session.state.keyterms_prompt == ""
        assert second.session.state.processed_text == ""
        assert second.context.value in (None, "")


async def test_editing_fields_changes_memory_without_autosaving(
    page_factory,
    monkeypatch: pytest.MonkeyPatch,
):
    pages, build, _picks = page_factory
    async with user_simulation(root=build) as user:
        await user.open("/")
        page = pages[-1]
        _with_result(page)
        page.session.state.processed_text = "Обработка"
        page.session.state.session_id = "opened-session"
        with user:
            page.refresh_state()
        writes = []
        monkeypatch.setattr(page.session, "save", lambda: writes.append("save"))

        user.find("context").type("Новый контекст")
        user.find("keyterms").type("имя, термин")
        user.find("Редактировать текстом").click()
        await _eventually(lambda: page.edit_mode)
        user.find("processed").type(" с правкой")

        await _eventually(lambda: page.session.state.processed_text.endswith("правкой"))
        assert page.session.state.context_prompt == "Новый контекст"
        assert page.session.state.keyterms_prompt == "имя, термин"
        assert writes == []
        assert not page.busy
        await user.should_see("есть несохранённые изменения")
        user.find("Сохранить").click()
        await _eventually(lambda: bool(writes) and not page.busy)
        assert writes == ["save"]
        assert not page.dirty


async def test_uploading_next_file_preserves_current_session_audio_metadata(
    page_factory,
    monkeypatch: pytest.MonkeyPatch,
):
    pages, build, _picks = page_factory
    async with user_simulation(root=build) as user:
        await user.open("/")
        page = pages[-1]
        page.session.state.session_id = "session-A"
        page.session.state.audio_file = "source-A.wav"
        _with_result(page, "Расшифровка A")
        writes = []
        monkeypatch.setattr(
            page.session,
            "save",
            lambda: writes.append(page.session.state.audio_file),
        )
        uploaded = SmallFileUpload(
            name=r"C:\fakepath\new-source-B.wav",
            content_type="audio/wav",
            _data=b"fake media bytes",
        )
        with user:
            await page.upload(
                events.UploadEventArguments(
                    sender=page.uploader,
                    client=user.client,
                    file=uploaded,
                )
            )
        pending = Path(page.pending_audio_file)
        assert pending.name == "new-source-B.wav"
        assert pending.read_bytes() == b"fake media bytes"
        assert pending.is_relative_to(page.media_dir)
        assert page.pending_kind == "cache"
        assert page.session.state.audio_file == "source-A.wav"
        assert page.session.state.result.full_text == "Расшифровка A"
        assert writes == []
        with user:
            await page.save()
        assert writes == ["source-A.wav"]
        calls = []
        monkeypatch.setattr(
            page.session,
            "transcribe",
            lambda options: calls.append(options),
        )
        user.find("Распознать").click()
        await _eventually(lambda: bool(calls) and not page.busy)
        assert calls[0]["audio_file"] == str(pending)
        assert calls[0]["media_kind"] == "cache"
        page.cleanup()
        assert not pending.exists()


async def test_native_choice_uses_the_original_file_without_copying(
    page_factory, tmp_path
):
    """A file chosen in the system dialog is used in place."""
    pages, build, picks = page_factory
    recording = tmp_path / "records" / "Интервью.m4a"
    recording.parent.mkdir()
    recording.write_bytes(b"audio")
    picks.append(str(recording))
    async with user_simulation(root=build) as user:
        await user.open("/")
        page = pages[-1]
        with user:
            await page.pick_file()
        assert page.pending_audio_file == str(recording)
        assert page.pending_kind == "original"
        assert page.last_dir == str(recording.parent)
        await user.should_see("исходный файл")
        assert not (tmp_path / "media").exists()
        page.cleanup()
        assert recording.exists()


async def test_transcribe_without_file_explains_instead_of_staying_silent(page_factory):
    """An unavailable action looks inactive and explains itself on click."""
    pages, build, _picks = page_factory
    async with user_simulation(root=build) as user:
        await user.open("/")
        page = pages[-1]
        assert "soft-disabled" in page.transcribe_button.classes
        user.find("Распознать").click()
        await user.should_see("Сначала добавьте запись")
        assert not page.busy


async def test_nova_preserves_context_and_has_provider_specific_controls(page_factory):
    pages, build, _picks = page_factory
    async with user_simulation(root=build) as user:
        await user.open("/")
        page = pages[-1]
        user.find("context").type("Контекст для постобработки")
        user.find("keyterms").type("имя, термин")
        user.find("disfluencies").click()
        model = page.options["model_label"]
        user.find("model_label").trigger(
            "update:modelValue", {"value": model.options.index("Nova-3")}
        )

        assert page.options["model_label"].value == "Nova-3"
        assert page.options["filter_profanity"].enabled
        assert not page.options["disfluencies"].enabled
        assert page.options["disfluencies"].value is False
        assert page.context.enabled
        assert page.context.value == "Контекст для постобработки"
        assert page.keyterms.value == "имя, термин"
        assert page.nova_panel.visible
        assert "Многоязычный (Nova-3)" in page.options["language_label"].options
        assert not page.options["improved_diarization"].enabled

        user.find("model_label").trigger(
            "update:modelValue", {"value": model.options.index("Universal-2")}
        )
        assert page.options["disfluencies"].enabled
        assert page.options["filter_profanity"].enabled
        assert page.context.value == "Контекст для постобработки"
        assert not page.nova_panel.visible
        assert "Многоязычный (Nova-3)" not in page.options["language_label"].options


async def test_multichannel_clears_precompression_without_reenabling_it(page_factory):
    pages, build, _picks = page_factory
    async with user_simulation(root=build) as user:
        await user.open("/")
        page = pages[-1]
        user.find("precompression").click()
        assert page.options["precompression"].value is True
        user.find("multichannel").click()
        assert page.options["precompression"].value is False
        assert not page.options["precompression"].enabled
        user.find("precompression").click()
        assert page.options["precompression"].value is False
        user.find("multichannel").click()
        assert page.options["precompression"].enabled
        assert page.options["precompression"].value is False


async def test_busy_operation_runs_in_worker_and_rejects_concurrent_mutation(
    page_factory,
    monkeypatch: pytest.MonkeyPatch,
):
    pages, build, _picks = page_factory
    async with user_simulation(root=build) as user:
        await user.open("/")
        page = pages[-1]
        page.pending_audio_file = "source.wav"
        started = threading.Event()
        release = threading.Event()
        calls = []
        ui_thread = threading.get_ident()

        def transcribe(options):
            calls.append((threading.get_ident(), options))
            started.set()
            if not release.wait(3):
                raise TimeoutError("Test did not release fake transcription")
            page.session.state.result = TranscriptionResult("Готовая расшифровка")
            page.session.state.transcript_text = "Готовая расшифровка"

        monkeypatch.setattr(page.session, "transcribe", transcribe)
        user.find("Распознать").click()
        try:
            await _eventually(started.is_set)
            assert page.busy
            await user.should_see("Распознавание · Universal-2")
            assert all(not control.enabled for control in page.controls)
            assert page.processed.props.get("readonly") is True
            assert calls[0][0] != ui_thread
            with user:
                result = await page.perform(
                    "Вторая операция",
                    lambda: calls.append(None),
                )
            assert result is app._FAILED
            assert len(calls) == 1
            user.find("Помощь").click()
            await user.should_see("Начало работы")
        finally:
            release.set()
        await _eventually(lambda: not page.busy)
        assert page.transcribe_button.enabled
        assert not page.processed.props.get("readonly")
        await user.should_see("Готовая расшифровка")
        await user.should_see("Распознавание: готово")


@pytest.mark.parametrize(
    "error",
    [ValueError("Выберите файл"), RuntimeError("offline")],
)
async def test_operation_error_leaves_ui_usable_and_next_action_succeeds(
    page_factory,
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
):
    pages, build, _picks = page_factory
    async with user_simulation(root=build) as user:
        await user.open("/")
        page = pages[-1]
        page.pending_audio_file = "source.wav"
        calls = []

        def failing(_options):
            calls.append("failed")
            raise error

        monkeypatch.setattr(page.session, "transcribe", failing)
        user.find("Распознать").click()
        await _eventually(lambda: bool(calls) and not page.busy)
        if isinstance(error, ValueError):
            await user.should_see("Выберите файл")
        else:
            await user.should_see("Не удалось завершить операцию")
        assert page.transcribe_button.enabled
        assert page.options["model_label"].enabled
        assert page.session.state.result is None

        def success(_options):
            calls.append("succeeded")
            page.session.state.result = TranscriptionResult("Успешная попытка")
            page.session.state.transcript_text = "Успешная попытка"

        monkeypatch.setattr(page.session, "transcribe", success)
        user.find("Распознать").click()
        await _eventually(lambda: len(calls) == 2 and not page.busy)
        await user.should_see("Успешная попытка")
        assert page.transcribe_button.enabled


async def test_processing_error_shows_reason_and_preserves_work(
    page_factory,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    pages, build, _picks = page_factory
    async with user_simulation(root=build) as user:
        await user.open("/")
        page = pages[-1]
        _with_result(page, "Исходная расшифровка")
        page.session.state.processed_text = "Сохранённая правка"
        history_item = backend.OperationHistoryItem(
            "Правка",
            "Исходная расшифровка",
            "Сохранённая правка",
        )
        page.session.state.history = [history_item]
        with user:
            page.refresh_state()
        calls = []

        def unavailable(text, task, **_options):
            calls.append(text)
            return PostProcessingResult(
                text,
                "",
                task,
                success=False,
                error_message="Нет ответа от сервиса постобработки",
            )

        monkeypatch.setattr(backend, "process_text", unavailable)
        user.find("apply").click()
        await _eventually(lambda: bool(calls) and not page.busy)

        await user.should_see("Ошибка обработки: Нет ответа от сервиса постобработки")
        assert page.notice.notification.message == (
            "Ошибка обработки: Нет ответа от сервиса постобработки"
        )
        assert page.session.state.processed_text == "Сохранённая правка"
        assert page.processed.value == "Сохранённая правка"
        assert page.session.state.history == [history_item]
        assert page.transcribe_button.enabled
        assert not page.busy
        assert not [record for record in caplog.records if record.levelname == "ERROR"]

        def success(text, task, **_options):
            calls.append(text)
            return PostProcessingResult(text, "Новая правка", task, success=True)

        monkeypatch.setattr(backend, "process_text", success)
        user.find("apply").click()
        await _eventually(lambda: len(calls) == 2 and not page.busy)
        assert page.view == "review"
        user.find("Принять все").click()
        await _eventually(lambda: page.view == "text")
        await user.should_see("Новая правка")


async def test_failed_async_upload_keeps_previous_file_and_recovers(
    page_factory,
    monkeypatch: pytest.MonkeyPatch,
):
    pages, build, _picks = page_factory
    async with user_simulation(root=build) as user:
        await user.open("/")
        page = pages[-1]
        page.session.state.audio_file = "current-session.wav"
        _with_result(page, "Текущая расшифровка")
        original_result = page.session.state.result
        with user:
            await page.upload(
                events.UploadEventArguments(
                    sender=page.uploader,
                    client=user.client,
                    file=SmallFileUpload("pending-A.wav", "audio/wav", b"file A"),
                )
            )
        original_pending = Path(page.pending_audio_file)
        started = asyncio.Event()
        release = asyncio.Event()
        failed_targets = []
        transcriptions = []
        monkeypatch.setattr(
            page.session,
            "transcribe",
            lambda options: transcriptions.append(options),
        )
        failing_file = SmallFileUpload("pending-B.wav", "audio/wav", b"file B")

        async def fail_after_partial_write(path):
            failed_targets.append(Path(path))
            Path(path).write_bytes(b"partial upload")
            started.set()
            await release.wait()
            raise OSError("No free disk space")

        monkeypatch.setattr(failing_file, "save", fail_after_partial_write)
        with user:
            upload_task = asyncio.create_task(
                page.upload(
                    events.UploadEventArguments(
                        sender=page.uploader,
                        client=user.client,
                        file=failing_file,
                    )
                )
            )
        try:
            await asyncio.wait_for(started.wait(), timeout=3)
            assert page.busy
            assert not page.uploader.enabled
            assert not page.transcribe_button.enabled
            assert page.pending_audio_file == str(original_pending)
            user.find("Распознать").click()
            assert transcriptions == []
        finally:
            release.set()
            await upload_task
        assert not page.busy
        assert page.uploader.enabled
        assert page.transcribe_button.enabled
        assert page.pending_audio_file == str(original_pending)
        assert original_pending.read_bytes() == b"file A"
        assert page.session.state.audio_file == "current-session.wav"
        assert page.session.state.result is original_result
        assert not failed_targets[0].parent.exists()
        await user.should_see("Не удалось сохранить загруженный файл.")

        with user:
            await page.upload(
                events.UploadEventArguments(
                    sender=page.uploader,
                    client=user.client,
                    file=SmallFileUpload("pending-C.wav", "audio/wav", b"file C"),
                )
            )
        assert Path(page.pending_audio_file).read_bytes() == b"file C"
        assert not original_pending.exists()
        assert page.session.state.audio_file == "current-session.wav"
        assert page.session.state.result is original_result
        assert not page.busy
        page.cleanup()


async def test_export_suggests_processed_text_and_uses_the_chosen_source(
    page_factory,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    """The source is explicit; the default is the processed text."""
    pages, build, _picks = page_factory
    async with user_simulation(root=build) as user:
        await user.open("/")
        page = pages[-1]
        _with_result(page)
        page.session.state.processed_text = "Обработка"
        page.session.state.artifact_text = "Реферат"
        with user:
            page.refresh_state()
        exported = tmp_path / "export.txt"
        exported.write_text("x", encoding="utf-8")
        calls = []
        monkeypatch.setattr(
            page.session,
            "export",
            lambda fmt, source: calls.append((fmt, source)) or exported,
        )
        with user:
            await page.open_export()
        assert page.export_source.value == "processed"
        assert set(page.export_source.options) == {
            "transcript",
            "processed",
            "artifact",
        }
        page.export_source.set_value("artifact")
        with user:
            await page.download("txt")
            await page.open_export()
        assert calls == [("txt", "artifact")]
        assert page.export_source.value == "artifact"
        page.session.state.session_id = "20261030_164200_интервью_с_гостем"
        assert page._download_name("interview_docx", "processed") == (
            "интервью_с_гостем (стенограмма, обработка).docx"
        )
        page.session.state.audio_file = r"C:\Записи\Интервью Иванова.m4a"
        assert page._download_name("srt", "transcript") == (
            "Интервью Иванова (субтитры).srt"
        )
        assert (
            page._download_name("txt", "artifact") == "Интервью Иванова (реферат).txt"
        )


@pytest.mark.parametrize("fmt", ["txt", "docx"])
async def test_manual_summary_export_keeps_entire_document_without_switching_view(
    page_factory, monkeypatch: pytest.MonkeyPatch, fmt: str
) -> None:
    """The explicitly selected summary is exported in full from the text view."""
    pages, build, _picks = page_factory
    async with user_simulation(root=build) as user:
        await user.open("/")
        page = pages[-1]
        _with_result(page)
        state = page.session.state
        state.processed_text = "Полная обработанная расшифровка."
        summary = (
            "## Итоги\n\nТема первая.\n\nТема вторая.\n\n- Вывод один.\n- Вывод два."
        )
        state.artifact_text = summary
        state.history = [
            backend.OperationHistoryItem(
                "Корректура", state.transcript_text, state.processed_text
            ),
            backend.OperationHistoryItem(
                "Экстракция главного",
                state.processed_text,
                state.artifact_text,
                kind="artifact",
            ),
        ]
        monkeypatch.setattr(
            page.session,
            "save",
            partial(backend.TranscriptionSession.save, page.session),
        )
        with user:
            page.refresh_state()
            await page.open_export()
            page.export_source.set_value("artifact")
        assert page.view == "text"
        assert page.export_source.value == "artifact"
        with user:
            await page.download(fmt)
        directory = page.session.session_file.parent
        exported = directory / "exports" / f"artifact.{fmt}"
        if fmt == "txt":
            assert exported.read_text(encoding="utf-8") == summary
        else:
            with ZipFile(exported) as archive:
                document = ET.fromstring(archive.read("word/document.xml"))
            text = "".join(
                node.text or ""
                for node in document.iter(
                    "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}t"
                )
            )
            for expected in [
                "Итоги",
                "Тема первая.",
                "Тема вторая.",
                "Вывод один.",
                "Вывод два.",
            ]:
                assert expected in text
            assert state.processed_text not in text
        reloaded = backend.TranscriptionSession(
            sessions_root=page.session.sessions_root
        )
        reloaded.load_session(page.session.session_file)
        assert reloaded.state.artifact_text == summary
        assert reloaded.state.processed_text == "Полная обработанная расшифровка."


@pytest.mark.parametrize("extraction", [False, True])
async def test_new_processing_result_replaces_stale_export_choice(
    page_factory, monkeypatch: pytest.MonkeyPatch, extraction: bool
) -> None:
    """The next export defaults to the new result, even after an earlier choice."""
    pages, build, _picks = page_factory
    async with user_simulation(root=build) as user:
        await user.open("/")
        page = pages[-1]
        _with_result(page)
        page.session.state.processed_text = "Исправленный текст."
        with user:
            page.refresh_state()
            await page.open_export()
            page.export_source.set_value("transcript")
        assert page.export_choice == "transcript"
        label = next(
            label
            for label, task in backend.get_available_tasks()
            if (task == backend.PostProcessingTask.SRBS_EXTRACTION) == extraction
        )
        monkeypatch.setattr(
            backend,
            "process_text",
            lambda text, task, **_kwargs: PostProcessingResult(
                text, "Новый результат.", task, True
            ),
        )
        with user:
            page.task.set_value(label)
            await page.postprocess()
            await page.open_export()
        assert page.export_source.value == ("artifact" if extraction else "processed")


async def test_export_choice_follows_switch_between_text_and_summary(
    page_factory,
) -> None:
    """A deliberate menu choice persists until the displayed document changes."""
    pages, build, _picks = page_factory
    async with user_simulation(root=build) as user:
        await user.open("/")
        page = pages[-1]
        _with_result(page)
        page.session.state.processed_text = "Обработка."
        page.session.state.artifact_text = "Реферат."
        with user:
            page.refresh_state()
            await page.open_export()
            page.export_source.set_value("transcript")
            page.change_view("artifact")
            await page.open_export()
        assert page.export_source.value == "artifact"
        with user:
            page.export_source.set_value("processed")
            await page.open_export()
        assert page.export_source.value == "processed"
        with user:
            page.export_source.set_value("artifact")
            page.change_view("text")
            await page.open_export()
        assert page.export_source.value == "processed"


async def test_summary_view_exists_only_when_there_is_a_summary(page_factory):
    """An empty summary takes no space."""
    pages, build, _picks = page_factory
    async with user_simulation(root=build) as user:
        await user.open("/")
        page = pages[-1]
        _with_result(page)
        with user:
            page.refresh_state()
        assert "artifact" not in page.view_toggle.options
        assert not page.artifact_pane.visible
        page.session.state.artifact_text = "Главное"
        with user:
            page.refresh_state()
            page.change_view("artifact")
        assert "artifact" in page.view_toggle.options
        assert page.artifact_pane.visible
        assert not page.source_pane.visible


async def test_review_rejects_one_change_and_accept_all_finishes(
    page_factory,
    monkeypatch: pytest.MonkeyPatch,
):
    """Each LLM change can be rejected; the rest are accepted together."""
    pages, build, _picks = page_factory
    async with user_simulation(root=build) as user:
        await user.open("/")
        page = pages[-1]
        _with_result(page, "раз два три. четыре пять.")
        with user:
            page.refresh_state()

        def edit(text, task, **_options):
            return PostProcessingResult(text, "раз ДВА три. четыре ПЯТЬ.", task, True)

        monkeypatch.setattr(backend, "process_text", edit)
        user.find("apply").click()
        await _eventually(lambda: page.review is not None and not page.busy)
        assert page.view == "review"
        assert page.review.pending == 2
        with user:
            await page._review_event(
                events.GenericEventArguments(
                    sender=page.review_view,
                    client=user.client,
                    args={"act": "reject", "hunk": 0},
                )
            )
        assert page.session.state.processed_text == "раз два три. четыре ПЯТЬ."
        assert page.session.state.history[-1].text_after == "раз два три. четыре ПЯТЬ."
        assert page.review.pending == 1
        user.find("Принять все").click()
        await _eventually(lambda: page.review is None)
        assert page.view == "text"
        assert page.session.state.processed_text == "раз два три. четыре ПЯТЬ."


async def test_history_step_returns_to_earlier_result(page_factory):
    """Returning to a step keeps it and drops later steps."""
    pages, build, _picks = page_factory
    async with user_simulation(root=build) as user:
        await user.open("/")
        page = pages[-1]
        _with_result(page, "Исходник")
        state = page.session.state
        state.history = [
            backend.OperationHistoryItem("Первый", "Исходник", "Версия 1"),
            backend.OperationHistoryItem("Второй", "Версия 1", "Версия 2"),
        ]
        state.processed_text = "Версия 2"
        with user:
            page.refresh_state()
            await page.open_step(0)
        await user.should_see("Вернуться к этому шагу")
        with user:
            await page.revert_to(0)
        assert [item.task_label for item in state.history] == ["Первый"]
        assert state.processed_text == "Версия 1"


async def test_speakers_panel_matches_recognised_speakers_and_numbers_roles(
    page_factory,
    monkeypatch: pytest.MonkeyPatch,
):
    """One field per speaker; a repeated role gets a number."""
    pages, build, _picks = page_factory
    async with user_simulation(root=build) as user:
        await user.open("/")
        page = pages[-1]
        page.pending_audio_file = "source.wav"

        def transcribe(_options):
            _interview(page)

        monkeypatch.setattr(page.session, "transcribe", transcribe)
        user.find("Распознать").click()
        await _eventually(
            lambda: page.session.state.result is not None and not page.busy
        )
        assert list(page.speaker_fields) == ["A", "B", "C"]
        assert page.speakers_expansion.value is True
        page.fill_role("A", "Интервьюер")
        page.fill_role("B", "Респондент")
        page.fill_role("C", "Респондент")
        assert [field.value for field in page.speaker_fields.values()] == [
            "Интервьюер",
            "Респондент",
            "Респондент 2",
        ]


@pytest.mark.parametrize("existing_result", [False, True])
async def test_exact_count_adds_name_fields_and_preserves_drafts(
    page_factory, existing_result: bool
) -> None:
    """Names can be prepared before recognition or beside a one-speaker result."""
    pages, build, _picks = page_factory
    async with user_simulation(root=build) as user:
        await user.open("/")
        page = pages[-1]
        with user:
            if existing_result:
                page.session.state.result = TranscriptionResult(
                    "Первый ответ.",
                    utterances=[Utterance("A", "Первый ответ.", 0, 1000)],
                )
                page.refresh_state()
            page.options["speakers"].set_value(2)
        assert list(page.speaker_fields) == ["A", "B"]
        assert page.speakers_expansion.visible
        assert page.speakers_expansion.value
        with user:
            page.fill_role("A", "Интервьюер")
            page.fill_role("B", "Респондент")
            page.options["speakers"].set_value(3)
        assert [field.value for field in page.speaker_fields.values()] == [
            "Интервьюер",
            "Респондент",
            "",
        ]
        with user:
            page.options["speakers"].set_value(1)
        assert list(page.speaker_fields) == ["A"]
        with user:
            page.options["speakers"].set_value(0)
        assert list(page.speaker_fields) == (["A"] if existing_result else [])
        with user:
            page.options["speakers"].set_value(2)
            page.refresh_state()
        assert [field.value for field in page.speaker_fields.values()] == [
            "Интервьюер",
            "Респондент",
        ]


async def test_prepared_names_are_applied_by_new_recognition(
    page_factory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The real page/backend path keeps names through a fresh provider result."""
    pages, build, _picks = page_factory
    async with user_simulation(root=build) as user:
        await user.open("/")
        page = pages[-1]
        with user:
            page.options["speakers"].set_value(2)
            page.fill_role("A", "Интервьюер")
            page.fill_role("B", "Респондент")
        monkeypatch.setattr(
            backend,
            "transcribe_file",
            lambda *_args, **_kwargs: TranscriptionResult(
                "Первый ответ. Второй ответ.",
                utterances=[
                    Utterance("A", "Первый ответ.", 0, 1000),
                    Utterance("B", "Второй ответ.", 1000, 2000),
                ],
            ),
        )
        page.pending_audio_file = "source.wav"
        with user:
            await page.transcribe()
        assert page.session.state.speaker_mapping == {
            "A": "Интервьюер",
            "B": "Респондент",
        }
        assert "[Респондент]: Второй ответ." in page.session.state.transcript_text
        assert [field.value for field in page.speaker_fields.values()] == [
            "Интервьюер",
            "Респондент",
        ]
        with user:
            await page.new_session()
        assert list(page.speaker_fields) == ["A", "B"]
        assert all(not field.value for field in page.speaker_fields.values())


async def test_decreasing_count_keeps_recognised_speakers(page_factory) -> None:
    """A smaller next-run count must not remove existing names or voices."""
    pages, build, _picks = page_factory
    async with user_simulation(root=build) as user:
        await user.open("/")
        page = pages[-1]
        with user:
            _interview(page)
            page.refresh_state()
            page.fill_role("C", "Респондент")
            page.options["speakers"].set_value(1)
        assert list(page.speaker_fields) == ["A", "B", "C"]
        assert page.speaker_fields["C"].value == "Респондент"
        assert len(page.session.state.result.utterances) == 3


async def test_opening_another_session_clears_prepared_names(
    page_factory, tmp_path: Path
) -> None:
    """Draft names belong to the current session, not every later opened file."""
    pages, build, _picks = page_factory
    saved = tmp_path / "session.json"
    saved.write_text(
        json.dumps(
            {
                "transcription_result": asdict(
                    TranscriptionResult(
                        "Другая запись.",
                        utterances=[Utterance("A", "Другая запись.", 0, 1000)],
                    )
                ),
                "speaker_mapping": {"A": "Другое имя"},
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    original = saved.read_bytes()
    async with user_simulation(root=build) as user:
        await user.open("/")
        page = pages[-1]
        with user:
            page.options["speakers"].set_value(2)
            page.fill_role("A", "Интервьюер")
            page.fill_role("B", "Респондент")
            await page.load_path(saved)
        assert [field.value for field in page.speaker_fields.values()] == [
            "Другое имя",
            "",
        ]
        assert saved.read_bytes() == original


async def test_replies_are_corrected_in_source_then_in_processed_text(
    page_factory,
    monkeypatch: pytest.MonkeyPatch,
):
    """Before processing the source is editable, afterwards the processed text."""
    pages, build, _picks = page_factory
    async with user_simulation(root=build) as user:
        await user.open("/")
        page = pages[-1]
        _interview(page)
        with user:
            page.refresh_state()
        assert 'data-act="edit"' in page.source_view.content
        assert 'data-act="edit"' not in page.processed_view.content
        assert 'data-act="play"' not in page.source_view.content

        page.session.state.processed_text = "[Speaker A]: Первый ответ."
        page.player_ready = True
        with user:
            page.refresh_state()
        assert 'data-act="edit"' not in page.source_view.content
        assert 'data-act="edit"' in page.processed_view.content
        assert 'data-act="play"' in page.processed_view.content

        corrections = []
        monkeypatch.setattr(
            page.session,
            "correct_paragraph",
            lambda index, text: corrections.append((index, text)),
        )
        with user:
            page.open_segment_editor("processed", 0)
        await user.should_see("Прослушать")
        user.find("Сохранить").click()
        await _eventually(lambda: bool(corrections) and not page.busy)
        assert corrections == [(0, "Первый ответ.")]


@pytest.mark.parametrize("side", ["source", "processed"])
async def test_reply_editor_deletes_whole_reply_and_saves_it(
    page_factory, monkeypatch: pytest.MonkeyPatch, side: str
) -> None:
    """The dialog deletes a reply while keeping the remaining replies playable."""
    pages, build, _picks = page_factory
    async with user_simulation(root=build) as user:
        await user.open("/")
        page = pages[-1]
        monkeypatch.setattr(
            page.session,
            "save",
            partial(backend.TranscriptionSession.save, page.session),
        )
        with user:
            _interview(page)
            if side == "processed":
                page.session.state.processed_text = page.session.state.transcript_text
                page.session.state.history = [
                    backend.OperationHistoryItem(
                        "Правка",
                        page.session.state.transcript_text,
                        page.session.state.processed_text,
                    )
                ]
            page.player_ready = True
            page.refresh_state()
            page.open_segment_editor(side, 1)
        await user.should_see("Удалить реплику")
        user.find("Удалить реплику").click()
        await _eventually(
            lambda: page.session.session_file is not None and not page.busy
        )
        view = page.source_view if side == "source" else page.processed_view
        assert "Второй ответ." not in view.content
        assert "Первый ответ." in view.content
        assert "Третий ответ." in view.content
        assert view.content.count('data-act="play"') == 2
        remaining = (
            page._source_segments() if side == "source" else page._edit_segments()
        )
        assert [(item.start_ms, item.end_ms) for item in remaining] == [
            (0, 1000),
            (2000, 3000),
        ]
        with user:
            await page.load_path(page.session.session_file)
        assert "Второй ответ." not in view.content
        if side == "processed":
            with user:
                await page.undo()
            assert "Второй ответ." in page.processed_view.content


async def test_library_groups_runs_and_opens_a_session(
    page_factory, tmp_path: Path, caplog
):
    """Repeated runs of a file are grouped; a click opens the run."""
    pages, build, _picks = page_factory
    root = tmp_path / "trial" / "sessions"
    for name in (
        "20261030_164200_интервью",
        "20261030_174200_интервью",
        "20261031_090000_интервью",
    ):
        folder = root / name
        folder.mkdir(parents=True)
        payload = {
            "session_id": name,
            "transcription_result": asdict(TranscriptionResult(f"Текст {name[:8]}")),
            "precompression": {
                "requested": True,
                "applied": "174200" in name,
                "preset": "m18",
            },
            "history": [{"task_label": "Удаление повторов"}],
        }
        (folder / "session.json").write_text(
            json.dumps(payload, ensure_ascii=False), encoding="utf-8"
        )
    async with user_simulation(root=build) as user:
        await user.open("/")
        page = pages[-1]
        with user:
            await page.refresh_library()
        headers = [
            (element.text, element.props.get("caption", ""))
            for element in page.library_list.descendants()
            if isinstance(element, ui.expansion)
        ]
        assert sorted(headers) == [
            ("30.10.2026", "интервью"),
            ("31.10.2026", "интервью"),
        ]
        with user:
            page.sessions_expansion.open()
            next(
                element
                for element in page.library_list.descendants()
                if isinstance(element, ui.expansion) and element.text == "30.10.2026"
            ).open()
        await user.should_see("17:42 · Предкомпрессия m18 · Удаление повторов")
        await user.should_see("16:42 · Удаление повторов")
        entry = next(
            e for e in page.entries if e.path.parent.name.startswith("20261030_1742")
        )
        row = next(
            element
            for element in page.library_list.descendants()
            if isinstance(element, ui.item)
            and any(
                isinstance(label, ui.item_label) and label.text.startswith("17:42")
                for label in element.descendants()
            )
        )
        row.mark("run-1742")
        user.find("run-1742").click()
        await _eventually(
            lambda: page.session.session_file == entry.path and not page.busy
        )
        assert page.session.session_file == entry.path
        assert page.session.state.result.full_text == "Текст 20261030"
        assert page.session.display_title() == "интервью"
        await user.should_see("Текст 20261030")
        assert not [record for record in caplog.records if record.levelname == "ERROR"]


async def test_first_page_opens_before_slow_library_finishes(tmp_path, monkeypatch):
    """A cold disk scan exceeding the page timeout must not require a reload."""
    session = backend.TranscriptionSession(
        sessions_root=tmp_path / "trial", legacy_sessions_root=tmp_path / "legacy"
    )
    folder = tmp_path / "trial" / "20261104_152700_recording"
    folder.mkdir(parents=True)
    (folder / "session.json").write_text(
        json.dumps({"transcription_result": asdict(TranscriptionResult("Loaded"))}),
        encoding="utf-8",
    )
    started, release, loaded = threading.Event(), threading.Event(), threading.Event()
    scan = session.library_entries
    load = session.load_session

    def slow_scan():
        started.set()
        if not release.wait(8):
            raise TimeoutError("Test did not release the disk scan")
        return scan()

    def load_session(path):
        load(path)
        loaded.set()

    monkeypatch.setattr(session, "library_entries", slow_scan)
    monkeypatch.setattr(session, "load_session", load_session)
    monkeypatch.setattr(
        app,
        "TranscriberPage",
        partial(app.TranscriberPage, session, media_dir=tmp_path),
    )
    async with user_simulation(root=app.build_page) as user:
        try:
            await user.open("/")
            await _eventually(started.is_set)
            await asyncio.sleep(3.2)
            assert not loaded.is_set()
            await user.should_see("Распознать")
        finally:
            release.set()
        await _eventually(loaded.is_set)
        await user.should_see("Loaded")


async def test_cancelled_library_refresh_preserves_existing_entries(
    page_factory, monkeypatch
):
    """NiceGUI's cancellation sentinel must never become the session list."""
    pages, build, _picks = page_factory
    async with user_simulation(root=build) as user:
        await user.open("/")
        page = pages[-1]
        entries = page.entries

        async def cancelled(*_args):
            return None

        monkeypatch.setattr(app.run, "io_bound", cancelled)
        with user, pytest.raises(asyncio.CancelledError):
            await page.refresh_library()
        assert page.entries is entries


async def test_initial_page_restores_selected_history_and_two_speakers(
    page_factory, tmp_path: Path
):
    """Restore the selected interview instead of a newer clip without history."""
    pages, build, _picks = page_factory
    sessions = tmp_path / "trial" / "sessions"
    old = sessions / "20261101_090000_interview" / "session.json"
    newer = sessions / "20261108_090000_clip" / "session.json"
    before = "[Speaker A]: Первый ответ.\n\n[Speaker B]: Второй ответ."
    after = "[Speaker A]: Исправленный ответ.\n\n[Speaker B]: Второй ответ."
    old.parent.mkdir(parents=True)
    old.write_text(
        json.dumps(
            {
                "transcription_result": asdict(
                    TranscriptionResult(
                        "Первый ответ. Второй ответ.",
                        utterances=[
                            Utterance("A", "Первый ответ.", 0, 1000),
                            Utterance("B", "Второй ответ.", 1000, 2000),
                        ],
                    )
                ),
                "processed_text": after,
                "history": [
                    {
                        "task_label": "Корректура",
                        "text_before": before,
                        "text_after": after,
                        "timestamp": "09:01:00",
                        "kind": "edit",
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    newer.parent.mkdir(parents=True)
    newer.write_text(
        json.dumps(
            {
                "transcription_result": asdict(
                    TranscriptionResult(
                        "Clip",
                        utterances=[Utterance("A", "Clip", 0, 1000)],
                    )
                )
            }
        ),
        encoding="utf-8",
    )
    previous = backend.TranscriptionSession(
        sessions_root=sessions, legacy_sessions_root=tmp_path / "source" / "sessions"
    )
    previous.load_session(old)
    previous.remember_session()

    async with user_simulation(root=build) as user:
        await user.open("/")
        page = pages[-1]
        with user:
            await page.load_initial()
        assert page.session.session_file == old
        assert page.recognition_expansion.value
        assert page.context_expansion.value
        assert set(page.speaker_fields) == {"A", "B"}
        assert len(page.session.state.history) == 1
        assert page.session.state.processed_text == after
        await user.should_see("Корректура")
        await user.should_see("Исправленный ответ.")


@pytest.mark.parametrize("last_extraction", [False, True])
async def test_reloading_session_preserves_summary_without_switching_to_it(
    page_factory, tmp_path: Path, last_extraction: bool
) -> None:
    """Reload into text, retaining the summary in the selected session copy."""
    pages, build, _picks = page_factory
    sessions = tmp_path / "trial/sessions"
    legacy = tmp_path / "source/sessions"
    folder = "20261102_203121_interview"
    source = legacy / folder / "session.json"
    selected = sessions / folder / "session.json"
    before = "[Speaker A]: Ответ."
    after = "[Speaker A]: Исправленный ответ."
    summary = "Краткий реферат."
    payload = {
        "transcription_result": asdict(
            TranscriptionResult(
                "Ответ.", utterances=[Utterance("A", "Ответ.", 0, 1000)]
            )
        ),
        "processed_text": after,
        "history": [asdict(backend.OperationHistoryItem("Корректура", before, after))],
    }
    source.parent.mkdir(parents=True)
    source.write_text(json.dumps(payload), encoding="utf-8")
    original = source.read_bytes()
    payload["artifact_text"] = summary
    payload["history"].append(
        asdict(
            backend.OperationHistoryItem(
                "Экстракция главного", after, summary, kind="artifact"
            )
        )
    )
    if not last_extraction:
        payload["processed_text"] = "[Speaker A]: Новая правка."
        payload["history"].append(
            asdict(
                backend.OperationHistoryItem(
                    "Вторая корректура", after, payload["processed_text"]
                )
            )
        )
    selected.parent.mkdir(parents=True)
    selected.write_text(json.dumps(payload), encoding="utf-8")
    previous = backend.TranscriptionSession(
        sessions_root=sessions, legacy_sessions_root=legacy
    )
    previous.load_session(selected)
    previous.remember_session()

    async with user_simulation(root=build) as user:
        for _ in range(2):
            await user.open("/")
            page = pages[-1]
            with user:
                await page.load_initial()
                await page.open_export()
            assert page.session.session_file == selected
            assert page.artifact.value == summary
            assert not page.artifact_pane.visible
            assert page.view == "text"
            assert page.export_source.value == "processed"
            with user:
                page.change_view("artifact")
                await page.open_export()
            assert page.artifact_pane.visible
            assert page.export_source.value == "artifact"
            assert len(page.session.state.history) == (2 if last_extraction else 3)
        assert source.read_bytes() == original


async def test_comparison_is_built_off_the_ui_loop_and_cached(page_factory):
    """Long comparisons first show a placeholder, then the marked changes."""
    pages, build, _picks = page_factory
    async with user_simulation(root=build) as user:
        await user.open("/")
        page = pages[-1]
        _with_result(page, "раз два три")
        page.session.state.processed_text = "раз ДВА три"
        with user:
            page.refresh_state()
            page.change_view("compare")
        await _eventually(lambda: "diff-ins" in page.processed_view.content)
        assert "diff-del" in page.source_view.content
        cached = page._compare_cache
        with user:
            page.change_view("text")
            page.change_view("compare")
        assert page._compare_cache is cached
        assert "diff-ins" in page.processed_view.content


async def test_pending_edits_are_saved_before_a_new_run_replaces_them(
    page_factory,
    monkeypatch: pytest.MonkeyPatch,
):
    """Switching to another run is a stage that keeps manual edits."""
    pages, build, _picks = page_factory
    async with user_simulation(root=build) as user:
        await user.open("/")
        page = pages[-1]
        _with_result(page)
        page.pending_audio_file = "source.wav"
        with user:
            page.refresh_state()
        events_log = []
        monkeypatch.setattr(page.session, "save", lambda: events_log.append("save"))
        monkeypatch.setattr(
            page.session, "transcribe", lambda _options: events_log.append("run")
        )
        user.find("context").type("Новый контекст")
        await _eventually(lambda: page.dirty)
        user.find("Распознать").click()
        await _eventually(lambda: "run" in events_log and not page.busy)
        assert events_log == ["save", "run"]


async def test_settings_layout_and_sessions_stay_collapsed(page_factory):
    """Primary settings stay separate from the rarely used session library."""
    pages, build, _picks = page_factory
    async with user_simulation(root=build) as user:
        await user.open("/")
        page = pages[-1]
        assert page.context in page.processing_drawer.descendants()
        assert page.keyterms in page.processing_drawer.descendants()
        assert page.task in page.processing_drawer.descendants()
        assert page.library_list in page.processing_drawer.descendants()
        right = list(page.processing_drawer.descendants())
        assert right.index(page.context_expansion) < right.index(
            page.processing_section
        )
        left = list(page.settings_drawer.descendants())
        assert left.index(page.recognition_expansion) < left.index(
            page.speakers_expansion
        )
        assert left.index(page.speakers_expansion) < left.index(
            page.parameters_expansion
        )
        assert page.options["precompression"] in page.parameters_expansion.descendants()
        assert page.options["precompression"] not in page.recognition_card.descendants()
        assert page.nova_panel in page.parameters_expansion.descendants()
        assert page.transcribe_button.text == "Распознать"
        assert not any(
            isinstance(element, ui.button) and element.text == "Новая расшифровка"
            for element in page.sessions_expansion.descendants()
        )
        assert not page.sessions_expansion.value
        assert not page.task.props.get("label")
        assert page.recognition_expansion.value
        assert page.context_expansion.value
        with user:
            _interview(page)
            page.refresh_state()
        assert page.recognition_expansion.value
        assert page.context_expansion.value
        assert not page.sessions_expansion.value
        assert page.recognition_card in page.settings_drawer.descendants()
        with user:
            page.recognition_expansion.close()
            page.context_expansion.close()
            page.refresh_state()
        assert not page.recognition_expansion.value
        assert not page.context_expansion.value
        with user:
            await page.new_session()
        assert not page.sessions_expansion.value
        assert not page.context_expansion.value


async def test_speaker_shortcuts_have_no_transcript_samples(page_factory):
    """Only names and small role shortcuts appear in the speaker panel."""
    pages, build, _picks = page_factory
    async with user_simulation(root=build) as user:
        await user.open("/")
        page = pages[-1]
        with user:
            _interview(page)
            page.refresh_state()
        labels = [
            element.text
            for element in page.speaker_container.descendants()
            if isinstance(element, ui.label)
        ]
        assert labels == ["Интервьюер", "Респондент"] * 3
        assert not any(
            isinstance(element, ui.button)
            for element in page.speaker_container.descendants()
        )


async def test_loaded_recording_is_shown_consistently_in_selector_and_player(
    page_factory, tmp_path: Path
):
    """An available recording must not be described as missing or unselected."""
    pages, build, _picks = page_factory
    recording = tmp_path / "исходное_интервью.wav"
    recording.write_bytes(b"wave fixture")
    async with user_simulation(root=build) as user:
        await user.open("/")
        page = pages[-1]
        with user:
            _interview(page)
            page.session.state.audio_file = str(recording)
            page.session.state.media_path = str(recording)
            page.session.state.media_kind = "original"
            page.refresh_state()
            page._sync_pending_from_session()
            await page.refresh_player()
        assert page.title_label.text == recording.name
        assert page.drop_title.text == recording.name
        assert page.pending_audio_file == str(recording)
        assert page.player_ready
        assert page.player_box.visible
        assert not page.player_missing.visible
        assert "soft-disabled" not in page.transcribe_button.classes


async def test_only_real_current_media_decode_errors_trigger_conversion(
    page_factory, tmp_path, monkeypatch
):
    """Blank, old and network errors must never force a WAV through FFmpeg."""
    pages, build, _picks = page_factory
    recording = tmp_path / "recording.wav"
    recording.write_bytes(b"wav fixture")
    calls = []

    def convert(path, _cache, *, force=False):
        calls.append((path, force))
        return recording

    monkeypatch.setattr(app.media, "playable_path", convert)
    async with user_simulation(root=build) as user:
        await user.open("/")
        page = pages[-1]
        assert not page.player.props.get("src")
        with user:
            _interview(page)
            page.session.state.media_path = str(recording)
            page.refresh_state()
            await page.refresh_player()
            assert calls == []
            current = f"http://test{page.playback_url}"
            for source, code in (("", 4), ("http://test/old", 3), (current, 2)):
                await page._player_error(
                    events.GenericEventArguments(
                        sender=page.player,
                        client=user.client,
                        args={"source": source, "code": code},
                    )
                )
            assert calls == []
            page.dirty = True
            await page._player_error(
                events.GenericEventArguments(
                    sender=page.player,
                    client=user.client,
                    args={"source": current, "code": 3},
                )
            )
        assert calls == [(str(recording), True)]
        assert page.notice is None
        assert page.dirty


async def test_full_text_editor_keeps_controls_for_the_cursor_paragraph(page_factory):
    """Listening follows the paragraph being corrected rather than disappearing."""
    pages, build, _picks = page_factory
    async with user_simulation(root=build) as user:
        await user.open("/")
        page = pages[-1]
        with user:
            _interview(page)
            page.player_ready = True
            text = "[Speaker A]: Первый ответ.\n\n[Speaker B]: Второй ответ."
            page.session.state.processed_text = text
            page.refresh_state()
            await page.toggle_edit()
            assert page.editor_controls.visible
            assert 'data-start="0"' in page.editor_controls.content
            page._editor_selection(
                events.GenericEventArguments(
                    sender=page.processed,
                    client=user.client,
                    args={"text": text, "offset": len(text)},
                )
            )
        assert "Фрагмент 2" in page.editor_controls.content
        assert 'data-start="1000"' in page.editor_controls.content
        assert 'class="media-seek"' in page.editor_controls.content
        assert 'data-act="play"' in page.source_view.content


async def test_rewritten_processed_reply_keeps_audio_in_its_editor(page_factory):
    """Merge, rewrite and manual correction retain the original reply's range."""
    pages, build, _picks = page_factory
    async with user_simulation(root=build) as user:
        await user.open("/")
        page = pages[-1]
        page.session.state.result = TranscriptionResult(
            "",
            utterances=[
                Utterance("B", "Сначала режем листы металла лазером.", 0, 1000),
                Utterance("B", "Потом передаём готовые детали в сварку.", 1000, 2000),
                Utterance("A", "А отходов стало меньше?", 2000, 3000),
            ],
        )
        before = page.session._transcript_display()
        merged = (
            "[Speaker B]: Сначала режем листы металла лазером. "
            "Потом передаём готовые детали в сварку.\n\n"
            "[Speaker A]: А отходов стало меньше?"
        )
        rewritten = (
            "[Speaker B]: Две последовательные производственные операции.\n\n"
            "[Speaker A]: А отходов стало меньше?"
        )
        page.session.state.transcript_text = before
        page.session.state.processed_text = rewritten
        page.session.state.history = [
            backend.OperationHistoryItem("Объединение", before, merged),
            backend.OperationHistoryItem("Переписывание", merged, rewritten),
        ]
        page.player_ready = True
        with user:
            page.refresh_state()
            segment = page._edit_segments()[0]
            assert (segment.start_ms, segment.end_ms) == (0, 2000)
            page.open_segment_editor("processed", 0)
        controls = [
            element
            for element in user.client.elements.values()
            if isinstance(element, ui.html)
            and "media-controls" in element.content
            and 'data-start="0" data-end="2000"' in element.content
        ]
        assert len(controls) == 1
        assert 'data-start="0" data-end="2000"' in controls[0].content
        with user:
            page.session.correct_paragraph(
                0, "Полностью изменённая формулировка ответа."
            )
            segment = page._edit_segments()[0]
        assert (segment.start_ms, segment.end_ms) == (0, 2000)
