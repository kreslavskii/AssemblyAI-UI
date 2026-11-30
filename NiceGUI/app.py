"""Local NiceGUI interface using the existing transcription providers."""

from __future__ import annotations

import argparse
import asyncio
import html
import logging
import os
import re
import secrets
import subprocess
import sys
import time
import webbrowser
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

from fastapi import HTTPException, Request
from nicegui import app as nicegui_app
from nicegui import background_tasks, events, run, ui

from NiceGUI import instance, media
from NiceGUI.backend import ProcessingError, TranscriptionSession
from NiceGUI.library import (
    SessionEntry,
    group_sessions,
    human_datetime,
    plural,
    session_filters,
)
from NiceGUI.paths import APP_DIR, FROZEN, WORKSPACE_DIR
from NiceGUI.playback import PLAYER_JS, controls_html
from NiceGUI.render import (
    Segment,
    format_time,
    processed_segments,
    render_segments,
    speaker_colors,
)
from NiceGUI.textdiff import (
    DiffOp,
    change_count,
    diff_ops,
    render_side_by_side,
    render_unified,
    split_paragraphs,
)
from NiceGUI.theme import STYLE, apply_defaults
from src.config import ConfigurationError, get_api_key_state, save_api_keys
from src.postprocessor import get_available_tasks
from src.transcriber import LANGUAGE_OPTIONS, MODEL_OPTIONS, PrecompressionError

_ROOT = Path(__file__).resolve().parent
_LOG_PATH = WORKSPACE_DIR / "logs" / "nicegui.log"
_RUN_DIR = WORKSPACE_DIR / "run"
logger = logging.getLogger(__name__)

_FAILED = object()
_EXPECTED_ERRORS = (
    ConfigurationError,
    PrecompressionError,
    ProcessingError,
    media.MediaError,
    ValueError,
    FileNotFoundError,
)
_AUDIO_TAG_OPTIONS = [
    "Оставить звуки и шумы",
    "Удалить все звуки и шумы",
    "Удалить только выбранные",
]
_NOVA_DIARIZATION_OPTIONS = [
    "Версия 2 — закреплённая (v2)",
    "Последняя версия (latest)",
    "Версия 1 (v1)",
]
_EXPORT_FORMATS = {
    "interview_docx": "Стенограмма интервью (DOCX)",
    "docx": "DOCX",
    "txt": "TXT",
    "md": "Markdown",
    "srt": "SRT — таймкоды исходника",
    "json": "JSON",
}
_EXPORT_SOURCES = {
    "transcript": "Исходник",
    "processed": "Обработка",
    "artifact": "Реферат",
}
_ROLE_TEMPLATES = ("Интервьюер", "Респондент")
_NO_RESULT = "Сначала распознайте запись или откройте сессию."
_TIPS = {
    "precompression": "Локальная обработка m18 перед распознаванием. Может "
    "восстановить длинные пропуски, но изменить другие места текста. "
    "Недоступна с Multichannel.",
    "flexible_speakers": "Точное число N превращается в диапазон от N до N+1: "
    "меньше риск разделить одного спикера на двух.",
    "improved_diarization": "Недокументированные параметры AssemblyAI. В "
    "проверенных случаях объединяли разных спикеров — проверяйте реплики.",
    "multichannel": "Каждый канал записи распознаётся отдельно; диаризация и "
    "предкомпрессия отключаются.",
    "filter_profanity": "Поддерживается не для всех языков; для русского "
    "AssemblyAI фильтр не применяет.",
    "disfluencies": "Assembly STT-3.7 сохраняет слова-паразиты и повторы "
    "на всех своих языках, включая русский; Universal-2 — только на английском.",
    "temperature": "Используется только Assembly STT-3.7.",
    "remove_audio_tags_label": "«Удалить все» работает с Assembly STT-3.7; "
    "«Удалить только выбранные» убирает перечисленные теги из результата.",
    "nova_numerals": "Чтобы числа оставались словами, отключите и этот параметр, "
    "и «Улучшать оформление текста».",
    "nova_utt_split": "Пауза, после которой начинается новая реплика. "
    "Спикеров она не назначает.",
    "keyterms": "Имена и термины через запятую или с новой строки. Используются "
    "LLM-постобработкой и распознаванием: на русском их учитывают "
    "Assembly STT-3.7 и Nova-3, но не Universal-2.",
    "context": "Тема, участники, организации и отрасль — подсказка для "
    "LLM-постобработки и Assembly STT-3.7. При распознавании "
    "заполненный список терминов имеет приоритет над контекстом.",
}
_HELP = """
#### Начало работы
Слева — распознавание, спикеры и отдельный раздел «Параметры».
Справа перед постобработкой — «Контекст и термины».
Нажмите на поле «Добавьте запись» — откроется системное окно выбора файла, и
приложение будет работать с самим файлом, не копируя его. Файл можно и
перетащить в поле: тогда сохраняется локальная копия, которая со временем
удаляется. Звук из видео извлекается через FFmpeg. Число спикеров `0` означает
автоматическое определение.

#### Текст и прослушивание
«Исходник» — результат распознавания, «Обработка» — текст после LLM. Кнопка ▶
у реплики проигрывает её фрагмент, повторное нажатие ставит его на паузу. ✎
исправляет реплику: пока постобработки нет — в исходнике, после неё — в
обработанном тексте. Таймкоды обработанного текста подбираются по сходству с
исходными репликами и могут быть приблизительными. Режим «Сравнение»
подсвечивает все отличия обработки от исходника.

#### Постобработка, история и сессии
Справа — постобработка. После шага показываются его правки: ✓ принимает
правку, ✕ отклоняет, «Принять все» завершает просмотр. Шаг в истории открывает
его изменения и позволяет к нему вернуться. «Отменить» убирает последний шаг,
«Сбросить всё» — всю постобработку. Ниже — сессии: дата и имя файла.
В раскрытии — время запуска и применённые фильтры.

#### Экспорт
В меню «Экспорт» выберите, что выгрузить: исходник, обработку или реферат. SRT
всегда строится по исходным репликам и их таймкодам.

#### Контекст и термины
Защищаемые термины и контекст задаются до распознавания. Модель учитывает
термины, если поддерживает их для выбранного языка: Nova-3 получает список
терминов, Assembly STT-3.7 учитывает их в том числе на русском, Universal-2 —
только на английском. Для 3.7 передаётся контекст, если список терминов пуст.
LLM-постобработка использует и термины, и контекст.
"""
_DROP_ZONE_TEMPLATE = """
<div class="drop-progress" v-if="props.isUploading">
  Загрузка… {{ props.uploadProgressLabel }}
</div>
"""
_DROP_HINT = "Нажмите, чтобы выбрать файл, или перетащите его сюда"
_SEGMENT_CLICK_JS = """
(event) => {
  const button = event.target.closest('[data-act]');
  if (!button) return;
  const segment = button.closest('.seg');
  if (!segment) return;
  if (button.dataset.act === 'play') {
    const start = Number(segment.dataset.start);
    const end = Number(segment.dataset.end);
    if (!window.aaiPlaySegment(start, end, segment)) emit({act: 'noaudio'});
    return;
  }
  emit({act: button.dataset.act, index: Number(segment.dataset.index)});
}
"""
_REVIEW_CLICK_JS = """
(event) => {
  const button = event.target.closest('[data-act]');
  if (!button) return;
  const hunk = button.closest('[data-hunk]');
  if (!hunk) return;
  emit({act: button.dataset.act, hunk: Number(hunk.dataset.hunk)});
}
"""


@dataclass
class ReviewState:
    """Pending review of the changes made by the last LLM step."""

    step_index: int
    label: str
    original_after: str
    ops: list[DiffOp]
    decisions: dict[int, bool] = field(default_factory=dict)

    @property
    def pending(self) -> int:
        """Return how many changes are still undecided."""
        return sum(1 for op in self.ops if op.changed and op.hunk not in self.decisions)

    @property
    def rejected(self) -> set[int]:
        """Return the rejected hunk numbers."""
        return {hunk for hunk, accepted in self.decisions.items() if not accepted}


class OperationNotice:
    """Persistent notification with stage and elapsed time of one operation."""

    def __init__(self, host: ui.element, title: str, stage: str = "") -> None:
        self.host = host
        self.title = title
        self.stage = stage
        self.started = time.monotonic()
        with host:
            self.notification = ui.notification(
                self._message(),
                position="bottom-right",
                type="ongoing",
                spinner=True,
                timeout=None,
            )
            self.timer = ui.timer(1.0, self._refresh)

    def elapsed(self) -> str:
        """Return the elapsed time as ``MM:SS``."""
        seconds = int(time.monotonic() - self.started)
        return f"{seconds // 60:02d}:{seconds % 60:02d}"

    def _message(self) -> str:
        return " · ".join(
            part for part in (self.title, self.stage, self.elapsed()) if part
        )

    def _refresh(self) -> None:
        self.notification.message = self._message()

    def finish(
        self, message: str, *, kind: str = "positive", sticky: bool = False
    ) -> None:
        """Replace the progress by a final message.

        Args:
            message: Final message.
            kind: Quasar notification type.
            sticky: Keep the message until it is closed by the user.
        """
        self.timer.cancel()
        self.notification.spinner = False
        self.notification.type = kind
        self.notification.message = message
        if sticky:
            self.notification.multi_line = True
            self.notification.close_button = "Закрыть"
        else:
            with self.host:
                ui.timer(4.0, self.notification.dismiss, once=True)


def _key_status_text() -> str:
    """Describe configured providers without returning any secret values."""
    state = get_api_key_state()
    return " · ".join(
        f"{name}: {'задан' if configured else 'не задан'}"
        for name, configured in (
            ("AssemblyAI", state.assemblyai_configured),
            ("Deepgram", state.deepgram_configured),
            ("OpenAI", state.openai_configured),
        )
    )


def _validate_keys(values: tuple[str, str, str]) -> str | None:
    """Apply the same input checks as the existing API settings panel."""
    assemblyai, deepgram, openai = (value.strip() for value in values)
    if not any((assemblyai, deepgram, openai)):
        return "Введите хотя бы один ключ для сохранения."
    allowed = re.compile(r"^[A-Za-z0-9_-]+$")
    if assemblyai and (len(assemblyai) < 32 or not allowed.fullmatch(assemblyai)):
        return "Ключ AssemblyAI выглядит некорректно: вставьте полный ключ."
    if deepgram and (len(deepgram) < 20 or not allowed.fullmatch(deepgram)):
        return "Ключ Deepgram выглядит некорректно: вставьте полный ключ."
    if openai and not re.fullmatch(r"sk-[A-Za-z0-9_-]{20,}", openai):
        return "Ключ OpenAI выглядит некорректно: он обычно начинается с sk-."
    return None


def _format_size(size: int) -> str:
    """Return a file size such as ``12,3 МБ``."""
    value = float(size)
    for unit in ("Б", "КБ", "МБ", "ГБ"):
        if value < 1024 or unit == "ГБ":
            text = f"{value:.0f}" if unit == "Б" else f"{value:.1f}"
            return f"{text.replace('.', ',')} {unit}"
        value /= 1024
    return f"{size} Б"


def _open_folder(folder: Path) -> None:
    """Show a folder in the system file manager."""
    if sys.platform == "win32":
        os.startfile(folder)  # type: ignore[attr-defined]
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(folder)])
    else:
        subprocess.Popen(["xdg-open", str(folder)])


class TranscriberPage:
    """One browser page with its own session and serial operation handling."""

    def __init__(
        self,
        session: TranscriptionSession | None = None,
        *,
        media_dir: Path | None = None,
        pick_file: Callable[[str | None], str | None] | None = None,
        open_folder: Callable[[Path], None] | None = None,
    ) -> None:
        self.session = session or TranscriptionSession()
        self.media_dir = media_dir or media.media_cache_dir()
        self.pick_native = pick_file or media.ask_open_media_file
        self.open_folder_in_system = open_folder or _open_folder
        self.busy = False
        self.controls: list[Any] = []
        self.options: dict[str, Any] = {}
        self.speaker_fields: dict[str, Any] = {}
        self._speaker_state = self.session.state
        self._speaker_names: dict[str, str] = {}
        self.pending_audio_file: str | None = None
        self.pending_kind: str | None = None
        self._fresh_upload: str | None = None
        self.last_dir: str | None = None
        self.refreshing = False
        self.dirty = False
        self.view = "text"
        self.edit_mode = False
        self.review: ReviewState | None = None
        self.player_ready = False
        self.playback_source: str | None = None
        self.playback_url: str | None = None
        self.transcoded_for: str | None = None
        self.entries: list[SessionEntry] = []
        self.notice: OperationNotice | None = None
        self._gates: list[tuple[Any, Callable[[], str | None]]] = []
        self._recognition_in_side = False
        self.export_choice: str | None = None
        self._setting_export = False
        self._compare_cache: tuple[tuple[str, str], str, str] | None = None
        self._compare_pending: tuple[str, str] | None = None
        self.editor_index = 0

    # ------------------------------------------------------------------ build

    def _control(self, name: str, element: Any) -> Any:
        self.options[name] = element
        self.controls.append(element)
        return element

    @staticmethod
    def _tip(text: str) -> None:
        ui.tooltip(text)

    def _toast(self, message: str, kind: str = "info") -> None:
        ui.notify(message, type=kind, position="bottom-right")

    def _gate(self, button: Any, reason: Callable[[], str | None]) -> None:
        self._gates.append((button, reason))

    def _refresh_gates(self) -> None:
        for button, reason in self._gates:
            if reason():
                button.classes(add="soft-disabled")
            else:
                button.classes(remove="soft-disabled")

    def _blocked(self, reason: Callable[[], str | None]) -> bool:
        """Explain why an action cannot run now; return whether it is blocked."""
        if self.busy:
            self._toast("Дождитесь завершения текущей операции.")
            return True
        hint = reason()
        if hint:
            self._toast(hint)
            return True
        return False

    def build(self) -> None:
        """Create the controls and bind actions to the per-page session."""
        apply_defaults()
        ui.add_css(STYLE)
        ui.add_body_html(PLAYER_JS)
        ui.colors(primary="#2b5e88", secondary="#60758a", accent="#2b5e88")
        self._build_header()
        self._build_settings_drawer()
        self._build_processing_drawer()
        self._build_footer()
        # Out of the page flow: hosts must not add gaps above the text.
        self.notice_host = ui.element("div").classes("overlay-host")
        self.dialog_host = ui.element("div").classes("overlay-host")
        with ui.column().classes("start-view gap-4") as self.start_view:
            self.start_slot = ui.column().classes("w-full gap-0")
        self._build_work_view()
        with self.start_slot:
            self._build_recognition_card()
        with self.parameters_slot:
            self._build_parameters()
        self._gate(self.transcribe_button, self._file_hint)
        self._gate(self.apply_button, self._text_hint)
        self._gate(self.undo_button, self._history_hint)
        self._gate(self.reset_button, self._history_hint)
        self._gate(self.rename_button, self._result_hint)
        self._gate(self.export_button, self._result_hint)
        ui.keyboard(on_key=self._on_key)
        ui.context.client.on_delete(self.cleanup)
        self.refresh_state()

    def _build_header(self) -> None:
        with ui.header(wrap=False).classes("app-header items-center gap-2 px-3 py-1"):
            ui.button(
                "Настройки", on_click=lambda: self.settings_drawer.toggle()
            ).props("flat dense").classes("narrow-left")
            with ui.column().classes("header-title gap-0"):
                self.title_label = ui.label("Новая расшифровка").classes(
                    "text-base font-semibold ellipsis-1"
                )
            self.export_button = ui.button("Экспорт", on_click=self.open_export).props(
                "flat"
            )
            with self.export_button:
                self.export_menu = ui.menu().props("no-parent-event")
                with self.export_menu, ui.column().classes("p-3 gap-2"):
                    ui.label("Что экспортировать").classes("text-xs text-slate-500")
                    self.export_source = ui.toggle(
                        {"transcript": _EXPORT_SOURCES["transcript"]},
                        value=None,
                        on_change=self._export_source_changed,
                    ).props("dense no-caps unelevated")
                    ui.separator()
                    with ui.list().props("dense").classes("w-full"):
                        for fmt, label in _EXPORT_FORMATS.items():
                            ui.item(label, on_click=partial(self.download, fmt))
            ui.button("Помощь", on_click=self.open_help).props("flat").classes(
                "help-button"
            )
            ui.button("API", on_click=self.open_api).props("flat")
            ui.button(
                "Обработка", on_click=lambda: self.processing_drawer.toggle()
            ).props("flat dense").classes("narrow-right")
        self.controls.append(self.export_button)

    def _build_settings_drawer(self) -> None:
        with (
            ui.left_drawer(value=None, bordered=True)
            .props("width=300")
            .classes("side-panel") as self.settings_drawer,
            ui.column().classes("drawer-body"),
        ):
            with ui.expansion("Распознавание", icon="graphic_eq", value=True).classes(
                "sidebar-section"
            ) as self.recognition_expansion:
                self.recognition_slot = ui.column().classes("w-full gap-0")
            with ui.expansion("Спикеры", icon="people").classes(
                "sidebar-section"
            ) as self.speakers_expansion:
                self.speaker_container = ui.column().classes("section-content")
                self.rename_button = ui.button(
                    "Применить имена", on_click=self.rename_speakers
                ).props("outline")
                self.controls.append(self.rename_button)
            with ui.expansion("Параметры").classes(
                "sidebar-section"
            ) as self.parameters_expansion:
                self.parameters_slot = ui.column().classes("section-content")

    def _build_processing_drawer(self) -> None:
        with (
            ui.right_drawer(value=None, bordered=True)
            .props("width=300 breakpoint=1279")
            .classes("side-panel") as self.processing_drawer,
            ui.column().classes("drawer-body"),
        ):
            with ui.expansion("Контекст и термины", value=True).classes(
                "sidebar-section"
            ) as self.context_expansion:
                with ui.row().classes("w-full items-start no-wrap gap-1"):
                    self.keyterms = (
                        ui.textarea(
                            "Защищаемые термины",
                            placeholder="Имена, бренды, термины",
                            on_change=self.prompts_changed,
                        )
                        .classes("w-full")
                        .props("rows=2 debounce=300")
                    )
                    self._tip(_TIPS["keyterms"])
                self.controls.append(self.keyterms)
                with ui.row().classes("w-full items-start no-wrap gap-1"):
                    self.context = (
                        ui.textarea(
                            "Контекстная подсказка / домен",
                            placeholder="Тема, участники, организации и отрасль",
                            on_change=self.prompts_changed,
                        )
                        .classes("w-full")
                        .props("rows=3 debounce=300")
                    )
                    self._tip(_TIPS["context"])
                self.controls.append(self.context)
            with ui.column().classes("sidebar-section") as self.processing_section:
                ui.label("Постобработка").classes("section-title")
                with ui.column().classes("subsection-group"):
                    with ui.column().classes("section-content"):
                        labels = [label for label, _ in get_available_tasks()]
                        self.task = ui.select(labels, value=labels[0]).classes("w-full")
                        self.task.props(
                            'popup-content-class=task-menu menu-anchor="bottom left" '
                            'menu-self="top left"'
                        )
                        # Quasar's fit supplies the field's min-width. Requesting
                        # no extra width prevents text from widening the popup.
                        self.task.props["popup-content-style"] = {
                            "width": "0px",
                            "maxWidth": "calc(100vw - 32px)",
                        }
                        self.controls.append(self.task)
                        self.apply_button = ui.button(
                            "Применить", on_click=self.postprocess
                        ).classes("w-full")
                        self.controls.append(self.apply_button)
                        with ui.row().classes("w-full gap-2 no-wrap"):
                            self.undo_button = (
                                ui.button("Отменить", on_click=self.undo)
                                .props("outline")
                                .classes("col")
                            )
                            self.reset_button = (
                                ui.button(
                                    "Сбросить всё",
                                    on_click=self.restore,
                                    color="negative",
                                )
                                .props("outline")
                                .classes("col")
                            )
                            self.controls.extend([self.undo_button, self.reset_button])
                    with ui.column().classes("subsection"):
                        ui.label("История").classes("subsection-title")
                        self.history_container = ui.column().classes("history-list")
            with ui.expansion("Сессии", value=False).classes(
                "sidebar-section"
            ) as self.sessions_expansion:
                self.library_search = (
                    ui.input(placeholder="Поиск по названию")
                    .props("outlined clearable")
                    .classes("w-full")
                    .on_value_change(lambda: self.render_library())
                )
                self.library_list = ui.column().classes("library-list")

    def _build_footer(self) -> None:
        with ui.footer(wrap=False).classes("app-footer items-center gap-3 px-3 py-0"):
            self.status_label = ui.label("").classes("ellipsis-1")
            self.unsaved_label = ui.label("есть несохранённые изменения")
            self.save_button = ui.button("Сохранить", on_click=self.save).props(
                "flat dense"
            )
            ui.space()
            self.folder_link = (
                ui.label("Открыть папку")
                .classes("footer-link")
                .on("click", self.open_folder)
            )

    def _build_work_view(self) -> None:
        with ui.element("div").classes("work-view") as self.work_view:
            with ui.row().classes("toolbar w-full items-center gap-3 no-wrap"):
                self.view_toggle = (
                    ui.toggle(
                        {"text": "Текст", "compare": "Сравнение"},
                        value="text",
                        on_change=lambda e: self.change_view(e.value),
                    )
                    .props("dense no-caps unelevated")
                    .classes("view-toggle")
                )
                self.sync_scroll = ui.checkbox("Синхронная прокрутка", value=True)
                self.sync_scroll.on_value_change(lambda: self.install_scroll_sync())
                ui.space()
                with ui.row().classes(
                    "player-box items-center gap-2 no-wrap"
                ) as self.player_box:
                    self.player = (
                        ui.element("audio")
                        .classes("aai-player")
                        .props("preload=metadata")
                    )
                    self.player.on(
                        "error",
                        self._player_error,
                        js_handler="""(event) => {
                            const audio = event.target;
                            if (audio.getAttribute('src') && audio.currentSrc
                                && audio.error)
                                emit({source: audio.currentSrc,
                                      code: audio.error.code});
                        }""",
                    )
                    ui.html(controls_html(), sanitize=False)
                with ui.row().classes(
                    "items-center gap-2 no-wrap"
                ) as self.player_missing:
                    self.player_missing_label = ui.label("").classes(
                        "text-sm text-slate-500"
                    )
                    self.relink_button = ui.button(
                        "Указать запись", on_click=self.relink_media
                    ).props("outline dense no-caps")
                    self.controls.append(self.relink_button)
            with ui.row().classes(
                "review-bar w-full items-center no-wrap"
            ) as self.review_bar:
                self.review_label = ui.label("").classes("text-sm")
                ui.space()
                ui.button(
                    "К следующей правке",
                    on_click=lambda: self._scroll_to_change(self.review_view, True),
                ).props("flat dense no-caps")
                ui.button("Принять все", on_click=self.accept_all).props(
                    "unelevated dense no-caps"
                )
            with ui.element("div").classes("panes") as self.panes:
                with ui.element("div").classes("pane") as self.source_pane:
                    with ui.row().classes("pane-header items-center no-wrap"):
                        ui.label("Исходник").classes("pane-title")
                    self.source_view = ui.html("", sanitize=False).classes("pane-body")
                    self.source_view.mark("transcript")
                    self.source_view.on(
                        "click",
                        partial(self._segment_event, "source"),
                        js_handler=_SEGMENT_CLICK_JS,
                    )
                with ui.element("div").classes("pane") as self.processed_pane:
                    with ui.row().classes("pane-header items-center no-wrap"):
                        self.processed_title = ui.label("Обработка").classes(
                            "pane-title"
                        )
                        ui.space()
                        self.edit_toggle = ui.button(
                            "Редактировать текстом",
                            on_click=self.toggle_edit,
                        ).props("flat dense no-caps")
                    self.processed_view = ui.html("", sanitize=False).classes(
                        "pane-body"
                    )
                    self.processed_view.mark("processed_view")
                    self.processed_view.on(
                        "click",
                        partial(self._segment_event, "processed"),
                        js_handler=_SEGMENT_CLICK_JS,
                    )
                    self.editor_controls = ui.html("", sanitize=False).classes(
                        "editor-controls"
                    )
                    self.processed = (
                        ui.textarea(on_change=self.processed_changed)
                        .classes("pane-editor w-full")
                        .props("debounce=300 borderless")
                    )
                    self.processed.mark("processed")
                    self.processed.on(
                        "keyup",
                        self._editor_selection,
                        js_handler="""(e) => emit({offset:e.target.selectionStart,
                                                  text:e.target.value})""",
                    )
                    for event in ("click", "select"):
                        self.processed.on(
                            event,
                            self._editor_selection,
                            js_handler="""(e) => emit({offset:e.target.selectionStart,
                                                      text:e.target.value})""",
                        )
                with ui.element("div").classes("pane") as self.artifact_pane:
                    with ui.row().classes("pane-header items-center no-wrap"):
                        ui.label("Реферат").classes("pane-title")
                    self.artifact = (
                        ui.textarea()
                        .classes("pane-editor w-full")
                        .props("readonly borderless")
                    )
                    self.artifact.mark("artifact")
                with ui.element("div").classes("pane") as self.review_pane:
                    with ui.row().classes("pane-header items-center no-wrap"):
                        self.review_title = ui.label("Правки шага").classes(
                            "pane-title"
                        )
                    self.review_view = ui.html("", sanitize=False).classes(
                        "pane-body diff-body"
                    )
                    self.review_view.mark("review")
                    self.review_view.on(
                        "click", self._review_event, js_handler=_REVIEW_CLICK_JS
                    )

    def _build_recognition_card(self) -> None:
        with ui.card().classes("panel section-content") as self.recognition_card:
            self.uploader = (
                ui.upload(
                    auto_upload=True,
                    multiple=False,
                    on_upload=self.upload,
                    on_rejected=lambda: self._toast(
                        "Файл не принят: выберите аудио или видео.", "negative"
                    ),
                )
                .classes("drop-zone")
                .props(f'flat bordered accept="{media.UPLOAD_ACCEPT}"')
            )
            zone = self.uploader.add_slot("list", _DROP_ZONE_TEMPLATE)
            with zone, ui.column().classes("drop-inner"):
                self.drop_title = ui.label("Добавьте запись").classes(
                    "drop-title ellipsis-1"
                )
                with self.drop_title:
                    self.file_tooltip = ui.tooltip("")
                self.file_tooltip.set_visibility(False)
                self.drop_hint = ui.label(_DROP_HINT).classes("drop-hint")
            self.uploader.on("click", self.pick_file)
            self.controls.append(self.uploader)
            self.transcribe_button = ui.button(
                "Распознать", on_click=self.transcribe
            ).classes("w-full")
            self.controls.append(self.transcribe_button)
            with ui.row().classes("w-full no-wrap gap-3"):
                languages = [
                    k for k in LANGUAGE_OPTIONS if k != "Многоязычный (Nova-3)"
                ]
                self._control(
                    "language_label",
                    ui.select(languages, label="Язык аудио", value="Русский").classes(
                        "w-1/2"
                    ),
                )
                self._control(
                    "model_label",
                    ui.select(
                        list(MODEL_OPTIONS),
                        label="Модель",
                        value="Universal-2",
                        on_change=self.provider_changed,
                    ).classes("w-1/2"),
                )
            with ui.column().classes("w-full gap-1"):
                ui.label("Количество спикеров: 0 — автоматически").classes("text-xs")
                with ui.row().classes("w-full no-wrap gap-2"):
                    for name, label in (
                        ("speakers", "Точное"),
                        ("min_speakers", "Мин."),
                        ("max_speakers", "Макс."),
                    ):
                        self._control(
                            name,
                            ui.number(
                                label, value=0, min=0, max=20, step=1, precision=0
                            ).classes("w-1/3"),
                        )
                        if name == "speakers":
                            self.options[name].on_value_change(
                                self.speaker_count_changed
                            )
            with ui.row().classes("items-center gap-0 no-wrap"):
                self._control("flexible_speakers", ui.checkbox("Гибкий диапазон"))
                self._tip(_TIPS["flexible_speakers"])
            with ui.row().classes("items-center gap-0 no-wrap"):
                self._control("improved_diarization", ui.checkbox("Эксп. диаризация"))
                self._tip(_TIPS["improved_diarization"])

    def _build_parameters(self) -> None:
        """Build additional recognition options in the separate left section."""
        with ui.column().classes("w-full gap-3"):
            for name, label in (
                ("precompression", "Предкомпрессия"),
                ("filter_profanity", "Фильтр ненормативной лексики"),
                ("disfluencies", "Сохранять слова-паразиты"),
            ):
                with ui.row().classes("items-center gap-0 no-wrap"):
                    self._control(name, ui.checkbox(label))
                    self._tip(_TIPS[name])
            with ui.row().classes("items-center gap-0 no-wrap"):
                self._control(
                    "multichannel",
                    ui.checkbox(
                        "Multichannel (раздельные каналы)",
                        on_change=self.provider_changed,
                    ),
                )
                self._tip(_TIPS["multichannel"])
            with ui.row().classes("w-full items-center no-wrap gap-1"):
                self._control(
                    "temperature",
                    ui.number(
                        "Temperature (U3-Pro)",
                        value=0.0,
                        min=0,
                        max=1,
                        step=0.1,
                    ).classes("w-full"),
                )
                self._tip(_TIPS["temperature"])
            with ui.row().classes("w-full items-center no-wrap gap-1"):
                self._control(
                    "remove_audio_tags_label",
                    ui.select(
                        _AUDIO_TAG_OPTIONS,
                        label="Звуки и шумы в расшифровке",
                        value=_AUDIO_TAG_OPTIONS[0],
                        on_change=self.provider_changed,
                    ).classes("w-full"),
                )
                self._tip(_TIPS["remove_audio_tags_label"])
            self._control(
                "remove_audio_tags_custom_str",
                ui.textarea(
                    "Какие звуки и шумы удалить",
                    placeholder="music, laughter, noise",
                )
                .classes("w-full")
                .props("rows=2"),
            )
        with ui.expansion("Параметры Nova") as self.nova_panel:
            with ui.column().classes("w-full gap-3"):
                self._control(
                    "nova_diarize_model_label",
                    ui.select(
                        _NOVA_DIARIZATION_OPTIONS,
                        label="Модель диаризации",
                        value=_NOVA_DIARIZATION_OPTIONS[0],
                    ).classes("w-full"),
                )
                with ui.row().classes("items-center gap-0 no-wrap"):
                    self._control(
                        "nova_numerals",
                        ui.checkbox("Преобразовывать числа в цифры"),
                    )
                    self._tip(_TIPS["nova_numerals"])
                self._control(
                    "nova_smart_format",
                    ui.checkbox("Улучшать оформление текста", value=True),
                )
                self._control(
                    "nova_utt_split_enabled",
                    ui.checkbox(
                        "Передавать паузу разделения реплик",
                        value=True,
                        on_change=self.provider_changed,
                    ),
                )
                with ui.row().classes("w-full items-center no-wrap gap-1"):
                    self._control(
                        "nova_utt_split",
                        ui.number(
                            "Пауза, секунды",
                            value=0.8,
                            min=0.1,
                            step=0.1,
                        ).classes("w-full"),
                    )
                    self._tip(_TIPS["nova_utt_split"])
        self.provider_changed()

    # ------------------------------------------------------------- readiness

    def _file_hint(self) -> str | None:
        if self.pending_audio_file:
            return None
        return "Сначала добавьте запись: нажмите на поле или перетащите файл."

    def _text_hint(self) -> str | None:
        state = self.session.state
        return (
            None
            if (state.processed_text or state.transcript_text).strip()
            else _NO_RESULT
        )

    def _processed_hint(self) -> str | None:
        if self.session.state.processed_text.strip():
            return None
        return "Постобработка ещё не выполнялась."

    def _history_hint(self) -> str | None:
        return (
            None if self.session.state.history else "Постобработка ещё не выполнялась."
        )

    def _result_hint(self) -> str | None:
        return None if self.session.state.result is not None else _NO_RESULT

    # ------------------------------------------------------------- settings

    def speaker_count_changed(self) -> None:
        """Offer name fields for the requested count before recognition."""
        if self.refreshing or self.busy:
            return
        self.render_speakers()
        self.speakers_expansion.set_visibility(
            self.session.state.result is not None or bool(self.speaker_fields)
        )
        if self.speaker_fields:
            self.speakers_expansion.open()

    def provider_changed(self) -> None:
        """Keep model-specific controls consistent without clearing context."""
        if "nova_utt_split" not in self.options:
            return
        nova = self.options["model_label"].value == "Nova-3"
        for name in (
            "min_speakers",
            "max_speakers",
            "flexible_speakers",
            "improved_diarization",
            "temperature",
            "disfluencies",
            "remove_audio_tags_label",
        ):
            self.options[name].set_enabled(not nova and not self.busy)
        for name in ("min_speakers", "max_speakers", "temperature"):
            if nova:
                self.options[name].set_value(0)
        for name in ("flexible_speakers", "improved_diarization", "disfluencies"):
            if nova:
                self.options[name].set_value(False)
        languages = list(LANGUAGE_OPTIONS)
        if not nova:
            languages.remove("Многоязычный (Nova-3)")
        language = self.options["language_label"]
        language.set_options(languages)
        if language.value not in languages:
            language.set_value("Автоопределение")
        self.nova_panel.set_visibility(nova)
        multichannel = bool(self.options["multichannel"].value)
        self.options["precompression"].set_enabled(not multichannel and not self.busy)
        if multichannel:
            self.options["precompression"].set_value(False)
        selected = (
            self.options["remove_audio_tags_label"].value == _AUDIO_TAG_OPTIONS[2]
        )
        self.options["remove_audio_tags_custom_str"].set_visibility(
            not nova and selected
        )
        self.options["nova_utt_split"].set_enabled(
            bool(self.options["nova_utt_split_enabled"].value) and not self.busy
        )

    def capture_text(self) -> None:
        """Copy editable fields into the session state."""
        if self.busy:
            return
        state = self.session.state
        state.keyterms_prompt = self.keyterms.value or ""
        state.context_prompt = self.context.value or ""
        if self.edit_mode:
            state.processed_text = self.processed.value or ""

    def _update_term_count(self) -> None:
        terms = re.split(r"[,\n]", self.keyterms.value or "")
        count = sum(bool(term.strip()) for term in terms)
        caption = plural(count, ("термин", "термина", "терминов")) if count else ""
        if (self.context.value or "").strip():
            caption = ", ".join(part for part in (caption, "контекст задан") if part)
        self.context_expansion.props(f'caption="{caption}"')

    def _mark_dirty(self) -> None:
        if self.session.state.result is not None:
            self.dirty = True
            self.update_header()

    def prompts_changed(self) -> None:
        """Remember edited terms and context; they are saved with the session."""
        if self.refreshing or self.busy:
            return
        state = self.session.state
        changed = state.keyterms_prompt != (
            self.keyterms.value or ""
        ) or state.context_prompt != (self.context.value or "")
        self.capture_text()
        self._update_term_count()
        if changed:
            self._mark_dirty()

    def processed_changed(self) -> None:
        """Track free-form edits of the post-processed text."""
        if self.refreshing or self.busy or not self.edit_mode:
            return
        changed = self.session.state.processed_text != (self.processed.value or "")
        self.capture_text()
        self._refresh_editor_controls()
        if changed:
            self._mark_dirty()

    # ------------------------------------------------------------ operations

    def set_busy(self, busy: bool) -> None:
        """Block conflicting actions while an operation runs; text stays readable."""
        self.busy = busy
        for element in self.controls:
            element.set_enabled(not busy)
        for element in self.speaker_fields.values():
            element.set_enabled(not busy)
        if busy:
            self.processed.props(add="readonly")
        else:
            self.processed.props(remove="readonly")
        self.provider_changed()
        self._refresh_gates()

    def _end_review(self) -> None:
        if self.review is not None:
            self.review = None
            if self.view == "review":
                self.view = "text"

    def _fail(self, notice: OperationNotice | None, message: str) -> None:
        if notice is not None:
            notice.finish(message, kind="negative", sticky=True)
        else:
            ui.notify(
                message,
                type="negative",
                position="bottom-right",
                close_button="Закрыть",
                timeout=0,
            )

    async def perform(
        self,
        title: str,
        action: Callable[[], Any],
        *,
        stage: str = "",
        notice: bool = True,
        keep_review: bool = False,
        done: str | None = None,
        warnings: Callable[[], list[str]] | None = None,
    ) -> Any:
        """Run one mutating action in a worker thread and report its progress.

        Args:
            title: Operation name shown in the progress notification.
            action: Synchronous action to run.
            stage: Extra detail shown next to the title.
            notice: Show a progress notification with the elapsed time.
            keep_review: Keep the review of the last LLM step open.
            done: Message for a successful operation without a notification.
            warnings: Returns provider warnings to keep visible after success.

        Returns:
            The action result, or ``_FAILED`` if it failed or another operation
            is running.
        """
        if self.busy:
            return _FAILED
        if not keep_review:
            self._end_review()
        self.set_busy(True)
        operation = OperationNotice(self.notice_host, title, stage) if notice else None
        self.notice = operation
        try:
            result = await run.io_bound(action)
        except _EXPECTED_ERRORS as exc:
            self._fail(operation, str(exc))
            return _FAILED
        except Exception:
            logger.exception("NiceGUI operation failed")
            self._fail(
                operation,
                f"Не удалось завершить операцию. Подробности в журнале: {_LOG_PATH}",
            )
            return _FAILED
        finally:
            self.set_busy(False)
        self.dirty = False
        self.refresh_state()
        extra = warnings() if warnings is not None else []
        if operation is not None and extra:
            operation.finish(
                f"{title}: готово за {operation.elapsed()}, есть предупреждения:\n"
                + "\n".join(extra),
                kind="warning",
                sticky=True,
            )
        elif operation is not None:
            operation.finish(f"{title}: готово за {operation.elapsed()}")
        elif done:
            self._toast(done, "positive")
        return result

    async def upload(self, event: events.UploadEventArguments) -> None:
        """Keep a dropped file in the local cache until it is no longer needed."""
        if self.busy:
            return
        self.set_busy(True)
        target = media.upload_target(self.media_dir, event.file.name)
        try:
            await event.file.save(target)
        except Exception:
            media.remove_upload(target, self.media_dir)
            logger.exception("Could not store uploaded media")
            self._toast("Не удалось сохранить загруженный файл.", "negative")
            return
        finally:
            self.set_busy(False)
        self.uploader.reset()
        self._set_pending(str(target), "cache")
        self._fresh_upload = str(target)

    async def pick_file(self) -> None:
        """Choose a recording in the system dialog and use it in place."""
        if self._blocked(lambda: None):
            return
        try:
            path = await run.io_bound(self.pick_native, self.last_dir)
        except media.NativeDialogUnavailableError:
            # Without a desktop dialog fall back to the browser file picker.
            self.uploader.run_method("pickFiles")
            return
        except media.MediaError as exc:
            self._toast(str(exc))
            return
        if path:
            self._set_pending(path, "original")

    def _discard_pending(self) -> None:
        """Delete a dropped copy that no session uses."""
        fresh = self._fresh_upload
        if fresh and fresh != self.session.state.media_path:
            media.remove_upload(fresh, self.media_dir)
        self._fresh_upload = None

    def _set_pending(self, path: str | None, kind: str | None) -> None:
        """Select the recording for the next run and show it in the drop zone."""
        if (
            path != self.pending_audio_file
            and self.pending_audio_file == self._fresh_upload
        ):
            self._discard_pending()
        self.pending_audio_file, self.pending_kind = path, kind
        if not path:
            self.drop_title.set_text("Добавьте запись")
            self.drop_hint.set_text(_DROP_HINT)
            self.file_tooltip.set_visibility(False)
        else:
            file = Path(path)
            if kind == "original":
                self.last_dir = str(file.parent)
            try:
                size = f"{_format_size(file.stat().st_size)} · "
            except OSError:
                size = ""
            where = "исходный файл" if kind == "original" else "локальная копия"
            self.drop_title.set_text(file.name)
            self.drop_hint.set_text(f"{size}{where} · нажмите, чтобы заменить")
            self.file_tooltip.set_text(str(file))
            self.file_tooltip.set_visibility(True)
        self._refresh_gates()

    def _sync_pending_from_session(self) -> None:
        """Show the recording of the open session as the current file."""
        state = self.session.state
        if state.media_path and Path(state.media_path).is_file():
            self._set_pending(state.media_path, state.media_kind or "original")
        else:
            self._set_pending(None, None)

    async def transcribe(self) -> None:
        """Recognise the selected recording with the chosen provider."""
        if self._blocked(self._file_hint):
            return
        self.capture_text()
        if self.dirty:
            # A new run replaces the session on screen; keep pending edits first.
            await self.save()
            if self.dirty:
                return
        options = {name: control.value for name, control in self.options.items()}
        options["speaker_names"] = [
            (field.value or "").strip() for field in self.speaker_fields.values()
        ]
        options["audio_file"] = self.pending_audio_file
        options["media_kind"] = self.pending_kind
        model = str(options.get("model_label", ""))
        result = await self.perform(
            "Распознавание",
            lambda: self.session.transcribe(options),
            stage=model,
            warnings=lambda: (
                list(self.session.state.result.warnings)
                if self.session.state.result
                else []
            ),
        )
        if result is _FAILED:
            return
        if self.session.state.media_path == self._fresh_upload:
            self._fresh_upload = None
        self.view, self.edit_mode, self.export_choice = "text", False, None
        self.speakers_expansion.open()
        self.recognition_expansion.close()
        self.refresh_state()
        await self.refresh_library()
        await self.refresh_player()

    async def postprocess(self) -> None:
        """Run the selected LLM task and open its changes for review."""
        if self._blocked(self._text_hint):
            return
        self.capture_text()
        task = self.task.value
        language = self.options["language_label"].value

        def process() -> list[DiffOp]:
            # Comparing long texts takes up to a second, so keep it off the UI loop.
            self.session.postprocess(task, language)
            item = self.session.state.history[-1]
            if item.kind == "artifact":
                return []
            return diff_ops(item.text_before, item.text_after)

        ops = await self.perform("Постобработка", process, stage=str(task))
        if ops is _FAILED or not self.session.state.history:
            return
        self.export_choice = None
        index = len(self.session.state.history) - 1
        item = self.session.state.history[index]
        if item.kind == "artifact":
            self.view = "artifact"
        else:
            if change_count(ops):
                self.review = ReviewState(index, item.task_label, item.text_after, ops)
                self.view = "review"
            else:
                self._toast("Шаг не изменил текст.")
        self.edit_mode = False
        self.refresh_state()
        if self.review is not None:
            self._scroll_to_change(self.review_view)

    async def rename_speakers(self) -> None:
        """Apply the entered speaker names everywhere."""
        if self._blocked(self._result_hint):
            return
        self.capture_text()
        mapping = {
            speaker: (field.value or "").strip()
            for speaker, field in self.speaker_fields.items()
        }
        await self.perform(
            "Замена имён",
            lambda: self.session.rename_speakers(mapping),
            notice=False,
            done="Имена спикеров применены.",
        )

    async def undo(self) -> None:
        """Remove the last history step."""
        if self._blocked(self._history_hint):
            return
        self.capture_text()
        await self.perform("Отмена шага", self.session.undo, notice=False)

    async def restore(self) -> None:
        """Remove all post-processing and return to the recognised text."""
        if self._blocked(self._history_hint):
            return
        await self.perform(
            "Сброс",
            self.session.restore,
            notice=False,
            done="Постобработка сброшена.",
        )

    async def save(self) -> None:
        """Save manual edits, terms and context of the current session."""
        if self._blocked(self._result_hint):
            return
        self.capture_text()
        result = await self.perform(
            "Сохранение", self.session.save, notice=False, done="Сохранено."
        )
        if result is not _FAILED:
            await self.refresh_library()

    async def revert_to(self, index: int) -> None:
        """Return to the result of one history step."""
        result = await self.perform(
            "Возврат к шагу",
            lambda: self.session.revert_to(index),
            notice=False,
            done=f"Возврат к шагу {index + 1} выполнен.",
        )
        if result is not _FAILED:
            self.view = "text"
            self.refresh_state()

    async def accept_all(self) -> None:
        """Finish the review and keep all remaining changes."""
        self.review = None
        self.view = "text"
        self.refresh_state()
        self._toast("Правки шага приняты.", "positive")

    async def _review_event(self, event: events.GenericEventArguments) -> None:
        review = self.review
        args = event.args if isinstance(event.args, dict) else {}
        hunk = args.get("hunk")
        if review is None or not isinstance(hunk, int) or self.busy:
            return
        accept = args.get("act") == "accept"
        review.decisions[hunk] = accept
        if not accept:
            rejected = set(review.rejected)
            result = await self.perform(
                "Отклонение правки",
                lambda: self.session.apply_review(
                    review.step_index, review.original_after, rejected
                ),
                notice=False,
                keep_review=True,
            )
            if result is _FAILED:
                review.decisions.pop(hunk, None)
        if self.review is not None and self.review.pending == 0:
            self.review = None
            self.view = "text"
            self._toast("Все правки шага просмотрены.", "positive")
        self.refresh_state()

    async def _segment_event(
        self, side: str, event: events.GenericEventArguments
    ) -> None:
        args = event.args if isinstance(event.args, dict) else {}
        if args.get("act") == "noaudio":
            self._toast("Запись недоступна: укажите файл записи над текстом.")
            return
        index = args.get("index")
        if args.get("act") == "edit" and isinstance(index, int):
            if self._blocked(lambda: None):
                return
            self.open_segment_editor(side, index)

    def open_segment_editor(self, side: str, index: int) -> None:
        """Open a dialog for correcting one reply after listening to it.

        Args:
            side: ``source`` before post-processing, ``processed`` after it.
            index: Utterance or paragraph index.
        """
        segments = (
            self._source_segments() if side == "source" else self._edit_segments()
        )
        segment = next((item for item in segments if item.index == index), None)
        if segment is None:
            return
        original = (
            self.session.original_utterance_text(index) if side == "source" else None
        )
        with (
            self.dialog_host,
            ui.dialog() as dialog,
            ui.card().classes("w-[680px] max-w-full gap-3"),
        ):
            with ui.row().classes("w-full items-center gap-2 no-wrap"):
                ui.label(segment.speaker or "Реплика").classes("dialog-title")
                if segment.start_ms is not None:
                    ui.label(format_time(segment.start_ms)).classes("text-slate-500")
                ui.space()
            if self.player_ready:
                timed = segment.start_ms is not None and segment.end_ms is not None
                if not timed:
                    ui.label(
                        "Границы фрагмента не найдены; доступна полная запись."
                    ).classes("text-xs text-slate-500")
                ui.html(
                    controls_html(segment.start_ms, segment.end_ms)
                    if timed
                    else controls_html(),
                    sanitize=False,
                ).classes("segment-player")
            area = (
                ui.textarea(value=segment.text)
                .props("outlined autogrow autofocus")
                .classes("w-full")
            )
            if original is not None:
                with ui.row().classes("w-full items-center no-wrap gap-2"):
                    ui.label(f"Распознано: {original}").classes(
                        "text-xs text-slate-500"
                    )
                    ui.button(
                        "Вернуть", on_click=lambda: area.set_value(original)
                    ).props("flat dense no-caps")

            async def save_correction(*, delete: bool = False) -> None:
                text = "" if delete else area.value or ""
                dialog.close()
                if side == "source":
                    action = partial(self.session.correct_utterance, index, text)
                else:
                    action = partial(self.session.correct_paragraph, index, text)
                await self.perform(
                    "Удаление реплики" if delete else "Правка реплики",
                    action,
                    notice=False,
                )

            with ui.row().classes("w-full items-center gap-2"):
                ui.button(
                    "Удалить реплику",
                    on_click=partial(save_correction, delete=True),
                    color="negative",
                ).props("flat")
                ui.space()
                ui.button("Отмена", on_click=dialog.close).props("flat")
                ui.button("Сохранить", on_click=save_correction).props("unelevated")
        dialog.open()

    async def toggle_edit(self) -> None:
        """Switch the post-processed pane between replies and free text."""
        if self.edit_mode:
            self.capture_text()
            self.edit_mode = False
        else:
            if self._blocked(self._processed_hint):
                return
            self.processed.set_value(self.session.state.processed_text)
            self.edit_mode = True
        self._apply_view()
        self.render_views()
        self._refresh_editor_controls()

    def _editor_selection(self, event: events.GenericEventArguments) -> None:
        """Keep listening controls on the paragraph containing the text cursor."""
        if not self.edit_mode or not isinstance(event.args, dict):
            return
        text = event.args.get("text")
        offset = event.args.get("offset")
        if not isinstance(text, str) or not isinstance(offset, int):
            return
        paragraphs = split_paragraphs(text)
        if not paragraphs:
            return
        self.editor_index = next(
            (paragraph.index for paragraph in paragraphs if offset <= paragraph.end),
            paragraphs[-1].index,
        )
        self._refresh_editor_controls(text)

    def _refresh_editor_controls(self, text: str | None = None) -> None:
        if not self.edit_mode:
            return
        segments = self._edit_segments(text)
        if not segments:
            self.editor_controls.set_content("")
            return
        segment = segments[min(self.editor_index, len(segments) - 1)]
        label = f"Фрагмент {segment.index + 1}"
        if segment.speaker:
            label += f" · {segment.speaker}"
        content = f'<div class="editor-fragment-label">{html.escape(label)}</div>'
        if (
            self.player_ready
            and segment.start_ms is not None
            and segment.end_ms is not None
        ):
            content += controls_html(segment.start_ms, segment.end_ms)
        else:
            content += (
                '<div class="editor-fragment-label">Границы фрагмента не найдены</div>'
            )
            if self.player_ready:
                content += controls_html()
        self.editor_controls.set_content(content)

    async def new_session(self) -> None:
        """Start a new transcription; the current session stays in the library."""
        if self._blocked(lambda: None):
            return
        if self.dirty:
            await self.save()
        self._set_pending(None, None)
        self.session.new_session()
        self.view, self.edit_mode, self.review, self.dirty = "text", False, None, False
        self.export_choice = None
        self.refresh_state()
        self.render_library()
        await self.refresh_player()

    async def open_entry(self, entry: SessionEntry) -> None:
        """Open a session from the library, saving pending edits first."""
        if self._blocked(lambda: None):
            return
        current = self.session.session_file
        if current is not None and current.resolve() == entry.path.resolve():
            return
        # Loading redraws the library and deletes the item that raised this event.
        with self.work_view:
            if self.dirty:
                await self.save()
            await self.load_path(entry.path)

    async def load_path(self, path: Path | str) -> None:
        """Load a saved session into this page."""
        result = await self.perform(
            "Открытие сессии",
            lambda: self.session.load_session(path),
            notice=False,
        )
        if result is _FAILED:
            return
        await run.io_bound(self.session.remember_session)
        self.view, self.edit_mode, self.export_choice = "text", False, None
        self._sync_pending_from_session()
        if not self.session.state.speaker_mapping:
            self.speakers_expansion.open()
        self.refresh_state()
        self.render_library()
        await self.refresh_player()
        self.install_scroll_sync()

    async def refresh_library(self) -> None:
        """Reload the session list from disk."""
        entries = await run.io_bound(self.session.library_entries)
        if entries is None:  # NiceGUI 3 returns None when the work is cancelled.
            raise asyncio.CancelledError
        self.entries = entries
        self.render_library()

    def render_library(self) -> None:
        """Show sessions grouped by source file and filtered by the search."""
        groups = group_sessions(self.entries, self.library_search.value or "")
        current = self.session.session_file
        current = current.resolve() if current is not None else None
        self.library_list.clear()
        with self.library_list:
            if not groups:
                ui.label(
                    "Ничего не найдено"
                    if self.library_search.value
                    else "Сессий пока нет"
                ).classes("text-sm text-slate-500 p-2")
            for group in groups:
                with (
                    ui.expansion(
                        group.latest.when.strftime("%d.%m.%Y"), caption=group.title
                    )
                    .classes("library-group")
                    .props("dense switch-toggle-side") as expansion
                ):
                    labels = []
                    for entry in group.entries:
                        labels.append(self._library_item(entry, current))
                expansion.on_value_change(
                    partial(self._load_library_filters, group.entries, labels)
                )

    async def _load_library_filters(
        self,
        entries: list[SessionEntry],
        labels: list[ui.item_label],
        event: events.ValueChangeEventArguments,
    ) -> None:
        if not event.value:
            return
        try:
            filters = await run.io_bound(
                lambda: [session_filters(entry.path) for entry in entries]
            )
        except (OSError, ValueError):
            logger.exception("Could not read saved session filters")
            self._toast("Не удалось прочитать параметры сессии.", "negative")
            return
        if filters is None:
            return
        for entry, label, names in zip(entries, labels, filters, strict=True):
            if not label.is_deleted:
                label.set_text(" · ".join([entry.when.strftime("%H:%M"), *names]))

    def _library_item(self, entry: SessionEntry, current: Path | None) -> ui.item_label:
        classes = "library-item w-full"
        if current is not None and entry.path.resolve() == current:
            classes += " current"
        with (
            ui.item(on_click=partial(self.open_entry, entry))
            .classes(classes)
            .props("dense"),
            ui.item_section(),
        ):
            return ui.item_label(entry.when.strftime("%H:%M"))

    async def open_export(self) -> None:
        """Offer export sources and formats for the current session."""
        if self._blocked(self._result_hint):
            return
        state = self.session.state
        options = {"transcript": _EXPORT_SOURCES["transcript"]}
        if state.processed_text.strip():
            options["processed"] = _EXPORT_SOURCES["processed"]
        if state.artifact_text.strip():
            options["artifact"] = _EXPORT_SOURCES["artifact"]
        value = self.export_choice
        if value not in options:
            if self.view == "artifact" and "artifact" in options:
                value = "artifact"
            else:
                value = "processed" if "processed" in options else "transcript"
        self._setting_export = True
        try:
            self.export_source.set_options(options, value=value)
        finally:
            self._setting_export = False
        self.export_menu.open()

    def _export_source_changed(self) -> None:
        """Remember the source the user picked for this session."""
        if not self._setting_export and self.export_source.value:
            self.export_choice = self.export_source.value

    def _download_name(self, fmt: str, source: str) -> str:
        title = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', " ", self.session.display_title())
        title = re.sub(r"\.[A-Za-z0-9]{1,5}$", "", " ".join(title.split()))
        title = title or "расшифровка"
        what = {
            "transcript": "исходник",
            "processed": "обработка",
            "artifact": "реферат",
        }.get(source, source)
        if fmt == "srt":
            what = "субтитры"
        elif fmt == "interview_docx":
            what = f"стенограмма, {what}"
        extension = "docx" if fmt == "interview_docx" else fmt
        return f"{title} ({what}).{extension}"

    async def download(self, fmt: str) -> None:
        """Export one format of the chosen source and send it to the browser."""
        self.export_menu.close()
        if self._blocked(self._result_hint):
            return
        self.capture_text()
        source = self.export_source.value or "transcript"
        path = await self.perform(
            "Экспорт",
            lambda: self.session.export(fmt, source),
            notice=False,
            keep_review=True,
        )
        if path is not _FAILED and path:
            ui.download.file(path, filename=self._download_name(fmt, source))

    def open_folder(self) -> None:
        """Show the session folder in the system file manager."""
        session_file = self.session.session_file
        if session_file is None:
            self._toast("Сессия ещё не сохранена.")
            return
        try:
            self.open_folder_in_system(session_file.parent)
        except OSError:
            logger.exception("Could not open session folder")
            self._toast("Не удалось открыть папку сессии.", "negative")

    async def relink_media(self) -> None:
        """Link the session to its recording chosen in the system dialog."""
        if self._blocked(self._result_hint):
            return
        try:
            path = await run.io_bound(self.pick_native, self.last_dir)
        except media.MediaError as exc:
            self._toast(str(exc))
            return
        if not path:
            return
        self.last_dir = str(Path(path).parent)
        result = await self.perform(
            "Привязка записи",
            lambda: self.session.link_media(path, "original"),
            notice=False,
            keep_review=True,
        )
        if result is not _FAILED:
            self._sync_pending_from_session()
            await self.refresh_player()

    async def refresh_player(self, *, force: bool = False) -> None:
        """Show the player for the linked recording or offer to link one."""
        state = self.session.state
        path = state.media_path
        has_result = state.result is not None
        self.player_ready = False
        self.player_box.set_visibility(False)
        self.player_missing.set_visibility(has_result)
        if not has_result:
            self.player.props(remove="src")
            self.playback_source = self.playback_url = None
            self.render_views()
            return
        if not path or not Path(path).is_file():
            self.player_missing_label.set_text(
                "Файл записи не найден." if path else "Запись не привязана."
            )
            self.render_views()
            return
        try:
            if force or media.needs_transcode(path):
                self.player_missing_label.set_text(
                    "Подготовка записи для прослушивания…"
                )
                playable = await run.io_bound(
                    media.playable_path, path, self.media_dir, force=force
                )
            else:
                playable = Path(path)
        except media.MediaError as exc:
            playable = _FAILED
            self._toast(str(exc), "negative")
        if self.session.state is not state or self.session.state.media_path != path:
            return
        if playable is None:  # Cancelled work must not become a playback source.
            return
        if playable is _FAILED:
            self.player_missing_label.set_text("Запись нельзя воспроизвести.")
            self.render_views()
            return
        if media.is_cached(path, self.media_dir):
            media.touch(path)
        self.playback_source = str(path)
        self.playback_url = media.PLAYBACK.register(Path(playable))
        self.player.props(f'src="{self.playback_url}"')
        self.player_ready = True
        self.player_box.set_visibility(True)
        self.player_missing.set_visibility(False)
        self.render_views()

    async def _player_error(self, event: events.GenericEventArguments) -> None:
        args = event.args if isinstance(event.args, dict) else {}
        failed_url = args.get("source")
        if (
            args.get("code") not in (3, 4)
            or not isinstance(failed_url, str)
            or not self.playback_url
            or not failed_url.endswith(self.playback_url)
        ):
            return
        source = self.playback_source
        if not self.player_ready or not source or self.transcoded_for == source:
            return
        self.transcoded_for = source
        await self.refresh_player(force=True)

    # --------------------------------------------------------------- render

    def refresh_state(self) -> None:
        """Render everything that depends on the session state."""
        self.refreshing = True
        try:
            state = self.session.state
            self.processed.set_value(state.processed_text)
            self.artifact.set_value(state.artifact_text)
            self.keyterms.set_value(state.keyterms_prompt)
            self.context.set_value(state.context_prompt)
            self._update_term_count()
            self.render_history()
            self.render_speakers()
            self._show_mode()
            self._apply_view()
            self.render_views()
            self.update_header()
            self._refresh_gates()
        finally:
            self.refreshing = False

    def update_header(self) -> None:
        """Show the file name on top and the session details at the bottom."""
        state = self.session.state
        self.title_label.set_text(self.session.display_title())
        parts = []
        created = self.session.created_at()
        if created is not None:
            parts.append(human_datetime(created))
        if state.result is not None:
            if not self.dirty and state.saved_at is not None:
                parts.append(f"сохранено {state.saved_at:%H:%M}")
            if self.session.is_legacy:
                parts.append("сессия Gradio, изменения сохранятся копией")
        self.status_label.set_text(" · ".join(parts))
        dirty = self.dirty and state.result is not None
        self.unsaved_label.set_visibility(dirty)
        self.save_button.set_visibility(dirty)
        self.folder_link.set_visibility(self.session.session_file is not None)

    def _show_mode(self) -> None:
        has_result = self.session.state.result is not None
        self.start_view.set_visibility(not has_result)
        self.work_view.set_visibility(has_result)
        if has_result != self._recognition_in_side:
            target = self.recognition_slot if has_result else self.start_slot
            self.recognition_card.move(target_container=target)
            self._recognition_in_side = has_result
            # The library stays a secondary action; settings keep their state.
            self.sessions_expansion.set_value(False)
        for element in (
            self.recognition_expansion,
            self.processing_section,
        ):
            element.set_visibility(has_result)
        self.speakers_expansion.set_visibility(has_result or bool(self.speaker_fields))
        self.rename_button.set_visibility(has_result)

    def _view_options(self) -> dict[str, str]:
        options = {"text": "Текст", "compare": "Сравнение"}
        if self.session.state.artifact_text.strip():
            options["artifact"] = "Реферат"
        if self.review is not None:
            options["review"] = "Правки шага"
        return options

    def change_view(self, value: str | None) -> None:
        """Switch the main text view."""
        if self.refreshing or not value or value == self.view:
            return
        if self.view == "review" and value != "review":
            self.review = None
        if (self.view == "artifact") != (value == "artifact"):
            self.export_choice = None
        self.view = value
        self.edit_mode = False
        self._apply_view()
        self.render_views()

    def _apply_view(self) -> None:
        options = self._view_options()
        if self.view not in options:
            self.view = "text"
        self.view_toggle.set_options(options, value=self.view)
        view = self.view
        two_panes = view in {"text", "compare"}
        has_processed = bool(self.session.state.processed_text.strip())
        self.source_pane.set_visibility(two_panes)
        self.processed_pane.set_visibility(two_panes)
        self.artifact_pane.set_visibility(view == "artifact")
        self.review_pane.set_visibility(view == "review")
        self.review_bar.set_visibility(view == "review" and self.review is not None)
        if two_panes:
            self.panes.classes(remove="single")
        else:
            self.panes.classes(add="single")
        self.sync_scroll.set_visibility(two_panes)
        editing = self.edit_mode and view == "text"
        self.editor_controls.set_visibility(editing)
        self.processed.set_visibility(editing)
        self.processed_view.set_visibility(not editing)
        self.edit_toggle.set_visibility(view == "text" and has_processed)
        self.edit_toggle.set_text("Готово" if editing else "Редактировать текстом")
        self.processed_title.set_text(
            "Обработка" if view == "text" else "Обработка: отличия"
        )

    def _source_segments(self) -> list[Segment]:
        result = self.session.state.result
        if result is None:
            return []
        if not result.utterances:
            return (
                [Segment(0, None, result.full_text, source_span=(0, 0))]
                if result.full_text
                else []
            )
        return [
            Segment(
                index,
                self.session.speaker_label(item.speaker),
                item.text,
                item.start_ms,
                item.end_ms,
                source_span=(index, index),
            )
            for index, item in enumerate(result.utterances)
        ]

    def _edit_segments(self, text: str | None = None) -> list[Segment]:
        current = self.session.state.processed_text
        references = [
            version
            for item in self.session.state.history
            if item.kind == "edit"
            for version in (item.text_before, item.text_after)
            if version.strip()
        ]
        if text is not None and text != current:
            references.append(current)
        return processed_segments(
            current if text is None else text,
            self._source_segments(),
            reference_texts=references,
        )

    def render_views(self) -> None:
        """Render the visible text views."""
        state = self.session.state
        if state.result is None:
            return
        source = self._source_segments()
        for pane in (self.source_view, self.processed_view):
            pane.classes(
                add="segment-list" if self.view == "text" else None,
                remove="segment-list" if self.view != "text" else None,
            )
        has_processed = bool(state.processed_text.strip())
        if self.view == "compare":
            if has_processed:
                key = (state.transcript_text, state.processed_text)
                cached = self._compare_cache
                if cached is not None and cached[0] == key:
                    left, right = cached[1], cached[2]
                else:
                    left = right = '<div class="seg-empty">Сравнение готовится…</div>'
                    if self._compare_pending != key:
                        self._compare_pending = key
                        background_tasks.create(self._prepare_compare(key))
                self.source_view.set_content(f'<div class="diff-body">{left}</div>')
                self.processed_view.set_content(f'<div class="diff-body">{right}</div>')
            else:
                self.source_view.set_content(
                    render_segments(
                        source, colors={}, playable=False, editable=False, empty=""
                    )
                )
                self.processed_view.set_content(
                    '<div class="seg-empty">Сравнивать пока не с чем: '
                    "постобработка ещё не выполнялась.</div>"
                )
        elif self.view == "text":
            edited = self._edit_segments() if has_processed else []
            was_processed = any(item.kind == "edit" for item in state.history)
            colors = speaker_colors(source, edited)
            self.source_view.set_content(
                render_segments(
                    source,
                    colors=colors,
                    playable=self.player_ready,
                    editable=not (has_processed or was_processed)
                    and bool(state.result.utterances),
                    empty="Распознанный текст пуст.",
                )
            )
            self.processed_view.set_content(
                render_segments(
                    edited,
                    colors=colors,
                    playable=self.player_ready,
                    editable=True,
                    empty="Обработанный текст пуст."
                    if was_processed
                    else "Постобработка ещё не выполнялась. Выберите задачу на панели "
                    "справа и нажмите «Применить».",
                )
            )
        if self.view == "review" and self.review is not None:
            review = self.review
            self.review_title.set_text(f"Правки шага «{review.label}»")
            total = change_count(review.ops)
            self.review_label.set_text(
                f"Правок: {total}, осталось просмотреть: {review.pending}. "
                "✓ — принять, ✕ — отклонить."
            )
            self.review_view.set_content(
                render_unified(review.ops, decisions=review.decisions, interactive=True)
            )

    async def _prepare_compare(self, key: tuple[str, str]) -> None:
        """Compare the source and the edit in a worker thread, then show it."""
        try:
            left, right = await run.io_bound(
                lambda: render_side_by_side(diff_ops(*key))
            )
        except Exception:
            logger.exception("Could not compare texts")
            left = right = (
                '<div class="seg-empty">Не удалось построить сравнение.</div>'
            )
        finally:
            if self._compare_pending == key:
                self._compare_pending = None
        self._compare_cache = (key, left, right)
        state = self.session.state
        if (
            self.view == "compare"
            and (state.transcript_text, state.processed_text) == key
        ):
            self.render_views()

    def render_history(self) -> None:
        """Show the history steps; a click opens the changes of a step."""
        history = self.session.state.history
        self.history_container.clear()
        with self.history_container:
            if not history:
                ui.label("Шагов пока нет.").classes("text-xs text-slate-500")
            for index, item in enumerate(history):
                last = index == len(history) - 1
                artifact = item.kind == "artifact"
                details = item.timestamp + (" · реферат" if artifact else "")
                if last:
                    details += " · текущий"
                with (
                    ui.row()
                    .classes(
                        "history-item w-full items-center no-wrap gap-2"
                        + (" current" if last else "")
                    )
                    .on("click", partial(self.open_step, index))
                ):
                    with ui.column().classes("gap-0 min-w-0"):
                        ui.label(item.task_label).classes("text-sm ellipsis-1")
                        ui.label(details).classes("text-xs text-slate-500")

    async def open_step(self, index: int) -> None:
        """Show the changes of one history step and offer to return to it."""
        history = self.session.state.history
        if not 0 <= index < len(history):
            return
        item = history[index]
        diff_view = None
        ops: list[DiffOp] = []
        if item.kind != "artifact":
            ops = await run.io_bound(diff_ops, item.text_before, item.text_after)
        with (
            self.dialog_host,
            ui.dialog() as dialog,
            ui.card().classes("w-[860px] max-w-full gap-3"),
        ):
            ui.label(f"Шаг {index + 1}. {item.task_label}").classes("dialog-title")
            if item.kind == "artifact":
                ui.label(f"{item.timestamp} · реферат").classes(
                    "text-xs text-slate-500"
                )
                ui.label(item.text_after).classes("step-diff whitespace-pre-wrap")
            else:
                ui.label(f"{item.timestamp} · правок: {change_count(ops)}").classes(
                    "text-xs text-slate-500"
                )
                diff_view = ui.html(render_unified(ops), sanitize=False).classes(
                    "step-diff diff-body"
                )

            async def revert() -> None:
                dialog.close()
                await self.revert_to(index)

            with ui.row().classes("w-full justify-end gap-2"):
                if index < len(history) - 1:
                    ui.button("Вернуться к этому шагу", on_click=revert).props(
                        "outline no-caps"
                    )
                ui.button("Закрыть", on_click=dialog.close).props("flat")
        dialog.open()
        if diff_view is not None:
            self._scroll_to_change(diff_view)

    @staticmethod
    def _scroll_to_change(element: ui.element, following: bool = False) -> None:
        """Scroll a diff view to its first change, or to the next one."""
        mode = "true" if following else "false"
        ui.run_javascript(f"""
            setTimeout(() => {{
                const box = getHtmlElement({element.id});
                if (!box) return;
                const pending = box.querySelectorAll('.hunk');
                const marks = [...(pending.length ? pending
                    : box.querySelectorAll('del.diff-del, ins.diff-ins'))];
                if (!marks.length) return;
                let target = marks[0];
                if ({mode}) {{
                    const middle = box.getBoundingClientRect().top
                        + box.clientHeight / 2 + 4;
                    target = marks.find(
                        (node) => node.getBoundingClientRect().top > middle
                    ) || marks[0];
                }}
                target.scrollIntoView({{block: 'center', behavior: 'smooth'}});
                target.classList.add('hunk-focus');
                setTimeout(() => target.classList.remove('hunk-focus'), 1200);
            }}, 150);
        """)

    def render_speakers(self) -> None:
        """Show recognised speakers and extra fields for the requested count."""
        state = self.session.state
        if self._speaker_state is not state:
            self._speaker_state = state
            self._speaker_names = dict(state.speaker_mapping)
        else:
            self._speaker_names.update(
                (speaker, field.value or "")
                for speaker, field in self.speaker_fields.items()
            )
        self.speaker_container.clear()
        self.speaker_fields.clear()
        speakers = list(self.session.speaker_samples())
        count = min(20, int(self.options["speakers"].value or 0))
        for index in range(count):
            if len(speakers) >= count:
                break
            speaker = chr(ord("A") + index)
            if speaker not in speakers:
                speakers.append(speaker)
        with self.speaker_container:
            if not speakers:
                ui.label("Спикеры не определены.").classes("text-xs text-slate-500")
            for speaker in speakers:
                with ui.column().classes("speaker-row w-full gap-0"):
                    self.speaker_fields[speaker] = ui.input(
                        self.session.default_speaker_label(speaker),
                        value=self._speaker_names.get(
                            speaker, state.speaker_mapping.get(speaker, "")
                        ),
                        placeholder="Имя или роль",
                    ).classes("w-full")
                    with ui.row().classes("role-links"):
                        for role in _ROLE_TEMPLATES:
                            ui.label(role).classes("role-link").on(
                                "click", partial(self.fill_role, speaker, role)
                            )
        for element in self.speaker_fields.values():
            element.set_enabled(not self.busy)

    def fill_role(self, speaker: str, role: str) -> None:
        """Fill a role name, numbering it if another speaker already has it."""
        taken = {
            (field.value or "").strip()
            for other, field in self.speaker_fields.items()
            if other != speaker
        }
        name, number = role, 2
        while name in taken:
            name, number = f"{role} {number}", number + 1
        self.speaker_fields[speaker].set_value(name)

    # ---------------------------------------------------------------- misc

    def install_scroll_sync(self) -> None:
        """Synchronize matching replies, including merged or shortened paragraphs."""
        enabled = "true" if self.sync_scroll.value else "false"
        ui.run_javascript(f"""
            requestAnimationFrame(() => {{
                const left = getHtmlElement({self.source_view.id});
                const right = getHtmlElement({self.processed_view.id});
                if (!left || !right) return;
                left.dataset.syncEnabled = '{enabled}';
                if (left.dataset.syncAttached) return;
                left.dataset.syncAttached = '1';
                const anchors = (pane) =>
                    [...pane.querySelectorAll('[data-source-first]')];
                const top = (node, pane) => node.getBoundingClientRect().top
                    - pane.getBoundingClientRect().top + pane.scrollTop;
                const position = (pane) => {{
                    const nodes = anchors(pane);
                    if (!nodes.length) return null;
                    const line = pane.scrollTop + 8;
                    const node = nodes.find((item) =>
                        top(item, pane) + item.getBoundingClientRect().height > line)
                        || nodes[nodes.length - 1];
                    const first = Number(node.dataset.sourceFirst);
                    const last = Number(node.dataset.sourceLast);
                    const fraction = Math.max(0, Math.min(1,
                        (line - top(node, pane)) /
                        Math.max(1, node.getBoundingClientRect().height)));
                    return first + fraction * (last - first + 1);
                }};
                const destination = (pane, point) => {{
                    const nodes = anchors(pane);
                    if (!nodes.length) return null;
                    const node = nodes.find((item) =>
                        point >= Number(item.dataset.sourceFirst) &&
                        point < Number(item.dataset.sourceLast) + 1)
                        || nodes.find((item) =>
                            Number(item.dataset.sourceFirst) > point)
                        || nodes[nodes.length - 1];
                    const first = Number(node.dataset.sourceFirst);
                    const last = Number(node.dataset.sourceLast);
                    const fraction = Math.max(0, Math.min(1,
                        (point - first) / (last - first + 1)));
                    return top(node, pane)
                        + fraction * node.getBoundingClientRect().height - 8;
                }};
                const sync = (source, target) => {{
                    if (left.dataset.syncEnabled !== 'true') return;
                    if (target.offsetParent === null) return;
                    if (source.dataset.syncPosition !== undefined) {{
                        const expected = Number(source.dataset.syncPosition);
                        delete source.dataset.syncPosition;
                        if (Math.abs(source.scrollTop - expected) < 1) return;
                    }}
                    const point = position(source);
                    if (point === null) return;
                    const desired = destination(target, point);
                    if (desired === null) return;
                    const clamped = Math.max(0, Math.min(desired,
                        target.scrollHeight - target.clientHeight));
                    if (Math.abs(target.scrollTop - clamped) < 1) return;
                    target.dataset.syncPosition = String(clamped);
                    target.scrollTop = clamped;
                }};
                left.addEventListener('scroll', () => sync(left, right));
                right.addEventListener('scroll', () => sync(right, left));
            }});
        """)

    async def _on_key(self, event: events.KeyEventArguments) -> None:
        if (
            event.action.keydown
            and not event.action.repeat
            and event.modifiers.ctrl
            and event.key.enter
        ):
            await self.postprocess()

    def open_help(self) -> None:
        """Show the short user guide."""
        with (
            self.dialog_host,
            ui.dialog() as dialog,
            ui.card().classes("w-[760px] max-w-full help-dialog"),
        ):
            ui.markdown(_HELP)
            ui.button("Закрыть", on_click=dialog.close).props("flat")
        dialog.open()

    def open_api(self) -> None:
        """Show the API key settings."""
        with (
            self.dialog_host,
            ui.dialog() as dialog,
            ui.card().classes("w-[480px] max-w-full gap-4"),
        ):
            ui.label("API-ключи").classes("dialog-title")
            status = ui.label(_key_status_text()).classes("text-sm")
            inputs = [
                ui.input(name, password=True, password_toggle_button=True).classes(
                    "w-full"
                )
                for name in ("AssemblyAI API key", "Deepgram API key", "OpenAI API key")
            ]

            async def save_keys() -> None:
                values = tuple(field.value or "" for field in inputs)
                error = _validate_keys(values)
                if error:
                    status.set_text(error)
                    return
                try:
                    await run.io_bound(
                        save_api_keys,
                        assemblyai_api_key=values[0],
                        deepgram_api_key=values[1],
                        openai_api_key=values[2],
                    )
                except OSError:
                    logger.exception("Could not save API keys")
                    status.set_text(
                        "Не удалось сохранить ключи. Проверьте права на папку профиля."
                    )
                    return
                for field in inputs:
                    field.set_value("")
                status.set_text("Сохранено. " + _key_status_text())

            with ui.row():
                ui.button("Сохранить ключи", on_click=save_keys)
                ui.button("Закрыть", on_click=dialog.close).props("flat")
        dialog.open()

    def cleanup(self) -> None:
        """Delete an unused dropped file when the tab closes."""
        if not self.busy:
            self._discard_pending()

    async def load_initial(self) -> None:
        """Fill the library and resume the last opened session."""
        await self.refresh_library()
        path = await run.io_bound(self.session.startup_path, self.entries)
        if path is not None:
            await self.load_path(path)
        self.install_scroll_sync()


async def build_page() -> None:
    """Build an independent application session for this client connection."""
    page = TranscriberPage()
    page.build()
    await ui.context.client.connected()
    await page.load_initial()


def _configure_runtime() -> None:
    _LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    handler = RotatingFileHandler(
        _LOG_PATH,
        maxBytes=5 * 1024 * 1024,
        backupCount=2,
        encoding="utf-8",
    )
    logging.basicConfig(
        level=logging.INFO,
        handlers=[handler, logging.StreamHandler()],
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    # Existing media helpers already search PATH and the executable's directory.
    for directory in (
        APP_DIR / "tools" / "ffmpeg" / "bin",
        _ROOT.parent / "AssemblyAI_Portable" / "tools" / "ffmpeg" / "bin",
    ):
        if (directory / "ffmpeg.exe").is_file():
            os.environ["PATH"] = (
                str(directory) + os.pathsep + os.environ.get("PATH", "")
            )
    for variable in ("NO_PROXY", "no_proxy"):
        values = [v for v in os.environ.get(variable, "").split(",") if v]
        for host in ("localhost", "127.0.0.1", "::1"):
            if host not in values:
                values.append(host)
        os.environ[variable] = ",".join(values)
    removed = media.cleanup_cache(media.media_cache_dir())
    if removed:
        logger.info("Removed %d cached media entries", len(removed))


def _source_files() -> list[Path]:
    """Return the files whose change makes a running instance outdated."""
    if FROZEN:
        return [Path(sys.executable)]
    return [*_ROOT.glob("*.py"), *(_ROOT.parent / "src").rglob("*.py")]


def _choose_port(requested: int, build: str, open_browser: bool) -> int | None:
    """Pick the port for this start; ``None`` means the same build already runs.

    Args:
        requested: Port asked for on the command line.
        build: Fingerprint of the code on disk.
        open_browser: Whether an already running identical build may be opened.

    Returns:
        The port to serve on, or ``None`` if nothing has to be started.
    """
    if not instance.port_in_use(requested):
        return requested
    url = f"http://127.0.0.1:{requested}"
    running = instance.running_build(requested)
    if running == build:
        logger.info("Приложение уже запущено: %s — открываю его.", url)
        if open_browser:
            webbrowser.open(url)
        return None
    if running is not None and instance.request_shutdown(_RUN_DIR, requested):
        if instance.wait_until_free(requested):
            logger.info(
                "Остановлена устаревшая версия на порту %d, запускаю текущую.",
                requested,
            )
            return requested
    pid = instance.listening_pid(requested)
    port = instance.free_port(requested + 1)
    owner = f" (PID {pid})" if pid else ""
    # Never stop an unknown process: it may be an older build or another program.
    logger.warning(
        "Порт %d занят устаревшим экземпляром или другой программой%s. Текущая "
        "версия запускается на порту %d: http://127.0.0.1:%d. Чтобы освободить "
        "порт %d, завершите этот процесс в Диспетчере задач (вкладка "
        "«Подробности»).",
        requested,
        owner,
        port,
        port,
        requested,
    )
    return port


def _install_instance_routes(build: str, token: str) -> None:
    """Let a later start identify this build and stop it if it is outdated."""

    @nicegui_app.get(instance.BUILD_PATH, include_in_schema=False)
    def build_info() -> dict[str, str | int]:
        """Identify the running build."""
        return {"app": instance.APP_NAME, "build": build, "pid": os.getpid()}

    @nicegui_app.post(instance.SHUTDOWN_PATH, include_in_schema=False)
    def shutdown(request: Request) -> dict[str, bool]:
        """Stop this instance; only local processes can read the token."""
        offered = request.headers.get(instance.TOKEN_HEADER, "")
        if not secrets.compare_digest(offered, token):
            raise HTTPException(status_code=403, detail="Forbidden")
        nicegui_app.shutdown()
        return {"ok": True}


def main() -> None:
    """Launch the main local interface."""
    parser = argparse.ArgumentParser(description="Локальный интерфейс NiceGUI")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    _configure_runtime()
    build = instance.build_id(_source_files())
    port = _choose_port(args.port, build, not args.no_browser)
    if port is None:
        return
    token = instance.register_instance(_RUN_DIR, port, build)
    nicegui_app.on_shutdown(lambda: instance.unregister_instance(_RUN_DIR, port))
    _install_instance_routes(build, token)
    media.install_playback_route()
    ui.run(
        root=build_page,
        host="127.0.0.1",
        port=port,
        title="Расшифровка совещаний",
        language="ru",
        reload=False,
        show=not args.no_browser,
        show_welcome_message=False,
        loop="asyncio:SelectorEventLoop" if sys.platform == "win32" else "auto",
    )
