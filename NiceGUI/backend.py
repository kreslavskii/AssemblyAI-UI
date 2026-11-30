"""Session operations for the NiceGUI interface.

The ASR clients, LLM processing and exporters remain owned by ``src``.  This
module replaces only the application state and callbacks previously in app.py.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Collection
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime
from pathlib import Path

from NiceGUI import library
from NiceGUI.paths import LEGACY_SESSIONS_DIR, WORKSPACE_DIR
from NiceGUI.textdiff import diff_ops, rebuild, replace_paragraph
from src.postprocessor import PostProcessingTask, get_available_tasks, process_text
from src.transcriber import (
    LANGUAGE_OPTIONS,
    TranscriptionResult,
    Utterance,
    export_docx,
    export_interview_docx,
    export_json,
    export_md,
    export_srt,
    export_txt,
    transcribe_file,
)

_SESSIONS_ROOT = WORKSPACE_DIR / "sessions"
_SOURCE_SESSIONS_ROOT = LEGACY_SESSIONS_DIR
logger = logging.getLogger(__name__)
_EXPORTERS = {
    "txt": export_txt,
    "md": export_md,
    "srt": export_srt,
    "docx": export_docx,
    "interview_docx": export_interview_docx,
    "json": export_json,
}
_FORMAT_LABELS = {"Стенограмма интервью": "interview_docx"}
EXPORT_SOURCES = ("transcript", "processed", "artifact")
CORRECTION_LABEL = "Правки реплик"
_CORRECTION_COUNT_RE = re.compile(r"\((\d+)\)\s*$")
_MEDIA_KINDS = {"original", "cache"}
_BRACKETED_SPEAKER_RE = re.compile(r"^\s*\[([^\]]+)\]\s*:\s*(.*)$")
_PLAIN_SPEAKER_RE = re.compile(
    r"^\s*(Интервьюер(?:\s+\d+)?|Респондент)\s*:\s*(.*)$", re.IGNORECASE
)
_AUDIO_TAG_SYNONYMS = {
    "speech in the background": "background speech",
    "background voices": "background speech",
    "voices in the background": "background speech",
    "background conversation": "background speech",
    "ac": "air conditioning",
    "a/c": "air conditioning",
    "laugh": "laughter",
    "laughing": "laughter",
    "typing": "keyboard typing",
    "ringing phone": "phone ringing",
    "mic rustle": "microphone rustle",
}


class ProcessingError(RuntimeError):
    """An expected LLM-processing failure suitable for display to the user."""


@dataclass
class OperationHistoryItem:
    """One reversible edit or independent extraction result."""

    task_label: str
    text_before: str
    text_after: str
    timestamp: str = field(default_factory=lambda: datetime.now().strftime("%H:%M:%S"))
    kind: str = "edit"


@dataclass
class SessionState:
    """Mutable state belonging to one browser page, never to a module global."""

    result: TranscriptionResult | None = None
    speaker_mapping: dict[str, str] = field(default_factory=dict)
    session_id: str | None = None
    transcript_text: str = ""
    processed_text: str = ""
    artifact_text: str = ""
    history: list[OperationHistoryItem] = field(default_factory=list)
    keyterms_prompt: str = ""
    context_prompt: str = ""
    audio_file: str | None = None
    precompression_requested: bool = False
    status: str = "Сессия ещё не сохранена."
    media_path: str | None = None
    media_kind: str | None = None
    saved_at: datetime | None = None


def _parse_terms(text: str | None) -> list[str] | None:
    terms = [part.strip() for part in (text or "").replace("\n", ",").split(",")]
    return [term for term in terms if term] or None


def _safe_part(value: str) -> str:
    cleaned = re.sub(r"[^\w.-]+", "_", value, flags=re.UNICODE).strip("._")
    return cleaned[:60] or "audio"


def _positive_int(value: int | float | None) -> int | None:
    return int(value) if value is not None and int(value) > 0 else None


def _latest_text(history: list[OperationHistoryItem], kind: str) -> str:
    return next(
        (item.text_after for item in reversed(history) if item.kind == kind), ""
    )


def _task_kind(task: PostProcessingTask) -> str:
    return "artifact" if task == PostProcessingTask.SRBS_EXTRACTION else "edit"


def _history_from_dicts(items: list[dict]) -> list[OperationHistoryItem]:
    tasks = dict(get_available_tasks())
    history = []
    for item in items:
        if not isinstance(item, dict):
            continue
        label = str(item.get("task_label", ""))
        kind = str(item.get("kind", "edit"))
        if tasks.get(label) == PostProcessingTask.SRBS_EXTRACTION:
            kind = "artifact"
        history.append(
            OperationHistoryItem(
                task_label=label,
                text_before=str(item.get("text_before", "")),
                text_after=str(item.get("text_after", "")),
                timestamp=str(
                    item.get("timestamp", datetime.now().strftime("%H:%M:%S"))
                ),
                kind=kind,
            )
        )
    return history


def _result_from_dict(data: dict) -> TranscriptionResult:
    return TranscriptionResult(
        full_text=str(data.get("full_text", "")),
        utterances=[
            Utterance(
                speaker=str(item.get("speaker", "")),
                text=str(item.get("text", "")),
                start_ms=int(item["start_ms"])
                if item.get("start_ms") is not None
                else None,
                end_ms=int(item["end_ms"]) if item.get("end_ms") is not None else None,
                channel=int(item["channel"])
                if item.get("channel") is not None
                else None,
            )
            for item in data.get("utterances", [])
            if isinstance(item, dict)
        ],
        raw_response=data.get("raw_response"),
        warnings=[str(warning) for warning in data.get("warnings", [])],
        provider=str(data.get("provider", "assemblyai")),
        model=data.get("model"),
        model_version=data.get("model_version"),
        request_id=data.get("request_id"),
        duration_ms=data.get("duration_ms"),
        channels=data.get("channels"),
        metadata=data.get("metadata") if isinstance(data.get("metadata"), dict) else {},
    )


def _result_from_display_text(text: str) -> TranscriptionResult:
    """Retain the existing speaker-aware DOCX/Markdown export behavior."""
    utterances: list[Utterance] = []
    speaker: str | None = None
    parts: list[str] = []

    def flush() -> None:
        nonlocal speaker, parts
        body = " ".join(part.strip() for part in parts if part.strip())
        if speaker is not None and body:
            utterances.append(Utterance(speaker, body, 0, 0))
        speaker, parts = None, []

    for line in text.splitlines():
        line = line.strip()
        if not line:
            flush()
            continue
        match = _BRACKETED_SPEAKER_RE.match(line) or _PLAIN_SPEAKER_RE.match(line)
        if match:
            flush()
            speaker, parts = match.group(1).strip(), [match.group(2).strip()]
        elif speaker is not None:
            parts.append(line)
    flush()
    return TranscriptionResult(full_text=text, utterances=utterances)


def _strip_selected_tags(result: TranscriptionResult, text: str) -> TranscriptionResult:
    tags = []
    for tag in _parse_terms(text) or []:
        clean = " ".join(
            tag.strip("[]").replace("_", " ").replace("-", " ").lower().split()
        )
        tags.append(_AUDIO_TAG_SYNONYMS.get(clean, clean))

    def strip(body: str) -> str:
        for tag in tags:
            pattern = r"\s+".join(re.escape(part) for part in tag.split())
            body = re.sub(rf"\[\s*{pattern}\s*\]", "", body, flags=re.IGNORECASE)
        return re.sub(r"\s+([,.;:!?])", r"\1", re.sub(r"[ \t]{2,}", " ", body)).strip()

    return replace(
        result,
        full_text=strip(result.full_text),
        utterances=[replace(item, text=strip(item.text)) for item in result.utterances],
    )


def _write_text(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8", newline="\n")


def _write_json(path: Path, payload: dict) -> None:
    _write_text(path, json.dumps(payload, ensure_ascii=False, indent=2))


def _media_from_payload(payload: dict) -> tuple[str | None, str | None]:
    """Return the linked recording; old sessions may still point to the source."""
    media = payload.get("media")
    if isinstance(media, dict) and media.get("path"):
        kind = media.get("kind")
        return str(media["path"]), kind if kind in _MEDIA_KINDS else "original"
    audio = payload.get("audio_file")
    if isinstance(audio, str) and audio and Path(audio).is_file():
        return audio, "original"
    return None, None


def _saved_at(payload: dict, path: Path) -> datetime | None:
    try:
        return datetime.fromisoformat(str(payload["updated_at"]))
    except (KeyError, ValueError):
        try:
            return datetime.fromtimestamp(path.stat().st_mtime)
        except OSError:
            return None


def _correction_count(label: str) -> int:
    match = _CORRECTION_COUNT_RE.search(label)
    return int(match.group(1)) if match else 1


class TranscriptionSession:
    """Synchronous application actions; the UI executes them with run.io_bound."""

    def __init__(
        self,
        *,
        sessions_root: Path | None = None,
        legacy_sessions_root: Path | None = None,
    ) -> None:
        self.sessions_root = Path(sessions_root or _SESSIONS_ROOT).resolve()
        self.legacy_sessions_root = Path(
            legacy_sessions_root or _SOURCE_SESSIONS_ROOT
        ).resolve()
        if self.sessions_root.is_relative_to(self.legacy_sessions_root):
            raise ValueError("Новые сессии должны храниться отдельно от импортируемых.")
        self.state = SessionState()
        self._payload: dict = {}
        self._save_dir: Path | None = None
        self._loaded_path: Path | None = None

    def new_session(self) -> None:
        """Forget the current session; saved files stay untouched."""
        self.state = SessionState()
        self._payload, self._save_dir, self._loaded_path = {}, None, None

    @property
    def session_file(self) -> Path | None:
        """Return the ``session.json`` that represents the current session."""
        if self._save_dir is not None:
            saved = self._save_dir / "session.json"
            if saved.is_file():
                return saved
        return self._loaded_path

    @property
    def is_legacy(self) -> bool:
        """Return whether the session was opened from the main application."""
        return self._save_dir is None and self._loaded_path is not None

    def display_title(self) -> str:
        """Return the name of the recognised file, as the user knows it."""
        if self.state.result is None:
            return "Новая расшифровка"
        name = library.file_name(self.state.audio_file)
        if name:
            return name
        if self.state.session_id:
            return library.parse_folder_name(self.state.session_id)[0]
        return "Расшифровка"

    def created_at(self) -> datetime | None:
        """Return the session creation time encoded in its folder name."""
        if not self.state.session_id:
            return None
        return library.parse_folder_name(self.state.session_id)[1]

    def library_entries(self) -> list[library.SessionEntry]:
        """List current and legacy sessions for the library without parsing them."""
        return library.scan_sessions(
            [(self.sessions_root, False), (self.legacy_sessions_root, True)]
        )

    def startup_path(self, entries: list[library.SessionEntry]) -> Path | None:
        """Resume the last opened session, or the newest if none is remembered."""
        if not entries:
            return None
        try:
            remembered = json.loads(
                (self.sessions_root.parent / "last_session.json").read_text(
                    encoding="utf-8-sig"
                )
            )
            if isinstance(remembered, dict):
                root = {
                    "current": self.sessions_root,
                    "legacy": self.legacy_sessions_root,
                }.get(remembered.get("root"))
                folder = remembered.get("directory")
                if (
                    root is not None
                    and isinstance(folder, str)
                    and folder not in {"", ".", ".."}
                    and Path(folder).name == folder
                ):
                    candidate = root / folder / "session.json"
                    if any(entry.path == candidate for entry in entries):
                        return candidate
        except (OSError, ValueError, TypeError):
            pass
        return entries[0].path

    def remember_session(self) -> None:
        """Remember an explicitly opened or saved session without rewriting it."""
        path = self.session_file
        if path is None:
            return
        roots = {self.sessions_root: "current", self.legacy_sessions_root: "legacy"}
        root = roots.get(path.parent.parent)
        if root is None:
            return
        marker = self.sessions_root.parent / "last_session.json"
        try:
            marker.parent.mkdir(parents=True, exist_ok=True)
            _write_json(marker, {"root": root, "directory": path.parent.name})
        except OSError:
            logger.warning("Не удалось запомнить открытую сессию", exc_info=True)

    def list_sessions(self) -> dict[str, str]:
        """Return current and legacy sessions without writing to either tree."""
        paths = []
        for root, label in (
            (self.sessions_root, "NiceGUI"),
            (self.legacy_sessions_root, "Основная"),
        ):
            if root.is_dir():
                paths.extend(
                    (path, label)
                    for path in root.glob("*/session.json")
                    if path.is_file()
                )
        paths.sort(key=lambda item: item[0].stat().st_mtime, reverse=True)
        return {str(path): f"{label} · {path.parent.name}" for path, label in paths}

    @staticmethod
    def default_speaker_label(speaker: str) -> str:
        """Return the provider label of a speaker before any renaming."""
        if ":" in speaker:
            channel, provider_speaker = speaker.split(":", 1)
            if channel.isdigit() and provider_speaker.isdigit():
                return f"Канал {int(channel) + 1}, Speaker {provider_speaker}"
        return f"Speaker {speaker}"

    def _speaker_label(self, speaker: str) -> str:
        if speaker in self.state.speaker_mapping:
            return self.state.speaker_mapping[speaker]
        return self.default_speaker_label(speaker)

    def speaker_label(self, speaker: str) -> str:
        """Return the displayed label of a speaker, including renaming."""
        return self._speaker_label(speaker)

    def speaker_samples(self) -> dict[str, str]:
        """Return the first reply of every speaker in order of appearance."""
        samples: dict[str, str] = {}
        if self.state.result is not None:
            for item in self.state.result.utterances:
                samples.setdefault(item.speaker, item.text)
        return samples

    def _transcript_display(self) -> str:
        result = self.state.result
        if result is None:
            return ""
        if result.utterances:
            return "\n\n".join(
                f"[{self._speaker_label(item.speaker)}]: {item.text}"
                for item in result.utterances
            )
        return result.full_text

    def _renamed_result(self) -> TranscriptionResult:
        if self.state.result is None:
            raise ValueError("Сначала распознайте файл или откройте сессию.")
        return replace(
            self.state.result,
            utterances=[
                replace(
                    item,
                    speaker=self.state.speaker_mapping.get(item.speaker, item.speaker),
                )
                for item in self.state.result.utterances
            ],
        )

    def load_session(self, path: Path | str) -> None:
        """Import a session in memory; its source directory remains read-only."""
        path = Path(path).resolve()
        if path.is_dir():
            path = path / "session.json"
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(payload, dict) or not isinstance(
            payload.get("transcription_result"), dict
        ):
            raise ValueError("Файл не содержит сохранённую сессию распознавания.")
        history = _history_from_dicts(payload.get("history", []))
        processed = str(payload.get("processed_text", ""))
        # Old extractions were stored as edits and sometimes occupied processed_text.
        if (
            history
            and history[-1].kind == "artifact"
            and processed == history[-1].text_after
        ):
            processed = _latest_text(history, "edit")
        elif not processed:
            processed = _latest_text(history, "edit")
        precompression = payload.get("precompression", {})
        own = path.parent.parent == self.sessions_root
        media_path, media_kind = _media_from_payload(payload)
        self.state = SessionState(
            result=_result_from_dict(payload["transcription_result"]),
            speaker_mapping={
                str(k): str(v) for k, v in payload.get("speaker_mapping", {}).items()
            },
            session_id=str(payload.get("session_id") or path.parent.name),
            processed_text=processed,
            artifact_text=str(
                payload.get("artifact_text") or _latest_text(history, "artifact")
            ),
            history=history,
            keyterms_prompt=str(payload.get("keyterms_prompt_text", "")),
            context_prompt=str(payload.get("context_prompt", "")),
            audio_file=payload.get("audio_file"),
            precompression_requested=bool(precompression.get("requested", False)),
            status="Сессия открыта."
            if own
            else "Открыта сессия Gradio: изменения сохранятся копией.",
            media_path=media_path,
            media_kind=media_kind,
            saved_at=_saved_at(payload, path),
        )
        self.state.transcript_text = self._transcript_display() or str(
            payload.get("transcript_text", "")
        )
        self._payload = payload
        self._loaded_path = path
        self._save_dir = path.parent if own else None

    def _ensure_save_dir(self) -> Path:
        if self._save_dir is None:
            sid = self.state.session_id
            if not sid or sid in {".", ".."} or Path(sid).name != sid:
                # Collisions are resolved below, so seconds are precise enough.
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                stem = Path(self.state.audio_file or "session").stem
                sid = f"{stamp}_{_safe_part(stem)}"
            candidate = self.sessions_root / sid
            index = 2
            while candidate.exists():
                candidate = self.sessions_root / f"{sid}_copy_{index}"
                index += 1
            self.state.session_id = candidate.name
            self._save_dir = candidate
        if self._save_dir.resolve().parent != self.sessions_root:
            raise ValueError("Папка сессии выходит за пределы рабочего хранилища.")
        self._save_dir.mkdir(parents=True, exist_ok=True)
        return self._save_dir

    def _remember_manual_edit(self) -> None:
        previous = _latest_text(self.state.history, "edit")
        if self.state.processed_text != previous:
            self.state.history.append(
                OperationHistoryItem(
                    task_label="Ручная правка",
                    text_before=previous or self.state.transcript_text,
                    text_after=self.state.processed_text,
                )
            )

    def save(self) -> Path | None:
        if self.state.result is None:
            return None
        self._remember_manual_edit()
        directory = self._ensure_save_dir()
        result = self.state.result
        renamed = self._renamed_result()
        exports = {}
        for fmt, exporter in _EXPORTERS.items():
            if fmt == "srt" and any(
                u.start_ms is None or u.end_ms is None for u in result.utterances
            ):
                continue
            filename = (
                "transcript_interview.docx"
                if fmt == "interview_docx"
                else f"transcript.{fmt}"
            )
            path = directory / filename
            exporter(renamed, path)
            exports[fmt] = str(path)
        full_json = None
        if result.raw_response is not None:
            full_path = directory / "transcript_full.json"
            _write_json(full_path, result.raw_response)
            full_json = str(full_path)
        _write_text(directory / "transcript_view.txt", self.state.transcript_text)
        processed_path = directory / "postprocess.txt"
        if self.state.processed_text.strip():
            _write_text(processed_path, self.state.processed_text)
        else:
            processed_path.unlink(missing_ok=True)

        postprocess = directory / "postprocess"
        steps_dir, artifacts_dir = postprocess / "steps", postprocess / "artifacts"
        steps_dir.mkdir(parents=True, exist_ok=True)
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        steps, artifacts = [], []
        expected_steps, expected_artifacts = set(), set()
        for index, item in enumerate(self.state.history, start=1):
            slug = _safe_part(item.task_label)
            step = steps_dir / f"{index:02d}_{item.kind}_{slug}.txt"
            _write_text(step, item.text_after)
            expected_steps.add(step)
            steps.append(
                {"task_label": item.task_label, "kind": item.kind, "path": str(step)}
            )
            if item.kind == "artifact":
                artifact = artifacts_dir / f"{index:02d}_{slug}.txt"
                _write_text(artifact, item.text_after)
                expected_artifacts.add(artifact)
                artifacts.append({"task_label": item.task_label, "path": str(artifact)})
        for folder, expected in (
            (steps_dir, expected_steps),
            (artifacts_dir, expected_artifacts),
        ):
            for obsolete in folder.glob("*.txt"):
                if obsolete not in expected:
                    obsolete.unlink()
        latest_paths = {}
        for name, text in (
            ("latest", self.state.processed_text),
            ("latest_artifact", self.state.artifact_text),
        ):
            path = postprocess / f"{name}.txt"
            if text.strip():
                _write_text(path, text)
                latest_paths[name] = str(path)
            else:
                path.unlink(missing_ok=True)
                latest_paths[name] = None

        conditioning = result.metadata.get("audio_conditioning")
        if not isinstance(conditioning, dict) and isinstance(result.raw_response, dict):
            conditioning = result.raw_response.get("_client_audio_conditioning")
        conditioning = conditioning if isinstance(conditioning, dict) else None
        precompression = dict(self._payload.get("precompression", {}))
        precompression.update(
            {
                "requested": self.state.precompression_requested,
                "applied": conditioning is not None
                or bool(precompression.get("applied")),
                "preset": conditioning.get("preset")
                if conditioning
                else precompression.get("preset"),
                "version": conditioning.get("version")
                if conditioning
                else precompression.get("version"),
            }
        )
        now = datetime.now().isoformat(timespec="seconds")
        payload = {
            **self._payload,
            "version": 3,
            "session_id": self.state.session_id,
            "created_at": self._payload.get("created_at", now),
            "updated_at": now,
            "audio_file": self.state.audio_file,
            "transcript_text": self.state.transcript_text,
            "processed_text": self.state.processed_text,
            "artifact_text": self.state.artifact_text,
            "history": [asdict(item) for item in self.state.history],
            "keyterms_prompt_text": self.state.keyterms_prompt,
            "context_prompt": self.state.context_prompt,
            "precompression": precompression,
            "speaker_mapping": self.state.speaker_mapping,
            "transcription_result": asdict(result),
            "full_transcript_json": full_json,
            "exports": exports,
            "postprocess_artifacts": {
                **latest_paths,
                "steps": steps,
                "artifacts": artifacts,
            },
            "media": {"path": self.state.media_path, "kind": self.state.media_kind}
            if self.state.media_path
            else None,
        }
        _write_json(directory / "session.json", payload)
        self._payload = payload
        self.state.saved_at = datetime.fromisoformat(now)
        warnings = "\n".join(result.warnings)
        self.state.status = "Сохранено." + (f"\n{warnings}" if warnings else "")
        self.remember_session()
        return directory

    def transcribe(self, options: dict) -> None:
        """Invoke existing ASR with the same options as the Gradio interface."""
        audio_file = options.get("audio_file") or self.state.audio_file
        if not audio_file:
            raise ValueError("Выберите аудио- или видеофайл.")
        model = options.get("model_label", "Universal-2")
        tags_label = options.get("remove_audio_tags_label", "Оставить звуки и шумы")
        remove_all = tags_label in {"Удалить все звуки и шумы", "all"}
        selected_tags = tags_label in {"Удалить только выбранные", "selected"}
        keyterms = options.get("keyterms_prompt_str", self.state.keyterms_prompt)
        context = options.get("prompt", self.state.context_prompt)
        improved = bool(options.get("improved_diarization", False))
        nova_model = options.get("nova_diarize_model_label", "v2")
        nova_model = {
            "Версия 2 — закреплённая (v2)": "v2",
            "Последняя версия (latest)": "latest",
            "Версия 1 (v1)": "v1",
        }.get(nova_model, nova_model)
        result = transcribe_file(
            audio_file,
            language=LANGUAGE_OPTIONS.get(
                options.get("language_label", "Автоопределение")
            ),
            speakers_expected=_positive_int(options.get("speakers")),
            model_key=model,
            filter_profanity=bool(options.get("filter_profanity", False)),
            disfluencies=bool(options.get("disfluencies", False)),
            prompt=context or None,
            multichannel=bool(options.get("multichannel", False)),
            keyterms_prompt=_parse_terms(keyterms),
            temperature=options.get("temperature", 0.0),
            remove_audio_tags="all" if remove_all else None,
            min_speakers_expected=_positive_int(options.get("min_speakers")),
            max_speakers_expected=_positive_int(options.get("max_speakers")),
            flexible_speakers=bool(options.get("flexible_speakers", False)),
            use_two_stage_clustering=True if improved else None,
            diarization_method="experimental" if improved else None,
            precompression=bool(options.get("precompression", False)),
            nova_diarize_model=nova_model,
            nova_numerals=bool(options.get("nova_numerals", False)),
            nova_smart_format=bool(options.get("nova_smart_format", True)),
            nova_utt_split=(
                float(options.get("nova_utt_split", 0.8))
                if options.get("nova_utt_split_enabled", False)
                else None
            ),
        )
        if model != "Nova-3" and selected_tags:
            result = _strip_selected_tags(
                result, options.get("remove_audio_tags_custom_str", "")
            )
        media_kind = options.get("media_kind")
        self.state = SessionState(
            result=result,
            speaker_mapping={
                speaker: name.strip()
                for speaker, name in zip(
                    dict.fromkeys(item.speaker for item in result.utterances),
                    options.get("speaker_names", []),
                )
                if name.strip()
            },
            audio_file=str(audio_file),
            keyterms_prompt=keyterms,
            context_prompt=context,
            precompression_requested=bool(options.get("precompression", False)),
            media_path=str(audio_file),
            media_kind=media_kind if media_kind in _MEDIA_KINDS else "original",
        )
        self._payload, self._save_dir, self._loaded_path = {}, None, None
        self.state.transcript_text = self._transcript_display()
        self.save()

    def postprocess(self, task_label: str, language_label: str) -> None:
        task = dict(get_available_tasks()).get(task_label)
        if task is None:
            raise ValueError(f"Неизвестная задача: {task_label}")
        text = self.state.processed_text or self.state.transcript_text
        if not text.strip():
            raise ValueError("Нет текста для обработки.")
        self._remember_manual_edit()
        result = process_text(
            text,
            task,
            word_boost=_parse_terms(self.state.keyterms_prompt),
            source_language=language_label,
            context_hint=self.state.context_prompt,
        )
        if not result.success:
            raise ProcessingError(f"Ошибка обработки: {result.error_message}")
        kind = _task_kind(task)
        self.state.history.append(
            OperationHistoryItem(task_label, text, result.processed_text, kind=kind)
        )
        if kind == "artifact":
            self.state.artifact_text = result.processed_text
        else:
            self.state.processed_text = result.processed_text
        self.save()

    def rename_speakers(self, mapping: dict[str, str]) -> None:
        if self.state.result is None:
            raise ValueError("Сначала распознайте файл или откройте сессию.")
        speakers = dict.fromkeys(item.speaker for item in self.state.result.utterances)
        replacements = {}
        new_mapping = {}
        for speaker in speakers:
            old_label = self._speaker_label(speaker)
            new_label = str(mapping.get(speaker, "")).strip() or f"Speaker {speaker}"
            new_mapping[speaker] = new_label
            replacements[f"Speaker {speaker}"] = new_label
            replacements[old_label] = new_label
            if not old_label.startswith("Speaker "):
                replacements[f"Speaker {old_label}"] = new_label

        def rename(text: str) -> str:
            pattern = re.compile(r"^(\s*)\[([^\]\r\n]+)\](\s*:\s*)", re.MULTILINE)
            return pattern.sub(
                lambda match: (
                    f"{match.group(1)}["
                    f"{replacements.get(match.group(2).strip(), match.group(2))}]"
                    f"{match.group(3)}"
                ),
                text,
            )

        self.state.speaker_mapping = new_mapping
        self.state.transcript_text = self._transcript_display()
        self.state.processed_text = rename(self.state.processed_text)
        self.state.artifact_text = rename(self.state.artifact_text)
        for item in self.state.history:
            item.text_before, item.text_after = (
                rename(item.text_before),
                rename(item.text_after),
            )
        self.save()

    def undo(self) -> None:
        self._remember_manual_edit()
        if self.state.history:
            self.state.history.pop()
        self.state.processed_text = _latest_text(self.state.history, "edit")
        self.state.artifact_text = _latest_text(self.state.history, "artifact")
        self.save()

    def restore(self) -> None:
        self.state.processed_text = self.state.artifact_text = ""
        self.state.history.clear()
        self.save()

    def revert_to(self, index: int) -> None:
        """Return to the result of one history step, dropping later steps.

        Args:
            index: Position of the step in the history.

        Raises:
            ValueError: If the step does not exist.
        """
        if not 0 <= index < len(self.state.history):
            raise ValueError("Шаг истории не найден.")
        del self.state.history[index + 1 :]
        self.state.processed_text = _latest_text(self.state.history, "edit")
        self.state.artifact_text = _latest_text(self.state.history, "artifact")
        self.save()

    def apply_review(
        self, step_index: int, original_after: str, rejected: Collection[int]
    ) -> None:
        """Keep the accepted changes of the last LLM step and revert the rest.

        Args:
            step_index: Index of the reviewed step; it must be the last step.
            original_after: Text returned by the LLM before any rejection.
            rejected: Hunk numbers of :func:`~NiceGUI.textdiff.diff_ops` between
                the step input and ``original_after`` that must be reverted.

        Raises:
            ValueError: If the step is not the last text-editing step.
        """
        history = self.state.history
        if step_index != len(history) - 1 or history[step_index].kind != "edit":
            raise ValueError("Отклонять правки можно только у последнего шага.")
        item = history[step_index]
        item.text_after = rebuild(diff_ops(item.text_before, original_after), rejected)
        self.state.processed_text = item.text_after
        self.save()

    def original_utterance_text(self, index: int) -> str | None:
        """Return the recognised text of a corrected reply, if it was changed."""
        if self.state.result is None:
            return None
        corrections = self.state.result.metadata.get("source_corrections", {})
        value = corrections.get(str(index)) if isinstance(corrections, dict) else None
        return str(value) if value is not None else None

    def correct_utterance(self, index: int, text: str) -> None:
        """Correct one recognised reply before any post-processing.

        The first recognised version is kept in the result metadata, so the
        correction can be reverted.

        Args:
            index: Utterance index.
            text: Corrected reply text; empty text deletes the reply.

        Raises:
            ValueError: If post-processing already exists or the reply is missing.
        """
        result = self.state.result
        if result is None:
            raise ValueError("Сначала распознайте файл или откройте сессию.")
        if self.state.processed_text.strip() or any(
            item.kind == "edit" for item in self.state.history
        ):
            raise ValueError("После постобработки исправляйте обработанный текст.")
        count = len(result.utterances)
        if not 0 <= index < count:
            raise ValueError("Реплика не найдена.")
        clean = " ".join(text.split())
        old = result.utterances[index]
        old_text = old.text
        if clean == old_text:
            return
        corrections = dict(result.metadata.get("source_corrections") or {})
        utterances = list(result.utterances)
        if clean:
            corrections.setdefault(str(index), old_text)
            if corrections[str(index)] == clean:
                del corrections[str(index)]
            utterances[index] = replace(old, text=clean)
            full_text = result.full_text
            if full_text.count(old_text) == 1:
                full_text = full_text.replace(old_text, clean)
        else:
            del utterances[index]
            corrections = {
                str(previous - (previous > index)): corrections[str(previous)]
                for previous in range(count)
                if previous != index and str(previous) in corrections
            }
            full_text = " ".join(item.text for item in utterances)
        metadata = {
            key: value
            for key, value in result.metadata.items()
            if key != "source_corrections"
        }
        if corrections:
            metadata["source_corrections"] = corrections
        self.state.result = replace(
            result, utterances=utterances, full_text=full_text, metadata=metadata
        )
        self.state.transcript_text = self._transcript_display()
        self.save()

    def correct_paragraph(self, index: int, text: str) -> None:
        """Correct one reply of the post-processed text.

        Consecutive corrections form one history step, so «Отменить» reverts
        them together.

        Args:
            index: Paragraph index of the post-processed text.
            text: Corrected reply text without the speaker label; empty text
                deletes the whole paragraph, including the label.

        Raises:
            ValueError: If there is no post-processed text or the reply is missing.
        """
        current = self.state.processed_text
        if not current.strip():
            raise ValueError("Постобработка ещё не выполнялась.")
        self._remember_manual_edit()
        try:
            updated = replace_paragraph(current, index, text)
        except IndexError as exc:
            raise ValueError("Реплика не найдена.") from exc
        if updated == current:
            return
        history = self.state.history
        last = history[-1] if history else None
        if (
            last
            and last.kind == "edit"
            and last.task_label.startswith(CORRECTION_LABEL)
        ):
            last.text_after = updated
            last.task_label = (
                f"{CORRECTION_LABEL} ({_correction_count(last.task_label) + 1})"
            )
            last.timestamp = datetime.now().strftime("%H:%M:%S")
        else:
            history.append(
                OperationHistoryItem(f"{CORRECTION_LABEL} (1)", current, updated)
            )
        self.state.processed_text = updated
        self.save()

    def link_media(self, path: str | Path, kind: str) -> None:
        """Link a recording for playback and remember it in the session.

        Args:
            path: Recording to play.
            kind: ``original`` for the user's file, ``cache`` for a local copy.

        Raises:
            ValueError: If ``kind`` is unknown.
        """
        if kind not in _MEDIA_KINDS:
            raise ValueError(f"Неизвестный тип записи: {kind}")
        self.state.media_path, self.state.media_kind = str(path), kind
        if self.state.result is not None:
            self.save()

    def _export_text(self, source: str | None) -> tuple[str, str | None]:
        if source is None:
            if (
                self.state.history
                and self.state.history[-1].kind == "artifact"
                and self.state.artifact_text.strip()
            ):
                return "artifact", self.state.artifact_text
            if self.state.processed_text.strip():
                return "postprocess", self.state.processed_text
            return "transcript", None
        if source not in EXPORT_SOURCES:
            raise ValueError(f"Неизвестный источник экспорта: {source}")
        if source == "processed":
            if not self.state.processed_text.strip():
                raise ValueError("Постобработка ещё не выполнялась.")
            return "postprocess", self.state.processed_text
        if source == "artifact":
            if not self.state.artifact_text.strip():
                raise ValueError("Реферата пока нет.")
            return "artifact", self.state.artifact_text
        return "transcript", None

    def export(self, fmt: str, source: str | None = None) -> Path:
        """Export the session in one format.

        Args:
            fmt: Format key or label, e.g. ``docx``.
            source: ``transcript``, ``processed`` or ``artifact``; ``None``
                keeps the earlier choice by the last operation.  SRT always
                uses the recognised replies and their timestamps.

        Returns:
            Path of the exported file.

        Raises:
            ValueError: If the format, the source or the result is missing.
        """
        fmt = _FORMAT_LABELS.get(fmt, fmt.lower())
        if fmt not in _EXPORTERS:
            raise ValueError(f"Неизвестный формат экспорта: {fmt}")
        if self.state.result is None:
            raise ValueError("Нет результата для экспорта.")
        if source is not None and source not in EXPORT_SOURCES:
            raise ValueError(f"Неизвестный источник экспорта: {source}")
        self.save()
        directory = self._ensure_save_dir()
        # Decide after saving: a pending manual edit becomes the last step.
        kind, text = self._export_text(source)
        if fmt == "srt" or text is None:
            filename = (
                "transcript_interview.docx"
                if fmt == "interview_docx"
                else f"transcript.{fmt}"
            )
            return _EXPORTERS[fmt](self._renamed_result(), directory / filename)
        exports_dir = directory / "exports"
        exports_dir.mkdir(exist_ok=True)
        filename = (
            f"{kind}_interview.docx" if fmt == "interview_docx" else f"{kind}.{fmt}"
        )
        path = exports_dir / filename
        if fmt == "txt":
            _write_text(path, text)
        elif fmt == "json":
            _write_json(
                path, {"kind": kind, "text": text, "session_id": self.state.session_id}
            )
        else:
            _EXPORTERS[fmt](_result_from_display_text(text), path)
        return path
