"""Provider-independent transcription orchestration and export."""

__all__ = (
    "LANGUAGE_OPTIONS",
    "MODEL_OPTIONS",
    "SUPPORTED_MEDIA_FILE_TYPES",
    "PrecompressionError",
    "TranscriptionResult",
    "Utterance",
    "export_docx",
    "export_interview_docx",
    "export_json",
    "export_md",
    "export_srt",
    "export_txt",
    "format_speaker_text",
    "transcribe_file",
)

import json
import logging
import os
import shutil
import subprocess
import tempfile
import time
import zipfile
from contextlib import suppress
from datetime import date
from pathlib import Path
from xml.sax.saxutils import escape as xml_escape

import assemblyai as aai
import httpx
from markdown_it import MarkdownIt

from src.asr.models import TranscriptionResult, Utterance
from src.config import require_provider_api_key

logger = logging.getLogger(__name__)

_MARKDOWN = MarkdownIt("commonmark", {"html": False}).enable(
    ["strikethrough", "table"]
)

_DIRECT_AUDIO_UPLOAD_SUFFIXES = {
    ".3ga",
    ".8svx",
    ".aac",
    ".ac3",
    ".aif",
    ".aiff",
    ".alac",
    ".amr",
    ".ape",
    ".au",
    ".dss",
    ".flac",
    ".m4a",
    ".m4b",
    ".m4p",
    ".m4r",
    ".mp3",
    ".mp2",
    ".mpga",
    ".mogg",
    ".oga",
    ".ogg",
    ".opus",
    ".qcp",
    ".ts",
    ".tta",
    ".voc",
    ".wav",
    ".wma",
    ".wv",
}

_VIDEO_UPLOAD_SUFFIXES = {
    ".3g2",
    ".3gp",
    ".avi",
    ".flv",
    ".m2ts",
    ".m4v",
    ".mkv",
    ".mov",
    ".mp4",
    ".mpeg",
    ".mpg",
    ".mts",
    ".mxf",
    ".ogv",
    ".ts",
    ".webm",
    ".wmv",
}

_KNOWN_MEDIA_SUFFIXES = _DIRECT_AUDIO_UPLOAD_SUFFIXES | _VIDEO_UPLOAD_SUFFIXES

# Experimental preset. On one 50-minute Russian Universal-2 fixture it put words
# into all 16 original automatic candidate intervals (15 were later confirmed
# as lacunae and one was excluded), but manual review found partial recovery and
# later full-file tests on other interviews found persistent and newly appearing
# candidate gaps. The local operation itself is provider-independent; keep it
# opt-in because its quality effect must be evaluated separately for each model.
# The filter changes neither duration nor sample order.
_PRECOMPRESSION_FILTER = (
    "acompressor=threshold=0.08:ratio=4:attack=5:release=80:makeup=1.8"
)
_PRECOMPRESSION_FILTER_VERSION = "downward_t08_m18-v1"
_PRECOMPRESSION_PRESET = "downward_t08_m18"

# Keep the browser-side upload permissive. Gradio/browser MIME filtering is
# inconsistent for dragged media files, especially on Windows. Backend media
# preparation below is the authoritative safety boundary.
SUPPORTED_MEDIA_FILE_TYPES: list[str] | None = None


class PrecompressionError(RuntimeError):
    """User-facing failure before a precompressed ASR request."""


def _init_client() -> None:
    """Set AssemblyAI API key from settings."""
    aai.settings.api_key = require_provider_api_key("assemblyai")


def _ffmpeg_binary() -> str | None:
    """Return an ffmpeg binary path from env, bundled portable, or PATH."""
    env_value = os.environ.get("FFMPEG_BINARY")
    if env_value and Path(env_value).exists():
        return env_value

    portable_bin = Path(sys_executable_dir()) / "tools" / "ffmpeg" / "bin"
    portable_ffmpeg = portable_bin / "ffmpeg.exe"
    if portable_ffmpeg.exists():
        return str(portable_ffmpeg)

    return shutil.which("ffmpeg")


def sys_executable_dir() -> Path:
    """Return the running app directory for source and frozen builds."""
    import sys

    return Path(sys.executable).resolve().parent


def _is_video_upload(file_path: Path) -> bool:
    """Return whether the suffix is treated as a video container."""
    return file_path.suffix.lower() in _VIDEO_UPLOAD_SUFFIXES


def _should_preconvert_audio(file_path: Path) -> bool:
    """Return whether the audio suffix is outside direct-upload audio types."""
    suffix = file_path.suffix.lower()
    return suffix not in _DIRECT_AUDIO_UPLOAD_SUFFIXES


def _unsupported_media_format_message(source: Path) -> str:
    """Return an error for media that cannot be prepared locally."""
    suffix = source.suffix or "без расширения"
    return (
        f"Формат файла '{suffix}' не поддерживается для прямой отправки. "
        "Локальная конвертация в MP3 не выполнена, исходный файл не отправлен."
    )


def _extract_video_audio_for_upload(file_path: str | Path) -> tuple[Path, str]:
    """Extract the first audio stream from a video file before upload.

    The original video file is never used as an upload fallback. If extraction
    fails, transcription fails locally so a large video cannot be sent by
    mistake.
    """
    source = Path(file_path)
    ffmpeg = _ffmpeg_binary()
    if not ffmpeg:
        raise RuntimeError(
            "Для видеофайлов нужен ffmpeg: без него нельзя локально извлечь "
            "аудиодорожку. Исходный видеофайл не отправлен."
        )

    converted_dir = Path(tempfile.mkdtemp(prefix="assemblyai_video_audio_"))
    converted_path = converted_dir / f"{source.stem or 'video'}_audio.mp3"
    command = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(source),
        "-map",
        "0:a:0",
        "-vn",
        "-map_metadata",
        "-1",
        "-codec:a",
        "libmp3lame",
        "-q:a",
        "4",
        str(converted_path),
    ]

    try:
        subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        with suppress(OSError):
            shutil.rmtree(converted_dir)
        stderr = getattr(exc, "stderr", "") or str(exc)
        raise RuntimeError(
            "Не удалось локально извлечь аудио из видеофайла. "
            "Исходный видеофайл не отправлен. "
            f"ffmpeg: {stderr.strip()}"
        ) from exc

    logger.info(
        "Extracted video audio for upload: %s -> %s",
        source,
        converted_path,
    )
    return converted_path, (
        f"Видео '{source.name}' обработано локально: поставщику распознавания "
        "отправлена только извлечённая MP3-аудиодорожка, без видеофайла."
    )


def _preconvert_audio_if_needed(file_path: str | Path) -> tuple[Path, str | None]:
    """Convert unsupported audio containers to MP3 before uploading.

    Supported audio suffixes are uploaded as-is. Unknown or extension-less files
    are converted locally so they are not sent unchanged by mistake.
    """
    source = Path(file_path)
    if not _should_preconvert_audio(source):
        return source, None

    ffmpeg = _ffmpeg_binary()
    if not ffmpeg:
        raise RuntimeError(
            "Для этого формата нужен ffmpeg: без него нельзя локально "
            "подготовить аудио. Исходный файл не отправлен."
        )

    converted_dir = Path(tempfile.mkdtemp(prefix="assemblyai_audio_"))
    converted_path = converted_dir / f"{source.stem or 'audio'}_converted.mp3"
    command = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(source),
        "-vn",
        "-map_metadata",
        "-1",
        "-codec:a",
        "libmp3lame",
        "-q:a",
        "4",
        str(converted_path),
    ]

    try:
        subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        with suppress(OSError):
            shutil.rmtree(converted_dir)
        stderr = getattr(exc, "stderr", "") or str(exc)
        raise RuntimeError(
            _unsupported_media_format_message(source)
            + f" ffmpeg: {stderr.strip()}"
        ) from exc

    logger.info("Pre-converted audio for upload: %s -> %s", source, converted_path)
    return converted_path, (
        f"⚠ Файл '{source.suffix or 'без расширения'}' предварительно "
        "сконвертирован в MP3 перед отправкой поставщику распознавания."
    )


def _prepare_media_for_upload(file_path: str | Path) -> tuple[Path, str | None]:
    """Return the local file that should be uploaded to AssemblyAI."""
    source = Path(file_path)
    if _is_video_upload(source):
        return _extract_video_audio_for_upload(source)
    suffix = source.suffix.lower()
    if suffix and suffix not in _KNOWN_MEDIA_SUFFIXES:
        logger.info("Trying local conversion for unknown media suffix: %s", source)
    return _preconvert_audio_if_needed(source)


def _requested_speech_models(model_key: str | None) -> list[str]:
    """Resolve a UI model key without constructing an API request."""
    default_key = "Universal-2"
    # Historical display names now select the single STT-3.7 model.
    model_key = {
        "Universal-3 Pro": "Assembly STT-3.7",
        "Universal-3.5 Pro": "Assembly STT-3.7",
        "Universal-3 Pro + Universal-2 (fallback)": "Assembly STT-3.7",
        "Universal-3.5 Pro + Universal-2 (fallback)": "Assembly STT-3.7",
        "AssemblyAI-STT-3.7": "Assembly STT-3.7",
        "AssemblyAI-STT-3.7 + Universal-2 (fallback)": "Assembly STT-3.7",
        "AssemblyAI-STT-3.7 + Universal-2 (по языку)": "Assembly STT-3.7",
    }.get(model_key, model_key)
    selected = model_key or default_key
    if selected not in MODEL_OPTIONS:
        raise ValueError(f"Неизвестная модель распознавания: {selected}")
    return MODEL_OPTIONS[selected]


def _should_apply_precompression(
    *,
    enabled: bool,
    multichannel: bool,
) -> bool:
    """Return whether provider-independent m18 precompression may be applied."""
    return enabled and not multichannel


def _precompression_unavailable_reason(
    *,
    multichannel: bool,
) -> str | None:
    """Return a user-facing incompatibility reason for exact m18."""
    if multichannel:
        return (
            "Предкомпрессия недоступна в режиме Multichannel: m18 сводит "
            "первый аудиопоток в mono."
        )
    return None


def _condition_audio_for_transcription(source: Path) -> tuple[Path, dict]:
    """Render the exact duration-preserving downward_t08_m18 preset.

    FFmpeg reads the original first audio stream and applies the compressor
    before downmixing and resampling. This local media operation is independent
    of the selected ASR provider. Failure is fail-closed: the untreated source
    is never uploaded as a silent fallback.
    """
    ffmpeg = _ffmpeg_binary()
    if not ffmpeg:
        raise PrecompressionError(
            "Предкомпрессия перед распознаванием требует ffmpeg. "
            "Исходный файл не отправлен без выбранной обработки."
        )

    conditioned_dir = Path(tempfile.mkdtemp(prefix="asr_conditioned_"))
    conditioned_path = conditioned_dir / "downward_t08_m18_mono_16k.flac"
    command = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(source),
        "-map",
        "0:a:0",
        "-vn",
        "-map_metadata",
        "-1",
        "-af",
        _PRECOMPRESSION_FILTER,
        "-ac",
        "1",
        "-ar",
        "16000",
        "-sample_fmt",
        "s16",
        "-c:a",
        "flac",
        str(conditioned_path),
    ]

    try:
        subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
        )
        if not conditioned_path.is_file() or conditioned_path.stat().st_size <= 44:
            raise PrecompressionError("ffmpeg не создал корректный FLAC")
    except (OSError, subprocess.CalledProcessError, PrecompressionError) as exc:
        with suppress(OSError):
            shutil.rmtree(conditioned_dir)
        stderr = getattr(exc, "stderr", "") or str(exc)
        raise PrecompressionError(
            "Не удалось применить предкомпрессию m18. "
            "Исходный файл не отправлен. "
            f"ffmpeg: {stderr.strip()}"
        ) from exc

    metadata = {
        "preset": _PRECOMPRESSION_PRESET,
        "version": _PRECOMPRESSION_FILTER_VERSION,
        "filter": _PRECOMPRESSION_FILTER,
        "processing_order": [
            "first_audio_stream",
            "downward_t08_m18",
            "mono",
            "16000_hz",
            "signed_pcm16",
            "lossless_flac",
        ],
        "sample_rate_hz": 16000,
        "channels": 1,
        "sample_format": "s16",
        "codec": "flac",
        "container": "flac",
        "duration_preserving": True,
        "client_chunking": False,
        "posthoc_repair": False,
        "stt_requests": 1,
        "original_uploaded": False,
    }
    logger.info("Applied m18 precompression: %s -> %s", source, conditioned_path)
    return conditioned_path, metadata


LANGUAGE_OPTIONS: dict[str, str | None] = {
    "Автоопределение": None,
    "Русский": "ru",
    "Многоязычный (Nova-3)": "multi",
    "English": "en",
    "Deutsch": "de",
    "Français": "fr",
    "Español": "es",
    "Italiano": "it",
    "Português": "pt",
    "中文": "zh",
    "日本語": "ja",
    "한국어": "ko",
    "Українська": "uk",
}

MODEL_OPTIONS: dict[str, list[str]] = {
    "Assembly STT-3.7": ["assemblyai-stt-3-7"],
    "Universal-2": ["universal-2"],
    "Nova-3": ["nova-3"],
}

# Languages that support specific features (from AssemblyAI docs).
_ENGLISH_CODES = {"en", "en_us", "en_uk", "en_au"}
_STT_37_LANGS = _ENGLISH_CODES | {
    "af", "ar", "ca", "da", "de", "es", "et", "fa", "fi", "fr", "gl", "he",
    "hi", "it", "ja", "ko", "mr", "nl", "nn", "no", "pt", "ro", "ru", "sv",
    "tr", "ur", "vi", "xh", "yue", "zh", "zu",
}
_PROFANITY_LANGS = _ENGLISH_CODES | {
    "es", "fr", "de", "it", "pt", "nl", "hi", "ja",
}
_DISFLUENCIES_LANGS = _ENGLISH_CODES


def _supports_stt_37_language(language: str | None) -> bool:
    """Return whether STT-3.7 can accept language-specific parameters."""
    return language is None or language in _STT_37_LANGS


def _build_transcription_config(
    *,
    language: str | None = None,
    speakers_expected: int | None = None,
    model_key: str | None = None,
    filter_profanity: bool = False,
    disfluencies: bool = False,
    prompt: str | None = None,
    multichannel: bool = False,
    keyterms_prompt: list[str] | None = None,
    temperature: float | None = None,
    remove_audio_tags: str | None = None,
    min_speakers_expected: int | None = None,
    max_speakers_expected: int | None = None,
    flexible_speakers: bool = False,
    use_two_stage_clustering: bool | None = None,
    diarization_method: str | None = None,
) -> tuple[aai.TranscriptionConfig, list[str]]:
    """Build AssemblyAI config and warnings without making an API request."""
    speech_models = _requested_speech_models(model_key)
    has_stt_37 = "assemblyai-stt-3-7" in speech_models
    stt_37_language_supported = has_stt_37 and _supports_stt_37_language(language)

    warnings: list[str] = []

    config_kwargs: dict = {
        "speech_models": speech_models,
    }

    if multichannel:
        config_kwargs["multichannel"] = True
        config_kwargs["speaker_labels"] = False
        if (
            speakers_expected
            or min_speakers_expected
            or max_speakers_expected
        ):
            warnings.append(
                "⚠ Multichannel: число/диапазон спикеров игнорируется - "
                "multichannel несовместим с диаризацией."
            )
    else:
        config_kwargs["speaker_labels"] = True

        speaker_options_kwargs: dict = {}

        # Diarization quality tuning. Verified honored on the async API
        # (2026-07-03): experimental method reduces over-splitting. Applied
        # regardless of exact/range/auto speaker count.
        if use_two_stage_clustering is not None:
            speaker_options_kwargs["use_two_stage_clustering"] = (
                use_two_stage_clustering
            )
        if diarization_method in {"standard", "experimental"}:
            speaker_options_kwargs["long_file_diarization_method"] = (
                diarization_method
            )
        elif diarization_method is not None:
            warnings.append(
                f"⚠ Неизвестный метод диаризации '{diarization_method}' "
                "игнорируется."
            )

        # Resolve speaker count into either a top-level exact value or a range
        # inside speaker_options. The API rejects speakers_expected and
        # speaker_options together, so when any speaker_options field is
        # present, an exact count must be expressed as a min==max range.
        range_bounds: tuple[int, int] | None = None
        exact = (
            speakers_expected
            if speakers_expected and speakers_expected > 0
            else None
        )

        if exact is not None:
            if min_speakers_expected or max_speakers_expected:
                warnings.append(
                    "⚠ Точное число спикеров имеет приоритет над диапазоном; "
                    "диапазон спикеров игнорируется."
                )
            if flexible_speakers:
                # Soft range: exact N → [N, N+1]. An overly strict exact count
                # is a common cause of over-splitting.
                range_bounds = (exact, exact + 1)
            elif speaker_options_kwargs:
                # Tuning present → cannot use top-level speakers_expected;
                # express the exact count as a hard min==max range instead.
                range_bounds = (exact, exact)
            else:
                config_kwargs["speakers_expected"] = exact
        elif min_speakers_expected or max_speakers_expected:
            if not min_speakers_expected or not max_speakers_expected:
                warnings.append(
                    "⚠ Диапазон спикеров требует оба значения: min и max."
                )
            elif min_speakers_expected > max_speakers_expected:
                warnings.append(
                    "⚠ Диапазон спикеров игнорируется: min больше max."
                )
            else:
                range_bounds = (min_speakers_expected, max_speakers_expected)

        if range_bounds is not None:
            speaker_options_kwargs["min_speakers_expected"] = range_bounds[0]
            speaker_options_kwargs["max_speakers_expected"] = range_bounds[1]

        if speaker_options_kwargs:
            config_kwargs["speaker_options"] = aai.SpeakerOptions(
                **speaker_options_kwargs
            )

    if language:
        config_kwargs["language_code"] = language
    else:
        config_kwargs["language_detection"] = True

    # Check language-dependent features.
    # When auto-detect, we don't know the language upfront,
    # so skip features that might cause 400 errors.
    lang_known = language is not None
    lang_set = {language} if lang_known else set()

    # STT-3.7 defaults to verbatim.
    # Send False explicitly when the checkbox is off or the language is unsupported.
    if has_stt_37:
        config_kwargs["disfluencies"] = False
    if stt_37_language_supported:
        config_kwargs["disfluencies"] = disfluencies
    elif disfluencies:
        if not lang_known:
            warnings.append(
                "⚠ Слова-паразиты (disfluencies): пропущено - "
                "недоступно при автоопределении языка. "
                "Выберите English вручную."
            )
        elif lang_set & _DISFLUENCIES_LANGS:
            config_kwargs["disfluencies"] = True
        else:
            warnings.append(
                "⚠ Слова-паразиты (disfluencies): пропущено - "
                "доступно только для English."
            )

    if filter_profanity:
        if not lang_known:
            warnings.append(
                "⚠ Фильтр мата: пропущено - "
                "недоступно при автоопределении языка. "
                "Выберите язык вручную."
            )
        elif lang_set & _PROFANITY_LANGS:
            config_kwargs["filter_profanity"] = True
        else:
            warnings.append(
                f"⚠ Фильтр мата: пропущено - "
                f"не поддерживается для '{language}'."
            )

    if temperature is not None:
        if temperature < 0 or temperature > 1:
            warnings.append(
                "⚠ Temperature пропущена: значение должно быть от 0.0 до 1.0."
            )
        elif has_stt_37:
            config_kwargs["temperature"] = temperature
        elif temperature != 0:
            warnings.append(
                "⚠ Temperature поддерживается только для Assembly STT-3.7."
            )

    clean_keyterms = [
        term.strip()
        for term in (keyterms_prompt or [])
        if term and term.strip()
    ]
    clean_prompt = prompt.strip() if prompt and prompt.strip() else None

    if clean_keyterms:
        send_keyterms = False
        if stt_37_language_supported:
            send_keyterms = True
        elif "universal-2" in speech_models:
            send_keyterms = language in _ENGLISH_CODES

        if send_keyterms:
            config_kwargs["keyterms_prompt"] = clean_keyterms
    elif clean_prompt:
        if stt_37_language_supported:
            config_kwargs["prompt"] = clean_prompt

    config = aai.TranscriptionConfig(**config_kwargs)

    if remove_audio_tags:
        if remove_audio_tags in {"all", "speaker"} and has_stt_37:
            config.raw.remove_audio_tags = remove_audio_tags
        elif remove_audio_tags in {"all", "speaker"}:
            warnings.append(
                "⚠ remove_audio_tags поддерживается только для "
                "Assembly STT-3.7."
            )
        else:
            warnings.append(
                f"⚠ Неизвестное значение remove_audio_tags "
                f"'{remove_audio_tags}' игнорируется."
            )

    return config, warnings


def _wait_for_transcript(transcript: aai.Transcript) -> aai.Transcript:
    """Resume polling the same job after transient transport failures."""
    for attempt in range(4):
        try:
            return transcript.wait_for_completion()
        except httpx.TransportError as exc:
            if attempt == 3:
                raise RuntimeError(
                    "Не удалось получить результат AssemblyAI после повторных "
                    f"проверок. ID задания: {transcript.id}. "
                    "Задание может продолжать выполняться на сервере."
                ) from exc
            delay = 2 ** (attempt + 1)
            logger.warning(
                "AssemblyAI status check failed for %s (%s); retry %d/3 in %ds",
                transcript.id,
                type(exc).__name__,
                attempt + 1,
                delay,
            )
            time.sleep(delay)
    raise AssertionError("Unreachable")


def transcribe_file(
    file_path: str | Path,
    *,
    language: str | None = None,
    speakers_expected: int | None = None,
    model_key: str | None = None,
    filter_profanity: bool = False,
    disfluencies: bool = False,
    prompt: str | None = None,
    multichannel: bool = False,
    keyterms_prompt: list[str] | None = None,
    temperature: float | None = None,
    remove_audio_tags: str | None = None,
    min_speakers_expected: int | None = None,
    max_speakers_expected: int | None = None,
    flexible_speakers: bool = False,
    use_two_stage_clustering: bool | None = None,
    diarization_method: str | None = None,
    precompression: bool = False,
    nova_diarize_model: str = "v2",
    nova_numerals: bool = False,
    nova_smart_format: bool = True,
    nova_utt_split: float | None = 0.8,
) -> TranscriptionResult:
    """Transcribe an audio or video file with speaker diarization.

    Args:
        file_path: Path to the audio or video file. Video files are converted
            locally to audio before upload.
        language: Language code (e.g. 'ru', 'en') or None for auto-detection.
        speakers_expected: Expected number of speakers, or None for auto.
        model_key: Key from MODEL_OPTIONS, or None for default.
        filter_profanity: Replace profanity with asterisks.
        disfluencies: Keep filler words (um, uh, er).
        prompt: Context prompt for Assembly STT-3.7 (up to 1500 words).
        multichannel: Transcribe each audio channel separately.
            Note: Incompatible with speaker diarization (speaker_labels).
        keyterms_prompt: Exact names, brands, and terms to protect in STT.
        temperature: STT-3.7 generation temperature from 0.0 to 1.0.
        remove_audio_tags: STT-3.7 audio tag removal mode ("all" or "speaker").
        min_speakers_expected: Minimum speaker count for diarization range.
        max_speakers_expected: Maximum speaker count for diarization range.
        flexible_speakers: When an exact speaker count is given, convert it to a
            soft range [N, N+1] to reduce over-splitting from a strict count.
        use_two_stage_clustering: Enable two-stage speaker clustering. Helps when
            speakers are over-split or merged. None leaves the API default.
        diarization_method: Diarization method, "standard" or "experimental".
            "experimental" reduces over-splitting (verified on async API).
        precompression: Apply the provider-independent opt-in downward_t08_m18
            preset before one ASR request. No chunking, repeated ASR, or
            post-hoc repair is performed.
        nova_diarize_model: Deepgram diarization model version. It is ignored
            when speakers_expected is 1 and diarization is disabled.
        nova_numerals: Write spoken numbers as digits in Nova-3 output.
        nova_smart_format: Apply Nova-3 smart formatting.
        nova_utt_split: Pause in seconds used to split Deepgram utterances.
            None omits the parameter and leaves the provider default in effect.

    Returns:
        Structured transcription result with utterances.

    Raises:
        RuntimeError: If transcription fails.
    """
    if model_key == "Nova-3":
        incompatibility = _precompression_unavailable_reason(
            multichannel=multichannel,
        )
        if precompression and incompatibility:
            raise PrecompressionError(incompatibility)
        from src.asr.deepgram_provider import transcribe_file as transcribe_deepgram

        source_path = Path(file_path)
        conditioning_metadata: dict | None = None
        if precompression:
            upload_path, conditioning_metadata = _condition_audio_for_transcription(
                source_path
            )
            conversion_warning = None
        else:
            upload_path, conversion_warning = _prepare_media_for_upload(source_path)
        cleanup_dir = upload_path.parent if upload_path != source_path else None
        try:
            logger.info("Starting Nova-3 transcription for %s", upload_path)
            result = transcribe_deepgram(
                upload_path,
                language=language,
                speakers_expected=speakers_expected,
                multichannel=multichannel,
                keyterms=keyterms_prompt,
                profanity_filter=filter_profanity,
                diarize_model=nova_diarize_model,
                numerals=nova_numerals,
                smart_format=nova_smart_format,
                utterance_split=nova_utt_split,
            )
            if conversion_warning:
                result.warnings.append(conversion_warning)
            if conditioning_metadata is not None:
                result.metadata["audio_conditioning"] = conditioning_metadata
                result.warnings.append(
                    "Предкомпрессия m18 применена. Она может восстановить "
                    "длинные пропуски, но также изменить другие места "
                    "стенограммы."
                )
            logger.info(
                "Nova-3 transcription complete: %d utterances",
                len(result.utterances),
            )
            return result
        finally:
            if cleanup_dir is not None:
                with suppress(OSError):
                    shutil.rmtree(cleanup_dir)

    if precompression:
        incompatibility = _precompression_unavailable_reason(
            multichannel=multichannel,
        )
        if incompatibility:
            raise PrecompressionError(incompatibility)

    _init_client()

    config, warnings = _build_transcription_config(
        language=language,
        speakers_expected=speakers_expected,
        model_key=model_key,
        filter_profanity=filter_profanity,
        disfluencies=disfluencies,
        prompt=prompt,
        multichannel=multichannel,
        keyterms_prompt=keyterms_prompt,
        temperature=temperature,
        remove_audio_tags=remove_audio_tags,
        min_speakers_expected=min_speakers_expected,
        max_speakers_expected=max_speakers_expected,
        flexible_speakers=flexible_speakers,
        use_two_stage_clustering=use_two_stage_clustering,
        diarization_method=diarization_method,
    )

    source_path = Path(file_path)
    cleanup_dirs: list[Path] = []
    conditioning_metadata: dict | None = None
    try:
        if precompression:
            conditioned_path, conditioning_metadata = (
                _condition_audio_for_transcription(source_path)
            )
            cleanup_dirs.append(conditioned_path.parent)
            upload_path = conditioned_path
            warnings.append(
                "Предкомпрессия m18 применена. Она может восстановить длинные "
                "пропуски, но также изменить другие места стенограммы."
            )
        else:
            upload_path, conversion_warning = _prepare_media_for_upload(source_path)
            if upload_path != source_path:
                cleanup_dirs.append(upload_path.parent)
            if conversion_warning:
                warnings.append(conversion_warning)

        logger.info("Starting transcription for %s", upload_path)
        transcript = aai.Transcriber().submit(str(upload_path), config)
        logger.info("AssemblyAI transcription submitted: %s", transcript.id)
        transcript = _wait_for_transcript(transcript)
    finally:
        for cleanup_dir in reversed(dict.fromkeys(cleanup_dirs)):
            with suppress(OSError):
                shutil.rmtree(cleanup_dir)

    if transcript.status == aai.TranscriptStatus.error:
        msg = f"Transcription failed: {transcript.error}"
        logger.error(msg)
        raise RuntimeError(msg)

    utterances = [
        Utterance(
            speaker=u.speaker,
            text=u.text,
            start_ms=u.start,
            end_ms=u.end,
        )
        for u in (transcript.utterances or [])
    ]

    raw_json = transcript.json_response or {}
    raw = {
        "id": transcript.id,
        "text": transcript.text,
        "words": [_model_to_dict(word) for word in (transcript.words or [])],
        "utterances": [
            {
                "speaker": normalized.speaker,
                "text": normalized.text,
                "start_ms": normalized.start_ms,
                "end_ms": normalized.end_ms,
                "words": [
                    _model_to_dict(word)
                    for word in getattr(source, "words", []) or []
                ],
            }
            for source, normalized in zip(transcript.utterances or [], utterances)
        ],
    }
    if isinstance(raw_json, dict) and raw_json:
        raw = raw_json
    if conditioning_metadata is not None:
        raw["_client_audio_conditioning"] = conditioning_metadata

    logger.info("Transcription complete: %d utterances", len(utterances))
    return TranscriptionResult(
        full_text=transcript.text or "",
        utterances=utterances,
        raw_response=raw,
        warnings=warnings,
        provider="assemblyai",
        model=raw.get("speech_model_used"),
        request_id=str(transcript.id) if transcript.id else None,
        metadata=(
            {"audio_conditioning": conditioning_metadata}
            if conditioning_metadata is not None
            else {}
        ),
    )


def format_speaker_text(result: TranscriptionResult) -> str:
    """Format transcription with speaker labels for display.

    Args:
        result: Transcription result.

    Returns:
        Human-readable text with speaker labels.
    """
    if not result.utterances:
        return result.full_text

    lines: list[str] = []
    for u in result.utterances:
        lines.append(f"[{_speaker_label(u.speaker)}]: {u.text}")
    return "\n\n".join(lines)


def _speaker_label(speaker: str) -> str:
    """Return a human-readable speaker label without decoration."""
    clean_speaker = str(speaker).strip()
    if not clean_speaker:
        return "Speaker"
    if clean_speaker.startswith("Speaker "):
        return clean_speaker
    if ":" in clean_speaker:
        channel, provider_speaker = clean_speaker.split(":", 1)
        if channel.isdigit() and provider_speaker.isdigit():
            return f"Канал {int(channel) + 1}, Speaker {provider_speaker}"
    if len(clean_speaker) == 1 or clean_speaker.isdigit():
        return f"Speaker {clean_speaker}"
    return clean_speaker


def _transcript_title(today: date | None = None) -> str:
    """Return the transcript export title with the current date."""
    today = today or date.today()
    return (
        "Расшифровка выполнена "
        f"{today.day} {_RU_MONTHS_GENITIVE[today.month]} {today.year} г."
    )


def _ms_to_srt_time(ms: int) -> str:
    """Convert milliseconds to SRT timestamp format (HH:MM:SS,mmm)."""
    hours, ms = divmod(ms, 3_600_000)
    minutes, ms = divmod(ms, 60_000)
    seconds, ms = divmod(ms, 1_000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{ms:03d}"


def _model_to_dict(value: object) -> dict:
    """Serialize AssemblyAI/Pydantic model objects to plain dictionaries."""
    if isinstance(value, dict):
        return value
    if hasattr(value, "model_dump"):
        return value.model_dump()
    if hasattr(value, "dict"):
        return value.dict()
    return {}


def export_txt(result: TranscriptionResult, output_path: Path) -> Path:
    """Export transcription as plain text with speaker labels.

    Args:
        result: Transcription result.
        output_path: Path to save the file.

    Returns:
        Path to the saved file.
    """
    output_path.write_text(format_speaker_text(result), encoding="utf-8")
    return output_path


def export_md(result: TranscriptionResult, output_path: Path) -> Path:
    """Export transcription as Markdown with speaker headers.

    Args:
        result: Transcription result.
        output_path: Path to save the file.

    Returns:
        Path to the saved file.
    """
    lines: list[str] = [f"# {_transcript_title()}", ""]

    if not result.utterances:
        lines.append(result.full_text)
    else:
        for u in result.utterances:
            lines.append(f"**{_speaker_label(u.speaker)}:** {u.text}")
            lines.append("")

    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path


def export_srt(result: TranscriptionResult, output_path: Path) -> Path:
    """Export transcription as SRT subtitles with speaker labels.

    Args:
        result: Transcription result.
        output_path: Path to save the file.

    Returns:
        Path to the saved file.
    """
    lines: list[str] = []
    if any(u.start_ms is None or u.end_ms is None for u in result.utterances):
        raise ValueError(
            "Невозможно создать SRT: поставщик не вернул временные отметки "
            "для всех реплик."
        )
    for idx, u in enumerate(result.utterances, start=1):
        start = _ms_to_srt_time(u.start_ms)
        end = _ms_to_srt_time(u.end_ms)
        lines.append(f"{idx}")
        lines.append(f"{start} --> {end}")
        lines.append(f"[{_speaker_label(u.speaker)}]: {u.text}")
        lines.append("")

    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path


_DOCX_PACKAGE_CONTENT_TYPES = (
    "http://schemas.openxmlformats.org/package/2006/content-types"
)
_DOCX_PACKAGE_RELS = (
    "http://schemas.openxmlformats.org/package/2006/relationships"
)
_DOCX_RELS_CONTENT_TYPE = (
    "application/vnd.openxmlformats-package.relationships+xml"
)
_DOCX_DOCUMENT_CONTENT_TYPE = (
    "application/vnd.openxmlformats-officedocument."
    "wordprocessingml.document.main+xml"
)
_DOCX_OFFICE_DOCUMENT_REL = (
    "http://schemas.openxmlformats.org/officeDocument/2006/"
    "relationships/officeDocument"
)
_DOCX_DEFAULT_MARGINS = {
    "top": 1440,
    "right": 1440,
    "bottom": 1440,
    "left": 1440,
}
_INTERVIEW_DOCX_MARGINS = {
    "top": 1134,     # 2 cm
    "right": 850,    # 1.5 cm
    "bottom": 1134,  # 2 cm
    "left": 1417,    # 2.5 cm
}
_INTERVIEW_FIRST_LINE_TWIPS = 709  # 1.25 cm
_INTERVIEW_FONT = "Times New Roman"
_INTERVIEW_FONT_SIZE = 28  # half-points: 14 pt
_RU_MONTHS_GENITIVE = (
    "",
    "января",
    "февраля",
    "марта",
    "апреля",
    "мая",
    "июня",
    "июля",
    "августа",
    "сентября",
    "октября",
    "ноября",
    "декабря",
)

_DOCX_CONTENT_TYPES = (
    '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
    f'<Types xmlns="{_DOCX_PACKAGE_CONTENT_TYPES}">\n'
    f'  <Default Extension="rels" ContentType="{_DOCX_RELS_CONTENT_TYPE}"/>\n'
    '  <Default Extension="xml" ContentType="application/xml"/>\n'
    '  <Override PartName="/word/document.xml" '
    f'ContentType="{_DOCX_DOCUMENT_CONTENT_TYPE}"/>\n'
    "</Types>\n"
)

_DOCX_RELS = (
    '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
    f'<Relationships xmlns="{_DOCX_PACKAGE_RELS}">\n'
    f'  <Relationship Id="rId1" Type="{_DOCX_OFFICE_DOCUMENT_REL}" '
    'Target="word/document.xml"/>\n'
    "</Relationships>\n"
)


def _xml_safe_text(text: str) -> str:
    """Remove control characters that are invalid in XML 1.0."""
    return "".join(
        char
        for char in text
        if char in "\t\n\r" or ord(char) >= 32
    )


def _docx_run(
    text: str,
    *,
    bold: bool = False,
    italic: bool = False,
    strike: bool = False,
    underline: bool = False,
    font: str | None = None,
    size: int | None = None,
    color: str | None = None,
    shading: str | None = None,
) -> str:
    """Build a WordprocessingML run."""
    clean_text = _xml_safe_text(text)
    space = (
        ' xml:space="preserve"'
        if clean_text[:1].isspace() or clean_text[-1:].isspace()
        else ""
    )
    props: list[str] = []
    if font:
        safe_font = xml_escape(font)
        props.append(
            '<w:rFonts '
            f'w:ascii="{safe_font}" '
            f'w:hAnsi="{safe_font}" '
            f'w:cs="{safe_font}" '
            f'w:eastAsia="{safe_font}"/>'
        )
    if bold:
        props.append("<w:b/>")
        props.append("<w:bCs/>")
    if italic:
        props.append("<w:i/>")
        props.append("<w:iCs/>")
    if strike:
        props.append("<w:strike/>")
    if underline:
        props.append('<w:u w:val="single"/>')
    if size is not None:
        props.append(f'<w:sz w:val="{size}"/>')
        props.append(f'<w:szCs w:val="{size}"/>')
    if color:
        props.append(f'<w:color w:val="{xml_escape(color)}"/>')
    if shading:
        props.append(
            '<w:shd w:val="clear" w:color="auto" '
            f'w:fill="{xml_escape(shading)}"/>'
        )
    run_props = f"<w:rPr>{''.join(props)}</w:rPr>" if props else ""
    return f"<w:r>{run_props}<w:t{space}>{xml_escape(clean_text)}</w:t></w:r>"


def _docx_line_break() -> str:
    """Build a line break run."""
    return "<w:r><w:br/></w:r>"


def _docx_paragraph(
    *runs: str,
    align: str | None = None,
    first_line_twips: int | None = None,
    left_twips: int | None = None,
    hanging_twips: int | None = None,
    space_before: int = 0,
    space_after: int = 0,
    keep_next: bool = False,
    outline_level: int | None = None,
    shading: str | None = None,
    left_border: bool = False,
    bottom_border: bool = False,
) -> str:
    """Build a WordprocessingML paragraph."""
    props = [
        f'<w:spacing w:before="{space_before}" w:after="{space_after}" '
        'w:line="240" w:lineRule="auto"/>'
    ]
    if align:
        props.append(f'<w:jc w:val="{align}"/>')
    indent: list[str] = []
    if left_twips is not None:
        indent.append(f'w:left="{left_twips}"')
    if hanging_twips is not None:
        indent.append(f'w:hanging="{hanging_twips}"')
    elif first_line_twips is not None:
        indent.append(f'w:firstLine="{first_line_twips}"')
    if indent:
        props.append(f"<w:ind {' '.join(indent)}/>")
    if keep_next:
        props.append("<w:keepNext/>")
    if outline_level is not None:
        props.append(f'<w:outlineLvl w:val="{outline_level}"/>')
    if shading:
        props.append(
            '<w:shd w:val="clear" w:color="auto" '
            f'w:fill="{xml_escape(shading)}"/>'
        )
    borders: list[str] = []
    if left_border:
        borders.append(
            '<w:left w:val="single" w:sz="12" w:space="8" '
            'w:color="B7B7B7"/>'
        )
    if bottom_border:
        borders.append(
            '<w:bottom w:val="single" w:sz="8" w:space="1" '
            'w:color="808080"/>'
        )
    if borders:
        props.append(f"<w:pBdr>{''.join(borders)}</w:pBdr>")
    p_props = f"<w:pPr>{''.join(props)}</w:pPr>"
    return f"<w:p>{p_props}{''.join(runs)}</w:p>"


def _markdown_inline_runs(
    text: str | None = None,
    *,
    children: list | None = None,
    base_bold: bool = False,
    font: str | None = None,
    size: int | None = None,
) -> list[str]:
    """Convert inline Markdown to formatted WordprocessingML runs."""
    if children is None:
        inline_tokens = _MARKDOWN.parseInline(text or "")
        children = inline_tokens[0].children if inline_tokens else []

    style_depth = {"bold": 0, "italic": 0, "strike": 0, "link": 0}
    runs: list[str] = []

    def _text_run(
        content: str,
        *,
        code: bool = False,
        force_italic: bool = False,
    ) -> str:
        return _docx_run(
            content,
            bold=base_bold or style_depth["bold"] > 0,
            italic=force_italic or style_depth["italic"] > 0,
            strike=style_depth["strike"] > 0,
            underline=style_depth["link"] > 0,
            font="Consolas" if code else font,
            size=size,
            color="0563C1" if style_depth["link"] > 0 else None,
            shading="EDEDED" if code else None,
        )

    for token in children or []:
        token_type = token.type
        if token_type == "text":
            runs.append(_text_run(token.content))
        elif token_type == "code_inline":
            runs.append(_text_run(token.content, code=True))
        elif token_type == "softbreak":
            runs.append(_text_run(" "))
        elif token_type == "hardbreak":
            runs.append(_docx_line_break())
        elif token_type == "strong_open":
            style_depth["bold"] += 1
        elif token_type == "strong_close":
            style_depth["bold"] = max(0, style_depth["bold"] - 1)
        elif token_type == "em_open":
            style_depth["italic"] += 1
        elif token_type == "em_close":
            style_depth["italic"] = max(0, style_depth["italic"] - 1)
        elif token_type == "s_open":
            style_depth["strike"] += 1
        elif token_type == "s_close":
            style_depth["strike"] = max(0, style_depth["strike"] - 1)
        elif token_type == "link_open":
            href = token.attrGet("href") or ""
            safe_href = xml_escape(href, {'"': "&quot;"})
            runs.append(
                '<w:fldSimple w:instr="HYPERLINK &quot;'
                f"{safe_href}&quot;\">"
            )
            style_depth["link"] += 1
        elif token_type == "link_close":
            style_depth["link"] = max(0, style_depth["link"] - 1)
            runs.append("</w:fldSimple>")
        elif token_type == "image":
            alt = token.content or "Изображение"
            source = token.attrGet("src") or ""
            label = f"{alt} ({source})" if source else alt
            runs.append(_text_run(label, force_italic=True))
        elif token_type == "html_inline" and token.content:
            runs.append(_text_run(token.content))

    return runs


def _docx_table(rows: list[list[tuple[list[str], bool, str | None]]]) -> str:
    """Build a simple bordered WordprocessingML table."""
    border = '<w:{side} w:val="single" w:sz="4" w:color="B7B7B7"/>'
    table_props = (
        '<w:tblPr><w:tblW w:w="0" w:type="auto"/>'
        '<w:tblLayout w:type="autofit"/><w:tblBorders>'
        + "".join(
            border.format(side=side)
            for side in ("top", "left", "bottom", "right", "insideH", "insideV")
        )
        + "</w:tblBorders></w:tblPr>"
    )
    row_xml: list[str] = []
    for row in rows:
        cells: list[str] = []
        for runs, header, align in row:
            cell_props = ['<w:tcW w:w="0" w:type="auto"/>']
            if header:
                cell_props.append(
                    '<w:shd w:val="clear" w:color="auto" w:fill="D9EAF7"/>'
                )
            paragraph = _docx_paragraph(*runs, align=align, space_after=40)
            cells.append(
                f"<w:tc><w:tcPr>{''.join(cell_props)}</w:tcPr>{paragraph}</w:tc>"
            )
        row_xml.append(f"<w:tr>{''.join(cells)}</w:tr>")
    return f"<w:tbl>{table_props}{''.join(row_xml)}</w:tbl>"


def _markdown_table_xml(
    tokens: list,
    start: int,
    *,
    base_bold: bool,
    font: str | None,
    size: int | None,
) -> tuple[str, int]:
    """Convert a Markdown table token range and return its closing index."""
    rows: list[list[tuple[list[str], bool, str | None]]] = []
    row: list[tuple[list[str], bool, str | None]] | None = None
    header = False
    align: str | None = None
    cell_runs: list[str] = []
    index = start + 1

    while index < len(tokens) and tokens[index].type != "table_close":
        token = tokens[index]
        if token.type == "tr_open":
            row = []
        elif token.type in {"th_open", "td_open"}:
            header = token.type == "th_open"
            style = token.attrGet("style") or ""
            align = None
            if "text-align:" in style:
                candidate = style.split("text-align:", 1)[1].split(";", 1)[0].strip()
                if candidate in {"left", "center", "right"}:
                    align = candidate
            cell_runs = []
        elif token.type == "inline":
            cell_runs.extend(
                _markdown_inline_runs(
                    children=token.children,
                    base_bold=base_bold or header,
                    font=font,
                    size=size,
                )
            )
        elif token.type in {"th_close", "td_close"} and row is not None:
            row.append((cell_runs, header, align))
        elif token.type == "tr_close" and row is not None:
            rows.append(row)
            row = None
        index += 1

    return _docx_table(rows), index


def _markdown_docx_blocks(
    text: str,
    *,
    base_bold: bool = False,
    font: str | None = None,
    size: int | None = None,
    first_line_twips: int | None = None,
) -> list[str]:
    """Convert block and inline Markdown to WordprocessingML body elements."""
    tokens = _MARKDOWN.parse(text)
    blocks: list[str] = []
    list_stack: list[dict[str, int | bool]] = []
    item_stack: list[dict[str, int | str | bool]] = []
    blockquote_depth = 0
    heading_level: int | None = None
    heading_sizes = {1: 40, 2: 36, 3: 32, 4: 28, 5: 26, 6: 24}

    def _list_layout() -> tuple[str | None, int | None, int | None]:
        prefix: str | None = None
        if item_stack:
            item = item_stack[-1]
            if bool(item["first"]):
                prefix = str(item["prefix"])
                item["first"] = False
        if not list_stack:
            return prefix, None, None
        left = len(list_stack) * 360 + blockquote_depth * 360
        return prefix, left, 360 if prefix else None

    index = 0
    while index < len(tokens):
        token = tokens[index]
        token_type = token.type

        if token_type == "table_open":
            table_xml, index = _markdown_table_xml(
                tokens,
                index,
                base_bold=base_bold,
                font=font,
                size=size,
            )
            blocks.append(table_xml)
        elif token_type == "heading_open":
            heading_level = int(token.tag[1:])
        elif token_type == "heading_close":
            heading_level = None
        elif token_type == "blockquote_open":
            blockquote_depth += 1
        elif token_type == "blockquote_close":
            blockquote_depth = max(0, blockquote_depth - 1)
        elif token_type in {"bullet_list_open", "ordered_list_open"}:
            ordered = token_type == "ordered_list_open"
            start_value = token.attrGet("start") if ordered else None
            list_stack.append(
                {
                    "ordered": ordered,
                    "next": int(start_value) if start_value else 1,
                }
            )
        elif token_type in {"bullet_list_close", "ordered_list_close"}:
            if list_stack:
                list_stack.pop()
        elif token_type == "list_item_open" and list_stack:
            state = list_stack[-1]
            if bool(state["ordered"]):
                prefix = f'{int(state["next"])}. '
                state["next"] = int(state["next"]) + 1
            else:
                bullets = ("• ", "◦ ", "▪ ")
                prefix = bullets[(len(list_stack) - 1) % len(bullets)]
            item_stack.append({"prefix": prefix, "first": True})
        elif token_type == "list_item_close":
            if item_stack:
                item_stack.pop()
        elif token_type == "inline":
            prefix, left, hanging = _list_layout()
            current_size = size
            current_bold = base_bold
            paragraph_first_line = first_line_twips
            space_before = 0
            space_after = 120
            keep_next = False
            outline_level = None

            if heading_level is not None:
                current_size = max(size or 0, heading_sizes[heading_level])
                current_bold = True
                paragraph_first_line = None
                space_before = 160
                space_after = 80
                keep_next = True
                outline_level = heading_level - 1
            elif list_stack:
                paragraph_first_line = None

            runs: list[str] = []
            if prefix:
                runs.append(
                    _docx_run(
                        prefix,
                        bold=current_bold,
                        font=font,
                        size=current_size,
                    )
                )
            runs.extend(
                _markdown_inline_runs(
                    children=token.children,
                    base_bold=current_bold,
                    font=font,
                    size=current_size,
                )
            )
            quote_left = blockquote_depth * 360
            blocks.append(
                _docx_paragraph(
                    *runs,
                    first_line_twips=paragraph_first_line,
                    left_twips=left if left is not None else quote_left or None,
                    hanging_twips=hanging,
                    space_before=space_before,
                    space_after=space_after,
                    keep_next=keep_next,
                    outline_level=outline_level,
                    left_border=blockquote_depth > 0,
                )
            )
        elif token_type in {"fence", "code_block"}:
            prefix, left, hanging = _list_layout()
            runs = []
            if prefix:
                runs.append(_docx_run(prefix, font=font, size=size))
            code_lines = token.content.splitlines() or [""]
            for line_number, line in enumerate(code_lines):
                if line_number:
                    runs.append(_docx_line_break())
                runs.append(
                    _docx_run(
                        line,
                        bold=base_bold,
                        font="Consolas",
                        size=size,
                    )
                )
            quote_left = blockquote_depth * 360
            blocks.append(
                _docx_paragraph(
                    *runs,
                    left_twips=left if left is not None else quote_left or None,
                    hanging_twips=hanging,
                    space_after=120,
                    shading="F2F2F2",
                    left_border=blockquote_depth > 0,
                )
            )
        elif token_type == "hr":
            blocks.append(_docx_paragraph(bottom_border=True, space_after=120))

        index += 1

    if not blocks:
        blocks.append(_docx_paragraph())
    return blocks


def _docx_document(body: str, margins: dict[str, int]) -> str:
    """Wrap WordprocessingML body paragraphs in a DOCX document."""
    return f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body>
    {body}
    <w:sectPr>
      <w:pgSz w:w="11906" w:h="16838"/>
      <w:pgMar w:top="{margins["top"]}" w:right="{margins["right"]}"
        w:bottom="{margins["bottom"]}" w:left="{margins["left"]}"
        w:header="708" w:footer="708" w:gutter="0"/>
    </w:sectPr>
  </w:body>
</w:document>
"""


def _write_docx(output_path: Path, document_xml: str) -> Path:
    """Write a minimal DOCX package."""
    with zipfile.ZipFile(
        output_path,
        "w",
        compression=zipfile.ZIP_DEFLATED,
    ) as docx:
        docx.writestr("[Content_Types].xml", _DOCX_CONTENT_TYPES)
        docx.writestr("_rels/.rels", _DOCX_RELS)
        docx.writestr("word/document.xml", document_xml)

    return output_path


def _docx_document_xml(result: TranscriptionResult) -> str:
    """Create the minimal WordprocessingML document body."""
    paragraphs = [
        _docx_paragraph(_docx_run(_transcript_title(), bold=True)),
        _docx_paragraph(),
    ]

    if result.utterances:
        for utterance in result.utterances:
            paragraphs.append(
                _docx_paragraph(
                    _docx_run(f"{_speaker_label(utterance.speaker)}: ", bold=True),
                    *_markdown_inline_runs(utterance.text),
                    space_after=120,
                )
            )
    else:
        paragraphs.extend(_markdown_docx_blocks(result.full_text))

    return _docx_document("".join(paragraphs), _DOCX_DEFAULT_MARGINS)


def _interview_docx_run(text: str, *, bold: bool = False) -> str:
    """Build a Times New Roman 14 pt DOCX run for interview transcript."""
    return _docx_run(
        text,
        bold=bold,
        font=_INTERVIEW_FONT,
        size=_INTERVIEW_FONT_SIZE,
    )


def _interview_date_text(today: date | None = None) -> str:
    """Return current date formatted for the interview transcript header."""
    today = today or date.today()
    return (
        f"{today.day} {_RU_MONTHS_GENITIVE[today.month]} "
        f"{today.year} г."
    )


def _normalize_interview_role_name(speaker: str) -> str:
    """Normalize a speaker label for interview role matching."""
    return str(speaker).strip().rstrip(":").casefold()


def _explicit_interview_role(speaker: str) -> tuple[str, bool] | None:
    """Return an interview role if the speaker label explicitly names one.

    Explicit names set via speaker renaming (e.g. ``Респондент``,
    ``Интервьюер``) take priority over appearance order.

    Args:
        speaker: Speaker id or display name after renaming.

    Returns:
        ``(label, bold)`` for a recognized role name, otherwise ``None``.
    """
    name = _normalize_interview_role_name(speaker)
    if name == "респондент":
        return ("Респондент:", False)
    if name in {"интервьюер", "интервьюер 1"}:
        return ("Интервьюер:", True)
    if name.startswith("интервьюер"):
        return ("Интервьюер 2:", True)
    return None


def _interview_speaker_roles(
    result: TranscriptionResult,
) -> dict[str, tuple[str, bool]]:
    """Map speaker IDs to interview transcript labels.

    Explicit role names on speakers (``Респондент``, ``Интервьюер``,
    ``Интервьюер 2``) win over first-appearance order. Remaining speakers
    fill free roles in appearance order: Interviewer, Respondent,
    then Interviewer 2.
    """
    ordered_speakers: list[str] = []
    seen: set[str] = set()
    for utterance in result.utterances:
        speaker = str(utterance.speaker)
        if speaker not in seen:
            seen.add(speaker)
            ordered_speakers.append(speaker)

    roles: dict[str, tuple[str, bool]] = {}
    used_labels: set[str] = set()

    for speaker in ordered_speakers:
        explicit = _explicit_interview_role(speaker)
        if explicit is None:
            continue
        label, _bold = explicit
        # Unique primary roles: first explicit assignment wins.
        if label in used_labels and label != "Интервьюер 2:":
            continue
        roles[speaker] = explicit
        used_labels.add(label)

    available: list[tuple[str, bool]] = []
    if "Интервьюер:" not in used_labels:
        available.append(("Интервьюер:", True))
    if "Респондент:" not in used_labels:
        available.append(("Респондент:", False))

    remaining = [speaker for speaker in ordered_speakers if speaker not in roles]
    for index, speaker in enumerate(remaining):
        if index < len(available):
            roles[speaker] = available[index]
        else:
            roles[speaker] = ("Интервьюер 2:", True)
    return roles


def _interview_docx_document_xml(result: TranscriptionResult) -> str:
    """Create the formatted interview transcript DOCX body."""
    paragraphs = [
        _docx_paragraph(
            _interview_docx_run("С Т Е Н О Г Р А М М А", bold=True),
            align="center",
        ),
        _docx_paragraph(
            _interview_docx_run(
                "экспертного интервью для целей "
                "экспертно-аналитического мероприятия «______»",
                bold=True,
            ),
            align="center",
        ),
        _docx_paragraph(),
        _docx_paragraph(
            _interview_docx_run(_interview_date_text(), bold=True),
            align="right",
        ),
        _docx_paragraph(
            _interview_docx_run("ул. Зубовская, д. 2"),
            align="right",
        ),
        _docx_paragraph(),
    ]

    if result.utterances:
        speaker_roles = _interview_speaker_roles(result)
        for utterance in result.utterances:
            label, bold = speaker_roles.get(
                str(utterance.speaker),
                ("Интервьюер 2:", True),
            )
            paragraphs.append(
                _docx_paragraph(
                    _interview_docx_run(
                        f"{label} ",
                        bold=bold,
                    ),
                    *_markdown_inline_runs(
                        utterance.text,
                        base_bold=bold,
                        font=_INTERVIEW_FONT,
                        size=_INTERVIEW_FONT_SIZE,
                    ),
                    first_line_twips=_INTERVIEW_FIRST_LINE_TWIPS,
                    space_after=120,
                )
            )
    elif result.full_text:
        paragraphs.extend(
            _markdown_docx_blocks(
                result.full_text,
                font=_INTERVIEW_FONT,
                size=_INTERVIEW_FONT_SIZE,
                first_line_twips=_INTERVIEW_FIRST_LINE_TWIPS,
            )
        )

    return _docx_document("".join(paragraphs), _INTERVIEW_DOCX_MARGINS)


def export_docx(result: TranscriptionResult, output_path: Path) -> Path:
    """Export transcription as a DOCX document with speaker labels.

    Args:
        result: Transcription result.
        output_path: Path to save the file.

    Returns:
        Path to the saved file.
    """
    return _write_docx(output_path, _docx_document_xml(result))


def export_interview_docx(result: TranscriptionResult, output_path: Path) -> Path:
    """Export transcription as a formatted interview transcript DOCX."""
    return _write_docx(output_path, _interview_docx_document_xml(result))


def export_json(result: TranscriptionResult, output_path: Path) -> Path:
    """Export full transcription data as JSON.

    Args:
        result: Transcription result.
        output_path: Path to save the file.

    Returns:
        Path to the saved file.
    """
    payload = {
        "provider": result.provider,
        "model": result.model,
        "model_version": result.model_version,
        "request_id": result.request_id,
        "duration_ms": result.duration_ms,
        "channels": result.channels,
        "text": result.full_text,
        "utterances": [
            {
                "speaker": item.speaker,
                "text": item.text,
                "start_ms": item.start_ms,
                "end_ms": item.end_ms,
                "channel": item.channel,
            }
            for item in result.utterances
        ],
        "warnings": result.warnings,
        "metadata": result.metadata,
        "provider_raw": result.raw_response,
    }
    output_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return output_path
