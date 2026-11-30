"""LLM-based text post-processing for transcription results.

Uses OpenAI API for text refinement tasks:
- Formal corrections (duplicates, punctuation, typography)
- Context-based error correction
- SRBS-style semantic extraction (not summarization)

Architecture:
    postprocessor.py → prompts.yaml → openai_smart_client → OpenAI API

    Prompts and parameters are loaded from src/prompts.yaml.
    Edit that file to customize LLM behavior without code changes.
"""

__all__ = (
    "AVAILABLE_TASKS",
    "MODEL_SEMANTIC",
    "MODEL_SIMPLE",
    "PostProcessingResult",
    "PostProcessingTask",
    "get_available_tasks",
    "load_prompts_config",
    "process_text",
)

import json
import logging
import math
import os
import re
import sys
from dataclasses import dataclass, field
from enum import StrEnum, auto
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from src.config import load_config_env_files

logger = logging.getLogger(__name__)


def _prompts_config_path() -> Path:
    """Return the prompts config location for source and frozen builds."""
    env_path = os.getenv("ASSEMBLYAI_PROMPTS_PATH")
    if env_path:
        return Path(env_path)
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent / "config" / "prompts.yaml"
    return Path(__file__).parent / "prompts.yaml"


# Load .env files before initializing openai_smart_client so OPENAI_API_KEY is visible.
load_config_env_files()


# Path to prompts configuration file.
_PROMPTS_CONFIG_PATH = _prompts_config_path()

_DEFAULT_CHUNK_CHARS = 100000
_MIN_CHUNK_CHARS = 2000
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?…])\s+")
_WORD_CHARS = "A-Za-zА-Яа-яЁё0-9_"
_WORD_PATTERN = rf"[{_WORD_CHARS}]+"
_PHRASE_PATTERN = rf"{_WORD_PATTERN}(?:[ \t]+{_WORD_PATTERN}){{0,5}}"
_REPEAT_BOUNDARY_LEFT = rf"(?<![{_WORD_CHARS}])"
_REPEAT_BOUNDARY_RIGHT = rf"(?![{_WORD_CHARS}])"
_HYPHENATED_REPEAT_RE = re.compile(
    rf"{_REPEAT_BOUNDARY_LEFT}(?P<word>{_WORD_PATTERN})"
    rf"(?:[ \t]*[-‑–—][ \t]*(?P=word)){{2,}}{_REPEAT_BOUNDARY_RIGHT}",
    re.IGNORECASE,
)
_COMMA_PHRASE_REPEAT_RE = re.compile(
    rf"{_REPEAT_BOUNDARY_LEFT}(?P<phrase>{_PHRASE_PATTERN})"
    rf"(?:[ \t]*,[ \t]*(?P=phrase){_REPEAT_BOUNDARY_RIGHT})+",
    re.IGNORECASE,
)
_FILLER_PHRASES = (
    "так сказать",
    "в общем",
    "как бы",
    "понимаешь",
    "понимаете",
    "знаешь",
    "знаете",
    "значит",
    "короче",
    "типа",
    "это",
    "вот",
    "ну",
    "да",
)
_FILLER_PATTERN = "|".join(
    r"[ \t]+".join(re.escape(part) for part in phrase.split())
    for phrase in _FILLER_PHRASES
)
_FILLER_BETWEEN_REPEAT_RE = re.compile(
    rf"{_REPEAT_BOUNDARY_LEFT}(?P<phrase>{_PHRASE_PATTERN})"
    rf"[ \t]*,[ \t]*(?:{_FILLER_PATTERN})[ \t]*,[ \t]*"
    rf"(?P=phrase){_REPEAT_BOUNDARY_RIGHT}",
    re.IGNORECASE,
)
_HESITATION_NOISE_RE = re.compile(
    rf"{_REPEAT_BOUNDARY_LEFT}(?:э{{2,}}|е{{3,}}|и{{3,}}|а{{3,}}|"
    rf"эм+|м{{2,}}|um+|uh+|hmm+|er+){_REPEAT_BOUNDARY_RIGHT}",
    re.IGNORECASE,
)
_SPACE_BEFORE_PUNCT_RE = re.compile(r"[ \t]+([,.;:!?])")
_LONG_DOTS_RE = re.compile(r"\.{4,}")
_DELETE_ONLY_TOKEN_RE = re.compile(rf"[{_WORD_CHARS}]+", re.IGNORECASE)
_CYRILLIC_WORD_RE = re.compile(r"^[А-Яа-яЁё-]+$")
_MERGE_EXTRACTION_CHUNKS_PROMPT = """
Role: You merge partial thematic extractions of transcript chunks.

Task: Combine the partial outputs into one coherent topic-based structured
extraction. Merge matching topics, remove duplicate points, preserve conflicts,
uncertainties, decisions, tasks, risks, facts, and numbers.

REQUIRED OUTPUT STRUCTURE:
1. Ключевые темы
2. Тематическая выжимка
3. Решения и договорённости
4. Задачи и следующие шаги
5. Риски и спорные места
6. Важные факты и числа

RULES:
1. Do not invent information absent from the partial extractions.
2. Do not preserve chunk boundaries in the final output.
3. Use stable topic titles and combine semantically equivalent topics.
4. Keep speaker attribution only when it matters for ownership, disagreement,
   or source of a claim.
5. Write "Не выявлено" for required sections with no evidence.

OUTPUT: Return ONLY the merged structured extraction. No comments.
""".strip()

# Add openai_smart_client to path.
_PROJECT_ROOT = Path(__file__).parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

# OpenAI client setup via openai_smart_client.
_call_openai = None

try:
    from openai_smart_client import call_openai as _smart_call_openai

    def _call_openai_impl(
        prompt: str,
        *,
        system: str | None = None,
        model: str = "gpt-4o-mini",
        temperature: float | None = None,
        max_tokens: int | None = None,
        timeout: float | None = None,
    ) -> str:
        """Call OpenAI API via openai_smart_client.

        Args:
            prompt: User message.
            system: System prompt (instructions).
            model: Model to use.
            temperature: Generation temperature.
            max_tokens: Maximum tokens in response.
            timeout: Request timeout in seconds.

        Returns:
            Model response text.
        """
        kwargs: dict[str, Any] = {}
        if temperature is not None:
            kwargs["temperature"] = temperature
        if max_tokens is not None:
            kwargs["max_completion_tokens"] = max_tokens
        if timeout is not None:
            kwargs["timeout"] = timeout
        return _smart_call_openai(
            prompt,
            system_prompt=system,
            model=model,
            **kwargs,
        )

    _call_openai = _call_openai_impl
    logger.info("openai_smart_client initialized")

except ImportError as e:
    logger.warning("openai_smart_client not available: %s", e)


# ============================================================================
# Configuration loading
# ============================================================================


@lru_cache(maxsize=1)
def load_prompts_config() -> dict[str, Any]:
    """Load prompts configuration from YAML file.

    Returns:
        Configuration dictionary with models, api_params, tasks.

    Raises:
        FileNotFoundError: If prompts.yaml doesn't exist.
        yaml.YAMLError: If YAML is malformed.
    """
    if not _PROMPTS_CONFIG_PATH.exists():
        logger.error("Prompts config not found: %s", _PROMPTS_CONFIG_PATH)
        raise FileNotFoundError(f"Prompts config not found: {_PROMPTS_CONFIG_PATH}")

    with _PROMPTS_CONFIG_PATH.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    logger.info("Loaded prompts config from %s", _PROMPTS_CONFIG_PATH)
    return config


def reload_prompts_config() -> dict[str, Any]:
    """Reload prompts configuration (clears cache).

    Use when prompts.yaml has been modified at runtime.

    Returns:
        Fresh configuration dictionary.
    """
    load_prompts_config.cache_clear()
    return load_prompts_config()


def _get_config() -> dict[str, Any]:
    """Get prompts config, falling back to hardcoded defaults on error."""
    try:
        return load_prompts_config()
    except Exception as e:
        logger.warning("Failed to load prompts config, using defaults: %s", e)
        return _DEFAULT_CONFIG


# Model constants (GPT-4.1 family, available without org verification).
# These are defaults, actual values come from prompts.yaml.
MODEL_SIMPLE = "gpt-4.1-mini"  # For formal, near-deterministic tasks
MODEL_SEMANTIC = "gpt-4.1"  # For interpretive, context-dependent tasks


class PostProcessingTask(StrEnum):
    """Available post-processing task types."""

    # Formal, near-deterministic tasks (model route is configured in YAML).
    FIX_PUNCTUATION = auto()  # Punctuation, capitalization, typography
    NUMBERS_TO_TEXT = auto()  # Digit-to-text conversion

    # Semi-interpretive tasks (model route is configured in YAML).
    REMOVE_DUPLICATES = auto()  # Repetitions, fillers, redundant clarifications
    CONTEXT_ERROR_FIX = auto()  # Second proofread: ASR, context, word endings
    SEMANTIC_CONSOLIDATION = auto()  # Shorten and condense replica content

    # Thematic extraction (model route is configured in YAML).
    SRBS_EXTRACTION = auto()  # Thematic extraction of main content


# Mapping from task enum to YAML task key.
_TASK_TO_KEY: dict[PostProcessingTask, str] = {
    PostProcessingTask.FIX_PUNCTUATION: "punctuation_typography",
    PostProcessingTask.REMOVE_DUPLICATES: "remove_repetitions",
    PostProcessingTask.CONTEXT_ERROR_FIX: "second_proofread",
    PostProcessingTask.SEMANTIC_CONSOLIDATION: "shorten_condense",
    PostProcessingTask.SRBS_EXTRACTION: "main_extraction",
    PostProcessingTask.NUMBERS_TO_TEXT: "numbers_to_text",
}


def _get_task_labels() -> dict[PostProcessingTask, str]:
    """Get task labels from config or use defaults."""
    config = _get_config()
    tasks = config.get("tasks", {})

    labels = {}
    for task, key in _TASK_TO_KEY.items():
        task_config = tasks.get(key, {})
        labels[task] = task_config.get("label", key.replace("_", " ").title())

    return labels


# Human-readable task labels for UI.
# Loaded dynamically from prompts.yaml.
TASK_LABELS: dict[PostProcessingTask, str] = _get_task_labels()


def get_available_tasks() -> list[tuple[str, PostProcessingTask]]:
    """Get available tasks with labels for UI selection.

    Returns:
        List of (label, task) tuples.
    """
    labels = _get_task_labels()
    return [(label, task) for task, label in labels.items()]


# For backward compatibility.
AVAILABLE_TASKS: list[tuple[str, PostProcessingTask]] = get_available_tasks()


@dataclass
class PostProcessingResult:
    """Result of post-processing operation."""

    original_text: str
    processed_text: str
    task: PostProcessingTask
    success: bool
    error_message: str | None = None
    changes_made: list[str] = field(default_factory=list)


# ============================================================================
# Default configuration (fallback if YAML fails to load)
# ============================================================================

_DEFAULT_CONFIG: dict[str, Any] = {
    "models": {
        "simple": "gpt-4.1-mini",
        "semantic": "gpt-4.1",
        "proofread": "gpt-5.1",
    },
    "api_params": {
        "timeout": 240,
        "temperature": 0,
        "min_tokens": 1024,
        "chunk_chars": _DEFAULT_CHUNK_CHARS,
    },
    "word_boost_instruction": (
        "PROTECTED DOMAIN TERMS (JSON data; preserve each string exactly, "
        "do NOT modify):\n{terms}\n\n"
        "For ASR, spelling, or context-correction tasks, use this list as a "
        "correction vocabulary: if the transcript contains a clear misspelling "
        "or near-sounding ASR error of one listed term, correct it to the exact "
        "listed spelling. Do not replace unrelated words with protected terms."
    ),
    "context_instruction": (
        "TRANSCRIPTION METADATA (JSON data; use only to disambiguate corrections):\n"
        "{metadata}\n\n"
        "Use source_language for spelling, grammar, and typography rules. "
        "Use context_hint only as domain background for local ASR/spelling "
        "corrections. Do not add facts from metadata to the transcript."
    ),
    "speaker_preserve": (
        "\n\nВАЖНО: Сохраняй разметку спикеров в квадратных скобках "
        "([Speaker A], [Speaker B], [Иван], [Мария] и т.д.) без изменений!"
    ),
    "tasks": {},  # Will use hardcoded fallback prompts
}

# Fallback prompts (used if YAML doesn't have a task).
_FALLBACK_PROMPTS: dict[str, str] = {
    "punctuation_typography": (
        "Нормализуй пунктуацию и типографику. Верни только текст."
    ),
    "remove_repetitions": (
        "Убери повторы, дисфлюенции и пустые уточнения. Верни только текст."
    ),
    "second_proofread": (
        "Выполни вторую корректуру очевидных ошибок. Верни только текст."
    ),
    "shorten_condense": (
        "Сократи и уплотни реплики без потери опорного смысла. "
        "Верни только текст."
    ),
    "main_extraction": (
        "Извлеки главное по темам со структурой. Верни только результат."
    ),
    "numbers_to_text": "Преобразуй числа в слова. Верни только текст.",
}


# ============================================================================
# Prompt building
# ============================================================================


def _build_context_instruction(
    config: dict[str, Any],
    *,
    source_language: str | None = None,
    context_hint: str | None = None,
) -> str | None:
    """Build a model-safe metadata block for language and domain context."""
    metadata: dict[str, str] = {}
    if source_language and source_language.strip():
        metadata["source_language"] = source_language.strip()
    if context_hint and context_hint.strip():
        metadata["context_hint"] = context_hint.strip()

    if not metadata:
        return None

    template = config.get(
        "context_instruction",
        _DEFAULT_CONFIG["context_instruction"],
    )
    metadata_json = json.dumps(metadata, ensure_ascii=False, indent=2)
    return template.format(metadata=metadata_json).strip()


def build_system_prompt(
    task: PostProcessingTask,
    *,
    word_boost: list[str] | None = None,
    source_language: str | None = None,
    context_hint: str | None = None,
) -> str:
    """Build system prompt for a task.

    Args:
        task: The post-processing task type.
        word_boost: List of domain-specific terms to protect from "correction".
        source_language: Human-readable source language label from the UI.
        context_hint: User-provided domain/context hint for the transcript.

    Returns:
        Complete system prompt with all instructions.
    """
    config = _get_config()
    task_key = _TASK_TO_KEY.get(task)

    if not task_key:
        return "Обработай текст. Верни только результат."

    # Get task prompt from config or fallback.
    tasks = config.get("tasks", {})
    task_config = tasks.get(task_key, {})
    base_prompt = task_config.get("prompt", _FALLBACK_PROMPTS.get(task_key, ""))

    # Build prompt parts.
    parts = []

    # Add word_boost instruction if terms provided.
    if word_boost:
        word_boost_template = config.get(
            "word_boost_instruction",
            _DEFAULT_CONFIG["word_boost_instruction"],
        )
        terms_str = json.dumps(word_boost, ensure_ascii=False, indent=2)
        word_boost_instruction = word_boost_template.format(terms=terms_str)
        parts.append(word_boost_instruction.strip())

    context_instruction = _build_context_instruction(
        config,
        source_language=source_language,
        context_hint=context_hint,
    )
    if context_instruction:
        parts.append(context_instruction)

    # Add main prompt.
    parts.append(base_prompt.strip())

    # Add speaker preservation instruction.
    speaker_preserve = config.get(
        "speaker_preserve",
        _DEFAULT_CONFIG["speaker_preserve"],
    )
    parts.append(speaker_preserve.strip())

    return "\n\n".join(parts)


def _get_model_for_task(task: PostProcessingTask) -> str:
    """Get the appropriate model for a task from config.

    Args:
        task: The post-processing task type.

    Returns:
        Model name string.
    """
    config = _get_config()
    task_key = _TASK_TO_KEY.get(task)

    if not task_key:
        return MODEL_SIMPLE

    tasks = config.get("tasks", {})
    task_config = tasks.get(task_key, {})
    model_type = task_config.get("model", "simple")  # "simple" or "semantic"

    models = config.get("models", _DEFAULT_CONFIG["models"])
    return models.get(model_type, MODEL_SIMPLE)


def _calc_max_tokens(text: str, *, model: str | None = None) -> int:
    """Calculate max_completion_tokens proportional to input text size.

    Estimates input token count (chars / 3.5 for mixed Russian/English),
    adds a 20% overhead for prompt wrapper and formatting, then rounds up
    to the nearest 512. Result is clamped to [min_tokens, 32768].

    Args:
        text: Input text to process.

    Returns:
        Token limit for the completion.
    """
    config = _get_config()
    api_params = config.get("api_params", _DEFAULT_CONFIG["api_params"])
    min_tokens: int = api_params.get("min_tokens", 1024)

    estimated_input_tokens = len(text) / 3.5
    multiplier = 2.0 if _uses_fixed_temperature(model) else 1.2
    raw_limit = estimated_input_tokens * multiplier
    rounded = math.ceil(raw_limit / 512) * 512
    return max(min_tokens, min(rounded, 32768))


def _get_chunk_chars() -> int:
    """Return max input characters for one LLM post-processing request."""
    config = _get_config()
    api_params = config.get("api_params", _DEFAULT_CONFIG["api_params"])
    value = api_params.get("chunk_chars", _DEFAULT_CHUNK_CHARS)
    try:
        chunk_chars = int(value)
    except (TypeError, ValueError):
        chunk_chars = _DEFAULT_CHUNK_CHARS
    return max(_MIN_CHUNK_CHARS, chunk_chars)


def _split_words(text: str, max_chars: int) -> list[str]:
    """Split a long text segment on word boundaries."""
    words = text.split()
    if not words:
        return [
            text[i : i + max_chars]
            for i in range(0, len(text), max_chars)
            if text[i : i + max_chars].strip()
        ]

    chunks: list[str] = []
    current = ""
    for word in words:
        if len(word) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            chunks.extend(
                word[i : i + max_chars]
                for i in range(0, len(word), max_chars)
                if word[i : i + max_chars]
            )
            continue

        candidate = f"{current} {word}".strip()
        if len(candidate) > max_chars and current:
            chunks.append(current)
            current = word
        else:
            current = candidate

    if current:
        chunks.append(current)
    return chunks


def _split_oversized_segment(segment: str, max_chars: int) -> list[str]:
    """Split one oversized paragraph/line into smaller chunks."""
    if len(segment) <= max_chars:
        return [segment]

    sentences = [
        sentence.strip()
        for sentence in _SENTENCE_SPLIT_RE.split(segment)
        if sentence.strip()
    ]
    if len(sentences) <= 1:
        return _split_words(segment, max_chars)

    chunks: list[str] = []
    current = ""
    for sentence in sentences:
        if len(sentence) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            chunks.extend(_split_words(sentence, max_chars))
            continue

        candidate = f"{current} {sentence}".strip()
        if len(candidate) > max_chars and current:
            chunks.append(current)
            current = sentence
        else:
            current = candidate

    if current:
        chunks.append(current)
    return chunks


def _split_text_for_llm(text: str, max_chars: int | None = None) -> list[str]:
    """Split text into LLM-sized chunks while preserving line boundaries."""
    limit = max_chars or _get_chunk_chars()
    if len(text) <= limit:
        return [text.strip()]

    chunks: list[str] = []
    current = ""
    for line in text.splitlines(keepends=True):
        pieces = _split_oversized_segment(line, limit)
        for piece in pieces:
            if len(current) + len(piece) > limit and current.strip():
                chunks.append(current.strip())
                current = ""
            current += piece

    if current.strip():
        chunks.append(current.strip())

    return chunks or [text.strip()]


def _join_processed_chunks(chunks: list[str]) -> str:
    """Join independently processed chunks without gluing speaker blocks."""
    return "\n\n".join(chunk.strip() for chunk in chunks if chunk.strip())


def _split_text_blocks(text: str) -> list[str]:
    """Return paragraph-like text blocks, preserving their exact text."""
    return [
        part.strip()
        for part in re.split(r"\n{2,}", text)
        if part and part.strip()
    ]


def _merge_extraction_chunks(partial_text: str, *, selected_model: str) -> str:
    """Merge chunk-level thematic extractions into one structured output."""
    return _call_openai(
        "Объедини частичные тематические выжимки:\n\n" + partial_text,
        system=_MERGE_EXTRACTION_CHUNKS_PROMPT,
        model=selected_model,
        **_get_api_params(partial_text, model=selected_model),
    )


def _remove_repetitions_in_line(line: str) -> str:
    """Remove narrow adjacent repetitions inside one transcript line."""
    cleaned = line
    for _ in range(4):
        previous = cleaned
        cleaned = _HYPHENATED_REPEAT_RE.sub(lambda match: match.group("word"), cleaned)
        cleaned = _FILLER_BETWEEN_REPEAT_RE.sub(
            lambda match: match.group("phrase"),
            cleaned,
        )
        cleaned = _COMMA_PHRASE_REPEAT_RE.sub(
            lambda match: match.group("phrase"),
            cleaned,
        )
        cleaned = _HESITATION_NOISE_RE.sub("", cleaned)
        cleaned = _LONG_DOTS_RE.sub("...", cleaned)
        cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
        cleaned = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", cleaned)
        if cleaned == previous:
            break
    return cleaned


def _remove_repetitions_locally(text: str) -> str:
    """Conservatively remove repeated words/phrases for REMOVE_DUPLICATES."""
    if not text:
        return text
    return "".join(
        _remove_repetitions_in_line(line)
        for line in text.splitlines(keepends=True)
    )


def _delete_only_tokens(text: str) -> list[str]:
    """Return comparable word tokens for delete-only validation."""
    return [match.group(0).casefold() for match in _DELETE_ONLY_TOKEN_RE.finditer(text)]


def _is_delete_only_revision(source: str, candidate: str) -> bool:
    """Return whether candidate only deletes source tokens without replacements."""
    source_tokens = _delete_only_tokens(source)
    candidate_tokens = _delete_only_tokens(candidate)
    if len(candidate_tokens) > len(source_tokens):
        return False

    index = 0
    for token in candidate_tokens:
        while index < len(source_tokens) and source_tokens[index] != token:
            index += 1
        if index >= len(source_tokens):
            return False
        index += 1
    return True


def _protected_term_variants(term: str) -> set[str]:
    """Return obvious ASR/case variants that should map to a protected term."""
    clean = " ".join(term.strip().split())
    variants = {clean}
    if " " in clean or not _CYRILLIC_WORD_RE.fullmatch(clean):
        return variants

    lower = clean.casefold()
    if lower.endswith(("о", "е")) and len(clean) > 3:
        stem = clean[:-1]
        variants.update(
            {
                stem + ending
                for ending in ("а", "у", "ом", "е")
                if stem + ending != clean
            }
        )
    return variants


def _apply_protected_terms_locally(text: str, terms: list[str] | None) -> str:
    """Apply deterministic exact spelling for protected terms."""
    if not text or not terms:
        return text

    corrected = text
    for term in terms:
        clean = " ".join(term.strip().split())
        if not clean:
            continue
        variants = sorted(
            _protected_term_variants(clean),
            key=len,
            reverse=True,
        )
        for variant in variants:
            pattern = re.compile(
                rf"{_REPEAT_BOUNDARY_LEFT}{re.escape(variant)}"
                rf"{_REPEAT_BOUNDARY_RIGHT}",
                re.IGNORECASE,
            )
            corrected = pattern.sub(clean, corrected)
    return corrected


def _uses_fixed_temperature(model: str | None) -> bool:
    """Return whether the model only accepts its default temperature."""
    if not model:
        return False
    return model.startswith(("gpt-5", "o3", "o4"))


def _get_api_params(text: str = "", *, model: str | None = None) -> dict[str, Any]:
    """Get API parameters from config (temperature, max_tokens).

    Args:
        text: Input text — used to calculate proportional token limit.
        model: Selected model, used for model-specific API constraints.

    Returns:
        Dict with API parameters to pass to the LLM call.
    """
    config = _get_config()
    api_params = config.get("api_params", _DEFAULT_CONFIG["api_params"])
    result: dict[str, Any] = {}
    if "temperature" in api_params:
        result["temperature"] = (
            1 if _uses_fixed_temperature(model) else api_params["temperature"]
        )
    if "timeout" in api_params:
        result["timeout"] = api_params["timeout"]
    result["max_tokens"] = _calc_max_tokens(text, model=model)
    return result


def _build_user_prompt(
    text: str,
    *,
    chunk_index: int | None = None,
    chunk_count: int | None = None,
) -> str:
    """Build user prompt with the text to process.

    Args:
        text: The text to process.
        chunk_index: 1-based chunk index for long text processing.
        chunk_count: Total chunk count for long text processing.

    Returns:
        Formatted user prompt.
    """
    if chunk_index is not None and chunk_count is not None:
        return (
            f"Обработай фрагмент {chunk_index}/{chunk_count}. "
            "Верни только обработанный фрагмент, без комментариев и без "
            "переходных фраз к соседним фрагментам.\n\n"
            f"{text}"
        )
    return f"Обработай следующий текст:\n\n{text}"


def _call_llm_for_text(
    text: str,
    *,
    system_prompt: str,
    selected_model: str,
    chunk_index: int | None = None,
    chunk_count: int | None = None,
) -> str:
    """Run one LLM post-processing request."""
    user_prompt = _build_user_prompt(
        text,
        chunk_index=chunk_index,
        chunk_count=chunk_count,
    )
    api_params = _get_api_params(text, model=selected_model)
    return _call_openai(
        user_prompt,
        system=system_prompt,
        model=selected_model,
        **api_params,
    )


def process_text(
    text: str,
    task: PostProcessingTask,
    *,
    model: str | None = None,
    word_boost: list[str] | None = None,
    source_language: str | None = None,
    context_hint: str | None = None,
) -> PostProcessingResult:
    """Process text using LLM for the specified task.

    Args:
        text: Input text to process.
        task: Post-processing task type.
        model: OpenAI model override. If None, auto-selects based on task
            from prompts.yaml configuration.
        word_boost: List of domain-specific terms to protect from "correction".
            These terms are added to the system prompt to prevent LLM from
            changing specialized vocabulary.
        source_language: Human-readable source language label from the UI.
        context_hint: User-provided domain/context hint for local corrections.

    Returns:
        PostProcessingResult with original and processed text.
    """
    if not text or not text.strip():
        return PostProcessingResult(
            original_text=text,
            processed_text=text,
            task=task,
            success=True,
            error_message=None,
        )

    prepared_text = (
        _apply_protected_terms_locally(text, word_boost)
        if task == PostProcessingTask.CONTEXT_ERROR_FIX
        else text
    )
    local_text = (
        _remove_repetitions_locally(prepared_text)
        if task == PostProcessingTask.REMOVE_DUPLICATES
        else prepared_text
    )
    local_changes = []
    if prepared_text != text:
        local_changes.append("Локально восстановлены защищённые термины")
    if local_text != prepared_text:
        local_changes.append("Локально удалены очевидные повторы")

    if _call_openai is None:
        if task == PostProcessingTask.REMOVE_DUPLICATES:
            return PostProcessingResult(
                original_text=text,
                processed_text=local_text,
                task=task,
                success=True,
                error_message=None,
                changes_made=local_changes,
            )
        return PostProcessingResult(
            original_text=text,
            processed_text=text,
            task=task,
            success=False,
            error_message="OpenAI client не доступен. Проверьте установку.",
        )

    # Build system prompt with optional protected terms and context metadata.
    system_prompt = build_system_prompt(
        task,
        word_boost=word_boost,
        source_language=source_language,
        context_hint=context_hint,
    )

    if not system_prompt:
        return PostProcessingResult(
            original_text=text,
            processed_text=text,
            task=task,
            success=False,
            error_message=f"Неизвестная задача: {task}",
        )

    # Auto-select model from config or use override.
    selected_model = model or _get_model_for_task(task)

    try:
        chunks = _split_text_for_llm(local_text)
        task_key = _TASK_TO_KEY.get(task, str(task))
        logger.info(
            "Post-processing started: task=%s model=%s chars=%d chunks=%d",
            task_key,
            selected_model,
            len(local_text),
            len(chunks),
        )
        if len(chunks) > 1:
            processed_chunks: list[str] = []
            for index, chunk in enumerate(chunks, start=1):
                logger.info(
                    "Post-processing chunk %d/%d (%d chars)",
                    index,
                    len(chunks),
                    len(chunk),
                )
                chunk_result = _call_llm_for_text(
                    chunk,
                    system_prompt=system_prompt,
                    selected_model=selected_model,
                    chunk_index=index,
                    chunk_count=len(chunks),
                )
                if not chunk_result or not chunk_result.strip():
                    return PostProcessingResult(
                        original_text=text,
                        processed_text=text,
                        task=task,
                        success=False,
                        error_message=f"LLM вернул пустой фрагмент {index}.",
                    )
                processed_chunks.append(chunk_result.strip())

            result = _join_processed_chunks(processed_chunks)
            if task == PostProcessingTask.SRBS_EXTRACTION:
                try:
                    merged_result = _merge_extraction_chunks(
                        result,
                        selected_model=selected_model,
                    )
                    if merged_result and merged_result.strip():
                        result = merged_result
                except Exception:
                    logger.exception("Failed to merge extraction chunks")
        else:
            logger.info("Post-processing request 1/1 (%d chars)", len(local_text))
            result = _call_llm_for_text(
                local_text,
                system_prompt=system_prompt,
                selected_model=selected_model,
            )

        if not result or not result.strip():
            return PostProcessingResult(
                original_text=text,
                processed_text=local_text,
                task=task,
                success=False,
                error_message="LLM вернул пустой результат.",
            )

        processed_text = result.strip()
        if task == PostProcessingTask.REMOVE_DUPLICATES:
            if not _is_delete_only_revision(local_text, processed_text):
                logger.warning(
                    "Rejected non-delete-only repetition cleanup result"
                )
                processed_text = local_text
                local_changes.append(
                    "LLM-результат отклонён: задача допускает только удаления"
                )
            processed_text = _remove_repetitions_locally(processed_text)
        elif task == PostProcessingTask.CONTEXT_ERROR_FIX:
            processed_text = _apply_protected_terms_locally(
                processed_text,
                word_boost,
            )

        logger.info(
            "Post-processing finished: task=%s output_chars=%d",
            task_key,
            len(processed_text),
        )
        return PostProcessingResult(
            original_text=text,
            processed_text=processed_text,
            task=task,
            success=True,
            changes_made=local_changes
            + (
                [f"Обработано фрагментами: {len(chunks)}"]
                if len(chunks) > 1
                else []
            ),
        )

    except Exception as e:
        logger.exception("Post-processing failed for task %s", task)
        if task == PostProcessingTask.REMOVE_DUPLICATES and local_text != text:
            return PostProcessingResult(
                original_text=text,
                processed_text=local_text,
                task=task,
                success=True,
                changes_made=[
                    *local_changes,
                    "LLM недоступен; применена локальная чистка повторов",
                ],
            )
        return PostProcessingResult(
            original_text=text,
            processed_text=text,
            task=task,
            success=False,
            error_message=str(e),
        )
