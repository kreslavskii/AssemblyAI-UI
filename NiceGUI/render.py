"""HTML views of transcripts: speaker segments with play and edit buttons.

All transcript text is escaped here; the views are rendered with
``ui.html(..., sanitize=False)`` because the markup is produced locally.
"""

from __future__ import annotations

import html
from collections.abc import Iterable
from dataclasses import dataclass

from NiceGUI.textdiff import align_paragraphs, split_paragraphs

_SPEAKER_COLORS = ("#2b5e88", "#a4532a", "#3d7a4f", "#7b4c8f", "#8a6d1f", "#4f6475")


@dataclass(frozen=True)
class Segment:
    """One reply of a transcript view.

    Attributes:
        index: Utterance index for the source, paragraph index for the edit.
        speaker: Displayed speaker label.
        text: Reply text without the label.
        start_ms: Start of the matching audio, if known.
        end_ms: End of the matching audio, if known.
        source_span: Inclusive indices of the recognised replies represented by
            this segment; ``None`` when no source match is available.
    """

    index: int
    speaker: str | None
    text: str
    start_ms: int | None = None
    end_ms: int | None = None
    source_span: tuple[int, int] | None = None


def format_time(ms: int) -> str:
    """Format milliseconds as ``M:SS`` or ``H:MM:SS``."""
    seconds = max(ms, 0) // 1000
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes}:{secs:02d}"


def processed_segments(
    text: str, source: list[Segment], *, reference_texts: Iterable[str] = ()
) -> list[Segment]:
    """Split edited text into replies and borrow audio ranges from the source.

    Args:
        text: Post-processed text with ``[speaker]:`` paragraphs.
        source: Recognised replies with timestamps.
        reference_texts: Earlier edited versions in order. Each version carries
            its audio ranges forward, including paragraphs rewritten by hand.

    Returns:
        Replies of the edited text; replies without a source match have no
        audio range.
    """
    previous = None
    for reference in reference_texts:
        if reference.strip() and reference != previous:
            source = processed_segments(reference, source)
            previous = reference
    if previous == text:
        return source
    paragraphs = split_paragraphs(text)
    spans = align_paragraphs(
        [
            f"[{segment.speaker}]: {segment.text}" if segment.speaker else segment.text
            for segment in source
        ],
        [f"[{p.speaker}]: {p.body}" if p.speaker else p.body for p in paragraphs],
    )
    segments = []
    for paragraph, span in zip(paragraphs, spans, strict=True):
        start = end = None
        source_span = None
        if span is not None:
            start, end = source[span[0]].start_ms, source[span[1]].end_ms
            first, last = source[span[0]], source[span[1]]
            if first.source_span is not None and last.source_span is not None:
                source_span = (first.source_span[0], last.source_span[1])
            elif first.start_ms is not None and last.end_ms is not None:
                source_span = (first.index, last.index)
        segments.append(
            Segment(
                paragraph.index,
                paragraph.speaker,
                paragraph.body,
                start,
                end,
                source_span,
            )
        )
    return segments


def speaker_colors(*groups: list[Segment]) -> dict[str, str]:
    """Assign stable colours to speakers in order of appearance."""
    colors: dict[str, str] = {}
    for segments in groups:
        for segment in segments:
            if segment.speaker and segment.speaker not in colors:
                colors[segment.speaker] = _SPEAKER_COLORS[
                    len(colors) % len(_SPEAKER_COLORS)
                ]
    return colors


def render_segments(
    segments: list[Segment],
    *,
    colors: dict[str, str],
    playable: bool,
    editable: bool,
    empty: str,
) -> str:
    """Render replies with speaker, time, and optional play and edit buttons.

    Args:
        segments: Replies to render.
        colors: Speaker colours from :func:`speaker_colors`.
        playable: Whether a recording is available for playback.
        editable: Whether replies of this view may be corrected.
        empty: Text shown when there are no replies.

    Returns:
        Escaped HTML.
    """
    if not segments:
        return f'<div class="seg-empty">{html.escape(empty)}</div>'
    parts = []
    for segment in segments:
        timed = segment.start_ms is not None and segment.end_ms is not None
        attributes = f' data-index="{segment.index}"'
        if segment.source_span is not None:
            attributes += (
                f' data-source-first="{segment.source_span[0]}"'
                f' data-source-last="{segment.source_span[1]}"'
            )
        if playable and timed:
            attributes += (
                f' data-start="{segment.start_ms}" data-end="{segment.end_ms}"'
            )
        head = []
        if segment.speaker:
            color = colors.get(segment.speaker, _SPEAKER_COLORS[-1])
            head.append(
                f'<span class="seg-speaker" style="color:{color}">'
                f"{html.escape(segment.speaker)}</span>"
            )
        if segment.start_ms is not None:
            head.append(
                f'<span class="seg-time">{format_time(segment.start_ms)}</span>'
            )
        actions = []
        if playable and timed:
            actions.append(
                '<button type="button" class="seg-btn" data-act="play" '
                'title="Прослушать реплику"><span class="material-icons">'
                "play_arrow</span></button>"
            )
        if editable:
            actions.append(
                '<button type="button" class="seg-btn" data-act="edit" '
                'title="Исправить реплику"><span class="material-icons">'
                "edit</span></button>"
            )
        if actions:
            head.append(f'<span class="seg-actions">{"".join(actions)}</span>')
        parts.append(
            f'<div class="seg"{attributes}><div class="seg-head">{"".join(head)}'
            f'</div><div class="seg-text">{html.escape(segment.text)}</div></div>'
        )
    return "".join(parts)
