"""Word-level comparison of transcript versions and paragraph alignment.

The functions are pure: they never touch the UI or the file system.  A diff is a
list of :class:`DiffOp` items whose ``old`` parts concatenate to the text before
an edit and whose ``new`` parts concatenate to the text after it.  The invariant
lets the UI reject individual LLM changes by rebuilding the text.
"""

from __future__ import annotations

import html
import itertools
import re
from collections.abc import Collection
from dataclasses import dataclass
from difflib import SequenceMatcher

_TOKEN_RE = re.compile(r"\s+|\w+|[^\w\s]")
_PARAGRAPH_BREAK_RE = re.compile(r"\n[ \t]*\n\s*")
_SPEAKER_RE = re.compile(r"^\s*\[([^\]\r\n]+)\]\s*:\s*")
_WORD_RE = re.compile(r"\w+")
_BLANK_LINES_RE = re.compile(r"\n\s*\n")
# Above this many tokens difflib's junk heuristic keeps word diffs fast.
_AUTOJUNK_TOKENS = 4000
_MIN_SIMILARITY = 0.2
_MERGE_CONTAINMENT = 0.5
_SPEAKER_MERGE_CONTAINMENT = 0.4


@dataclass(frozen=True)
class DiffOp:
    """One equal or changed fragment of a two-text comparison.

    Attributes:
        old: Fragment text before the edit.
        new: Fragment text after the edit.
        hunk: Sequential change number, or ``None`` for unchanged text.
    """

    old: str
    new: str
    hunk: int | None = None

    @property
    def changed(self) -> bool:
        """Return whether the fragment differs between the two texts."""
        return self.hunk is not None


@dataclass(frozen=True)
class Paragraph:
    """A blank-line separated paragraph with an optional ``[speaker]:`` label.

    Attributes:
        index: Position among the non-empty paragraphs of the text.
        start: Offset of the paragraph body in the source text.
        end: Offset just after the paragraph body.
        speaker: Label inside the leading brackets, if present.
        body: Paragraph text without the speaker label.
    """

    index: int
    start: int
    end: int
    speaker: str | None
    body: str


def _units(text: str) -> list[str]:
    """Split text into paragraphs that keep their trailing separator."""
    units: list[str] = []
    position = 0
    for match in _PARAGRAPH_BREAK_RE.finditer(text):
        units.append(text[position : match.end()])
        position = match.end()
    if position < len(text):
        units.append(text[position:])
    return units


def _signature(unit: str) -> str:
    """Return a cheap paragraph identity used to align paragraphs first."""
    match = _SPEAKER_RE.match(unit)
    speaker = match.group(1).casefold() if match else ""
    body = unit[match.end() :] if match else unit
    return speaker + "|" + " ".join(_WORD_RE.findall(body.casefold())[:4])


def _word_pieces(old: str, new: str) -> list[tuple[str, str, bool]]:
    """Compare two fragments token by token, keeping all whitespace."""
    if old == new:
        return [(old, new, False)] if old else []
    left, right = _TOKEN_RE.findall(old), _TOKEN_RE.findall(new)
    matcher = SequenceMatcher(
        None,
        left,
        right,
        autojunk=len(left) + len(right) > _AUTOJUNK_TOKENS,
    )
    return [
        ("".join(left[i1:i2]), "".join(right[j1:j2]), tag != "equal")
        for tag, i1, i2, j1, j2 in matcher.get_opcodes()
    ]


def _merge(pieces: list[tuple[str, str, bool]]) -> list[list]:
    """Join neighbouring pieces and bridge inline spaces between two changes."""
    merged: list[list] = []
    for old, new, changed in pieces:
        if not old and not new:
            continue
        bridge = (
            changed
            and len(merged) >= 2
            and not merged[-1][2]
            and merged[-2][2]
            and not merged[-1][0].strip()
            and "\n" not in merged[-1][0]
        )
        if bridge:
            space = merged.pop()[0]
            merged[-1][0] += space + old
            merged[-1][1] += space + new
        elif merged and merged[-1][2] == changed:
            merged[-1][0] += old
            merged[-1][1] += new
        else:
            merged.append([old, new, changed])
    return merged


def diff_ops(before: str, after: str) -> list[DiffOp]:
    """Compare two texts paragraph by paragraph, then word by word.

    Args:
        before: Text before an edit.
        after: Text after the edit.

    Returns:
        Ordered fragments; changed fragments carry consecutive hunk numbers.
    """
    left, right = _units(before), _units(after)
    matcher = SequenceMatcher(
        None,
        [_signature(unit) for unit in left],
        [_signature(unit) for unit in right],
        autojunk=False,
    )
    pieces: list[tuple[str, str, bool]] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal" or (tag == "replace" and i2 - i1 == j2 - j1):
            for offset in range(i2 - i1):
                pieces.extend(_word_pieces(left[i1 + offset], right[j1 + offset]))
        else:
            pieces.extend(_word_pieces("".join(left[i1:i2]), "".join(right[j1:j2])))
    ops: list[DiffOp] = []
    hunk = 0
    for old, new, changed in _merge(pieces):
        if changed:
            ops.append(DiffOp(old, new, hunk))
            hunk += 1
        else:
            ops.append(DiffOp(old, new))
    return ops


def change_count(ops: list[DiffOp]) -> int:
    """Return the number of changed fragments."""
    return sum(op.changed for op in ops)


def rebuild(ops: list[DiffOp], rejected: Collection[int] = ()) -> str:
    """Rebuild the edited text, restoring the original text of rejected hunks.

    Args:
        ops: Fragments returned by :func:`diff_ops`.
        rejected: Hunk numbers whose original text must be restored.

    Returns:
        The edited text with the rejected changes reverted.
    """
    return "".join(op.old if op.hunk in rejected else op.new for op in ops)


def _escape(text: str) -> str:
    return html.escape(text, quote=True)


def _render_diff_paragraphs(
    pieces: list[tuple[str, bool]],
    units: list[str],
    spans: list[tuple[int, int] | None],
    tag: str,
) -> str:
    """Keep diff marks while exposing aligned paragraph boundaries to the UI."""
    fragments = iter((text, changed) for text, changed in pieces if text)
    text, changed = next(fragments, ("", False))
    paragraphs = []
    for unit, span in zip(units, spans, strict=True):
        remaining = len(unit)
        body = []
        while remaining:
            part, text = text[:remaining], text[remaining:]
            remaining -= len(part)
            escaped = _escape(part)
            body.append(
                f'<{tag} class="diff-{tag}">{escaped}</{tag}>' if changed else escaped
            )
            if not text:
                text, changed = next(fragments, ("", False))
        attributes = ""
        if span is not None:
            attributes = (
                f' data-align-row="{span[0]}" data-source-first="{span[0]}"'
                f' data-source-last="{span[1]}"'
            )
        paragraphs.append(
            f'<span class="diff-paragraph"{attributes}>{"".join(body)}</span>'
        )
    return "".join(paragraphs)


def render_side_by_side(ops: list[DiffOp]) -> tuple[str, str]:
    """Render deletions on the left and insertions on the right.

    Args:
        ops: Fragments returned by :func:`diff_ops`.

    Returns:
        Escaped HTML for the original and the edited text, with aligned
        paragraph anchors for synchronous scrolling.
    """
    left = _units("".join(op.old for op in ops))
    right = _units("".join(op.new for op in ops))
    spans = align_paragraphs(left, right)
    return (
        _render_diff_paragraphs(
            [(op.old, op.changed) for op in ops],
            left,
            [(index, index) for index in range(len(left))],
            "del",
        ),
        _render_diff_paragraphs(
            [(op.new, op.changed) for op in ops], right, spans, "ins"
        ),
    )


def render_unified(
    ops: list[DiffOp],
    *,
    decisions: dict[int, bool] | None = None,
    interactive: bool = False,
) -> str:
    """Render one text with inline deletions, insertions and review buttons.

    Args:
        ops: Fragments returned by :func:`diff_ops`.
        decisions: Reviewed hunks: ``True`` accepted, ``False`` rejected.
        interactive: Whether undecided hunks get accept and reject buttons.

    Returns:
        Escaped HTML.
    """
    decisions = decisions or {}
    parts: list[str] = []
    for op in ops:
        if not op.changed:
            parts.append(_escape(op.new))
            continue
        decision = decisions.get(op.hunk)
        if decision is True:
            parts.append(_escape(op.new))
            continue
        if decision is False:
            parts.append(f'<span class="diff-rejected">{_escape(op.old)}</span>')
            continue
        inner = ""
        if op.old:
            inner += f'<del class="diff-del">{_escape(op.old)}</del>'
        if op.old and op.new:
            inner += '<span class="diff-separator" aria-hidden="true"> → </span>'
        if op.new:
            inner += f'<ins class="diff-ins">{_escape(op.new)}</ins>'
        if interactive:
            inner += (
                '<span class="hunk-actions">'
                '<button type="button" class="hunk-btn accept" data-act="accept" '
                'title="Принять правку">✓</button>'
                '<button type="button" class="hunk-btn reject" data-act="reject" '
                'title="Отклонить правку">✕</button></span>'
            )
        parts.append(f'<span class="hunk" data-hunk="{op.hunk}">{inner}</span>')
    return "".join(parts)


def split_paragraphs(text: str) -> list[Paragraph]:
    """Return the non-empty paragraphs of a text with their body offsets.

    Args:
        text: Transcript-like text with blank lines between paragraphs.

    Returns:
        Paragraphs in order; offsets refer to ``text``.
    """
    paragraphs: list[Paragraph] = []
    position = 0
    breaks = [*_PARAGRAPH_BREAK_RE.finditer(text), None]
    for match in breaks:
        end = match.start() if match else len(text)
        chunk = text[position:end]
        if chunk.strip():
            label = _SPEAKER_RE.match(chunk)
            lead = label.end() if label else len(chunk) - len(chunk.lstrip())
            start = position + lead
            stop = position + len(chunk.rstrip())
            paragraphs.append(
                Paragraph(
                    index=len(paragraphs),
                    start=start,
                    end=stop,
                    speaker=label.group(1).strip() if label else None,
                    body=text[start:stop],
                )
            )
        if match:
            position = match.end()
    return paragraphs


def replace_paragraph(text: str, index: int, body: str) -> str:
    """Replace one paragraph body while keeping its label and separators.

    Args:
        text: Text containing the paragraph.
        index: Paragraph index from :func:`split_paragraphs`.
        body: New paragraph body; blank lines inside it are collapsed.
            Empty text deletes the whole paragraph, including its label.

    Returns:
        The updated text.

    Raises:
        IndexError: If the paragraph does not exist.
    """
    paragraph = split_paragraphs(text)[index]
    clean = _BLANK_LINES_RE.sub("\n", body.strip())
    if not clean:
        before = list(_PARAGRAPH_BREAK_RE.finditer(text, 0, paragraph.start))
        after = _PARAGRAPH_BREAK_RE.search(text, paragraph.end)
        start = before[-1].end() if before else 0
        end = after.end() if after else len(text)
        if after is None and before:
            start = before[-1].start()
        return text[:start] + text[end:]
    return text[: paragraph.start] + clean + text[paragraph.end :]


def _words(text: str) -> frozenset[str]:
    words = _WORD_RE.findall(text.casefold())
    long_words = frozenset(word for word in words if len(word) > 2)
    return long_words or frozenset(words)


def _similarity(left: frozenset[str], right: frozenset[str]) -> float:
    if not left or not right:
        return 0.0
    common = len(left & right)
    jaccard = common / len(left | right)
    # A summary can retain only a small part of a long reply.  Comparing the
    # overlap with the shorter text keeps those replies as anchors without
    # treating a single shared word as evidence of a match.
    containment = common / min(len(left), len(right))
    return max(jaccard, containment / 2 if common >= 2 and containment >= 0.4 else 0.0)


def _containment(part: frozenset[str], whole: frozenset[str]) -> float:
    return len(part & whole) / len(part) if part else 0.0


def _match_paragraphs(
    source: list[frozenset[str]],
    target: list[frozenset[str]],
    source_speakers: list[str | None],
    target_speakers: list[str | None],
) -> dict[int, int]:
    """Find a monotonic best-similarity matching of target to source paragraphs."""
    n, m = len(source), len(target)
    band = max(25, abs(n - m) + 10)
    best: dict[tuple[int, int], tuple[float, tuple[int, int] | None, bool]] = {
        (0, 0): (0.0, None, False)
    }
    for i in range(n + 1):
        center = i * m / n
        low, high = max(0, int(center) - band), min(m, int(center) + band)
        for j in range(low, high + 1):
            if i == j == 0:
                continue
            options: list[tuple[float, tuple[int, int] | None, bool]] = []
            if (i - 1, j) in best:
                options.append((best[(i - 1, j)][0], (i - 1, j), False))
            if (i, j - 1) in best:
                options.append((best[(i, j - 1)][0], (i, j - 1), False))
            if i and j and (i - 1, j - 1) in best:
                score = _similarity(source[i - 1], target[j - 1])
                if (
                    source_speakers[i - 1] is not None
                    and target_speakers[j - 1] is not None
                    and source_speakers[i - 1] != target_speakers[j - 1]
                ):
                    score *= 0.4
                if score >= _MIN_SIMILARITY:
                    if (
                        source_speakers[i - 1] is not None
                        and source_speakers[i - 1] == target_speakers[j - 1]
                    ):
                        score += 0.02
                    options.append(
                        (best[(i - 1, j - 1)][0] + score, (i - 1, j - 1), True)
                    )
            if options:
                best[(i, j)] = max(options, key=lambda option: option[0])
    cell: tuple[int, int] | None = (n, m) if (n, m) in best else None
    matches: dict[int, int] = {}
    while cell is not None and cell != (0, 0):
        _score, previous, matched = best[cell]
        if matched:
            matches[cell[1] - 1] = cell[0] - 1
        cell = previous
    return matches


def _paragraph_parts(text: str) -> tuple[str | None, frozenset[str]]:
    label = _SPEAKER_RE.match(text)
    return (
        label.group(1).strip().casefold() if label else None,
        _words(text[label.end() :] if label else text),
    )


def _fill_speaker_gaps(
    matches: dict[int, int],
    source_speakers: list[str | None],
    target_speakers: list[str | None],
) -> dict[int, tuple[int, int]]:
    """Recover rewritten replies between anchors when speaker order agrees."""
    ranges: dict[int, tuple[int, int]] = {}
    anchors = [
        (-1, -1),
        *sorted(matches.items()),
        (len(target_speakers), len(source_speakers)),
    ]
    for (left_target, left_source), (right_target, right_source) in itertools.pairwise(
        anchors
    ):
        source_gap = source_speakers[left_source + 1 : right_source]
        target_gap = target_speakers[left_target + 1 : right_target]
        if (
            source_gap
            and all(source_gap)
            and source_gap == target_gap
            and (left_target >= 0 or right_target < len(target_speakers))
        ):
            for offset in range(len(source_gap)):
                matches[left_target + 1 + offset] = left_source + 1 + offset
        elif (
            target_gap
            and all(target_gap)
            and len(source_gap) > len(target_gap)
            and source_gap[0] == target_gap[0]
            and source_gap[-1] == target_gap[-1]
            and (left_target >= 0 or right_target < len(target_speakers))
        ):
            # Condensing a conversation can combine turns separated by brief
            # questions. Preserve the bounded intervals only when every target
            # speaker still occurs in the same order in the original gap.
            positions = []
            cursor = 0
            for speaker in target_gap:
                try:
                    cursor = source_gap.index(speaker, cursor)
                except ValueError:
                    break
                positions.append(left_source + 1 + cursor)
                cursor += 1
            if len(positions) == len(target_gap):
                for offset, start in enumerate(positions):
                    end = (
                        positions[offset + 1] - 1
                        if offset + 1 < len(positions)
                        else right_source - 1
                    )
                    matches[left_target + 1 + offset] = start
                    ranges[left_target + 1 + offset] = (start, end)
    return ranges


def align_paragraphs(
    source: list[str], target: list[str]
) -> list[tuple[int, int] | None]:
    """Map each target paragraph to the range of source paragraphs it covers.

    Equal paragraph counts map one to one, which is the usual result of LLM
    tasks that keep paragraph order. Otherwise monotonic text matches anchor
    the order; matching speaker sequences recover rewritten replies between
    anchors. Unmatched source paragraphs can join a neighbouring target
    paragraph that contains most of their words (merged replies).

    Args:
        source: Source paragraph texts, e.g. recognised utterances.
        target: Edited paragraph texts.

    Returns:
        For each target paragraph an inclusive ``(first, last)`` source index
        range, or ``None`` when no source paragraph corresponds to it.
    """
    if not source or not target:
        return [None] * len(target)
    if len(source) == len(target):
        return [(index, index) for index in range(len(target))]
    source_parts = [_paragraph_parts(text) for text in source]
    target_parts = [_paragraph_parts(text) for text in target]
    source_speakers = [speaker for speaker, _words in source_parts]
    target_speakers = [speaker for speaker, _words in target_parts]
    source_words = [words for _speaker, words in source_parts]
    target_words = [words for _speaker, words in target_parts]
    matches = _match_paragraphs(
        source_words, target_words, source_speakers, target_speakers
    )
    recovered = _fill_speaker_gaps(matches, source_speakers, target_speakers)
    ranges: dict[int, list[int]] = {
        j: list(recovered.get(j, (i, i))) for j, i in matches.items()
    }
    owner = {
        i: j for j, (first, last) in ranges.items() for i in range(first, last + 1)
    }
    anchors: list[int | None] = [None, *sorted(owner), None]
    for previous, following in itertools.pairwise(anchors):
        first = 0 if previous is None else previous + 1
        last = len(source) if following is None else following
        # Within a gap the prefix joins the previous paragraph and the suffix
        # the next one, so the resulting ranges stay ordered.
        switched = False
        for i in range(first, last):
            previous_threshold = (
                _SPEAKER_MERGE_CONTAINMENT
                if previous is not None
                and source_speakers[i] is not None
                and source_speakers[i] == target_speakers[owner[previous]]
                else _MERGE_CONTAINMENT
            )
            following_threshold = (
                _SPEAKER_MERGE_CONTAINMENT
                if following is not None
                and source_speakers[i] is not None
                and source_speakers[i] == target_speakers[owner[following]]
                else _MERGE_CONTAINMENT
            )
            to_previous = (
                _containment(source_words[i], target_words[owner[previous]])
                if previous is not None
                and (
                    source_speakers[i] is None
                    or target_speakers[owner[previous]] is None
                    or source_speakers[i] == target_speakers[owner[previous]]
                )
                else -1.0
            )
            to_following = (
                _containment(source_words[i], target_words[owner[following]])
                if following is not None
                and (
                    source_speakers[i] is None
                    or target_speakers[owner[following]] is None
                    or source_speakers[i] == target_speakers[owner[following]]
                )
                else -1.0
            )
            if (
                not switched
                and to_previous >= to_following
                and to_previous >= previous_threshold
            ):
                ranges[owner[previous]][1] = i
            elif to_following >= following_threshold:
                switched = True
                ranges[owner[following]][0] = min(ranges[owner[following]][0], i)
    return [
        (ranges[j][0], ranges[j][1]) if j in ranges else None
        for j in range(len(target))
    ]
