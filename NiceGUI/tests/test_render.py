"""Transcript reply anchors preserve their recognised source identity."""

from __future__ import annotations

from NiceGUI.render import Segment, processed_segments, render_segments


def test_merged_processed_reply_keeps_original_indices_and_audio_range() -> None:
    """Alignment positions map back to Segment.index, including non-zero indices."""
    source = [
        Segment(5, "A", "Мы производим медицинское оборудование мониторы", 100, 1000),
        Segment(8, "A", "Для кардиологии и реанимации тоже", 1000, 2000),
        Segment(11, "B", "Сколько человек работает в разработке", 2000, 3000),
    ]

    edited = processed_segments(
        "[A]: Мы производим медицинское оборудование мониторы для кардиологии "
        "и реанимации тоже\n\n[B]: Сколько человек работает в разработке",
        source,
    )

    assert [segment.source_span for segment in edited] == [(5, 8), (11, 11)]
    assert [(segment.start_ms, segment.end_ms) for segment in edited] == [
        (100, 2000),
        (2000, 3000),
    ]


def test_unmatched_processed_reply_has_no_scroll_or_audio_anchor() -> None:
    """An inserted paragraph must not impersonate a source reply with its index."""
    source = [Segment(7, "A", "Компания производит кардиологические мониторы", 0, 1000)]

    edited = processed_segments(
        "[A]: Компания производит кардиологические мониторы\n\n"
        "[B]: Совершенно новая вставленная реплика",
        source,
    )

    assert edited[0].source_span == (7, 7)
    assert edited[1].source_span is None
    assert edited[1].start_ms is None
    assert edited[1].end_ms is None
    markup = render_segments(
        [edited[1]], colors={}, playable=True, editable=True, empty=""
    )
    assert "data-source-first" not in markup
    assert 'data-act="play"' not in markup
    assert 'data-act="edit"' in markup


def test_reply_source_anchors_remain_when_recording_is_unavailable() -> None:
    """Text synchronisation does not depend on player availability."""
    segment = Segment(3, "A", "<script>safe</script>", source_span=(6, 8))

    markup = render_segments(
        [segment], colors={}, playable=False, editable=False, empty=""
    )

    assert 'data-index="3"' in markup
    assert 'data-source-first="6" data-source-last="8"' in markup
    assert "<script>" not in markup
    assert "&lt;script&gt;safe&lt;/script&gt;" in markup
