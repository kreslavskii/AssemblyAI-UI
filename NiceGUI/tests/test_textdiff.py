"""Text comparison used for reviewing LLM edits and mapping replies to audio."""

from __future__ import annotations

from html.parser import HTMLParser

import pytest

from NiceGUI.render import Segment, processed_segments
from NiceGUI.textdiff import (
    align_paragraphs,
    change_count,
    diff_ops,
    rebuild,
    render_side_by_side,
    render_unified,
    replace_paragraph,
    split_paragraphs,
)

_BEFORE = (
    "[Интервьюер]: Как у вас устроен процесс?\n\n"
    "[Респондент]: Честно говоря, по-разному. Ну и есть обращения.\n\n"
    "[Интервьюер]: Понятно."
)
_PAIRS = [
    (_BEFORE, _BEFORE),
    (
        _BEFORE,
        _BEFORE.replace("Честно говоря, по-разному. ", "").replace("Ну и есть", "Есть"),
    ),
    (_BEFORE, _BEFORE + "\n\n[Респондент]: Добавленная реплика."),
    (_BEFORE, _BEFORE.split("\n\n", 1)[1]),
    ("", "Новый текст."),
    ("Старый текст.", ""),
    ("Одна строка\nвторая строка", "Одна строка  вторая  строка"),
    (_BEFORE, _BEFORE.replace("\n\n", "\n\n\n")),
]


class _RenderedText(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.text: list[str] = []
        self.spans: list[tuple[int, int]] = []

    def handle_data(self, data: str) -> None:
        self.text.append(data)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = dict(attrs)
        if values.get("class") == "diff-paragraph" and "data-source-first" in values:
            self.spans.append(
                (int(values["data-source-first"]), int(values["data-source-last"]))
            )


@pytest.mark.parametrize(("before", "after"), _PAIRS)
def test_rebuild_restores_either_text_exactly(before: str, after: str) -> None:
    """Accepting all changes gives the edit, rejecting all gives the original."""
    ops = diff_ops(before, after)
    hunks = {op.hunk for op in ops if op.changed}

    assert rebuild(ops) == after
    assert rebuild(ops, hunks) == before
    assert sorted(hunks) == list(range(change_count(ops)))


def test_rejecting_one_change_keeps_the_others() -> None:
    """Separate changes are independent; adjacent ones form one change."""
    after = _BEFORE.replace("процесс?", "процесс сбора?").replace("Ну и есть", "Есть")
    ops = diff_ops(_BEFORE, after)

    assert change_count(ops) == 2
    partly = rebuild(ops, {0})
    assert "устроен процесс?" in partly
    assert "Ну и есть" not in partly
    assert "Есть обращения" in partly
    adjacent = _BEFORE.replace("Честно говоря, по-разному. Ну и есть", "Есть")
    assert change_count(diff_ops(_BEFORE, adjacent)) == 1


def test_changes_stay_word_level_and_paragraph_local() -> None:
    """A changed word is reported alone, not the whole paragraph."""
    ops = diff_ops(
        "Первый абзац тут.\n\nВторой абзац тут.",
        "Первый абзац здесь.\n\nВторой абзац тут.",
    )
    changed = [op for op in ops if op.changed]

    assert [(op.old, op.new) for op in changed] == [("тут", "здесь")]


def test_rendering_escapes_text_and_marks_changes() -> None:
    """Transcript text can never inject markup into the page."""
    ops = diff_ops("Текст <b>старый</b>", "Текст <script>alert(1)</script>")
    left, right = render_side_by_side(ops)
    unified = render_unified(ops, interactive=True)

    for html in (left, right, unified):
        assert "<script>" not in html
        assert "<b>" not in html
    assert "diff-del" in left
    assert "diff-ins" in right
    assert 'data-act="reject"' in unified


def test_unified_rendering_reflects_decisions() -> None:
    """Accepted changes look like plain text, rejected ones show the original."""
    ops = diff_ops("раз два три", "раз ДВА три")

    accepted = render_unified(ops, decisions={0: True}, interactive=True)
    rejected = render_unified(ops, decisions={0: False}, interactive=True)

    assert accepted == "раз ДВА три"
    assert 'diff-rejected">два<' in rejected
    assert "hunk-btn" not in accepted + rejected


def test_replacement_has_a_visible_separator_only_while_reviewing() -> None:
    """The removed and inserted words cannot read as one combined word."""
    ops = diff_ops("Есть обращения.", "Также обращения.")

    rendered = render_unified(ops)

    assert (
        '</del><span class="diff-separator" aria-hidden="true"> → </span><ins'
        in rendered
    )
    assert "diff-separator" not in render_unified(ops, decisions={0: True})
    assert "diff-separator" not in render_unified(ops, decisions={0: False})
    assert rebuild(ops) == "Также обращения."
    assert rebuild(ops, {0}) == "Есть обращения."


@pytest.mark.parametrize(("before", "after"), _PAIRS)
def test_compare_anchors_preserve_both_texts_exactly(before: str, after: str) -> None:
    """Paragraph wrappers and split diff marks do not alter displayed content."""
    left, right = render_side_by_side(diff_ops(before, after))

    for markup, expected in ((left, before), (right, after)):
        parser = _RenderedText()
        parser.feed(markup)
        assert "".join(parser.text) == expected


def test_compare_anchors_follow_merged_and_dropped_replies() -> None:
    """Scroll anchors identify actual source paragraphs despite unequal counts."""
    source = [
        "Добрый день расскажите пожалуйста о компании",
        "Мы производим медицинское оборудование мониторы",
        "Для кардиологии и реанимации тоже",
        "Спасибо за подробный ответ",
        "Сколько человек работает в разработке",
    ]
    target = [source[0], source[1] + " " + source[2], source[4]]

    left, right = render_side_by_side(
        diff_ops("\n\n".join(source), "\n\n".join(target))
    )
    left_parser, right_parser = _RenderedText(), _RenderedText()
    left_parser.feed(left)
    right_parser.feed(right)

    assert left_parser.spans == [(i, i) for i in range(5)]
    assert right_parser.spans == [(0, 0), (1, 2), (4, 4)]


def test_split_paragraphs_reads_labels_and_offsets() -> None:
    """Offsets point at the body, so replacements keep labels intact."""
    text = "[Врач]: Первый ответ.\n\nБез метки.\n\n  [Пациент] :  Второй ответ.  "
    paragraphs = split_paragraphs(text)

    assert [(p.speaker, p.body) for p in paragraphs] == [
        ("Врач", "Первый ответ."),
        (None, "Без метки."),
        ("Пациент", "Второй ответ."),
    ]
    assert all(text[p.start : p.end] == p.body for p in paragraphs)


def test_replace_paragraph_keeps_label_and_separators() -> None:
    """A corrected reply cannot split into new paragraphs."""
    text = "[Врач]: Первый ответ.\n\n[Пациент]: Второй ответ."

    updated = replace_paragraph(text, 1, "Исправлено.\n\nПродолжение.")

    assert updated == "[Врач]: Первый ответ.\n\n[Пациент]: Исправлено.\nПродолжение."
    with pytest.raises(IndexError):
        replace_paragraph(text, 5, "Нет такой реплики")


@pytest.mark.parametrize("index", [0, 1, 2])
def test_empty_replacement_deletes_reply_label_and_one_separator(index: int) -> None:
    """Deleting first, middle or last reply keeps the remaining paragraphs intact."""
    paragraphs = ["[A]: Первый ответ.", "Без метки.", "[B]: Последний ответ."]
    text = "\n\n".join(paragraphs)

    assert replace_paragraph(text, index, "  \n ") == "\n\n".join(
        paragraph for i, paragraph in enumerate(paragraphs) if i != index
    )
    assert replace_paragraph(paragraphs[0], 0, "") == ""


def test_alignment_maps_equal_counts_one_to_one() -> None:
    """LLM tasks that keep paragraphs give an exact mapping."""
    assert align_paragraphs(["а", "б", "в"], ["А", "Б", "В"]) == [
        (0, 0),
        (1, 1),
        (2, 2),
    ]
    assert align_paragraphs([], ["текст"]) == [None]
    assert align_paragraphs(["текст"], []) == []


def test_alignment_covers_merged_replies_and_skips_dropped_ones() -> None:
    """A merged paragraph plays the audio of every reply it contains."""
    source = [
        "Добрый день расскажите пожалуйста о компании",
        "Мы производим медицинское оборудование мониторы",
        "Для кардиологии и реанимации тоже",
        "Сколько человек работает в разработке",
        "Около сорока человек вместе с тестированием",
    ]
    target = [
        "Добрый день расскажите пожалуйста о компании",
        "Мы производим медицинское оборудование мониторы для кардиологии и "
        "реанимации тоже",
        "Сколько человек работает в разработке",
        "Около сорока человек вместе с тестированием",
    ]

    spans = align_paragraphs(source, target)

    assert spans == [(0, 0), (1, 2), (3, 3), (4, 4)]


def test_short_summary_matches_a_long_reply_without_equal_paragraph_counts() -> None:
    """The fraction of retained original words can be small after shortening."""
    source = [
        "Мы производим медицинское оборудование: кардиологические мониторы, "
        "приборы для реанимации, лабораторные анализаторы, насосы и датчики. "
        "Работаем с больницами разных регионов, обучаем врачей, ремонтируем "
        "технику, доставляем расходные материалы и устанавливаем программы.",
        "Спасибо за встречу, до свидания.",
    ]

    assert align_paragraphs(source, ["Производим оборудование для больниц."]) == [
        (0, 0)
    ]


def test_rewritten_reply_keeps_its_place_between_matching_speakers() -> None:
    """Speaker order recovers a rewritten body with no shared vocabulary."""
    source = [
        "[Интервьюер]: Как изменилась работа предприятия?",
        "[Респондент]: Мы закупили станки и открыли цех.",
        "[Интервьюер]: Какие планы на следующий год?",
        "[Респондент]: Спасибо за встречу.",
    ]
    target = [
        source[0],
        "[Респондент]: Производство расширено, мощность увеличена вдвое.",
        source[2],
    ]

    assert align_paragraphs(source, target) == [(0, 0), (1, 1), (2, 2)]


def test_condensed_dialogue_uses_the_bounded_original_turns() -> None:
    """A rewritten answer can summarise several original question-answer turns."""
    source = [
        "[Интервьюер]: Расскажите про организацию работы.",
        "[Респондент]: Мы открыли новый отдел.",
        "[Интервьюер]: И что дальше?",
        "[Респондент]: Потом наняли сотрудников.",
        "[Интервьюер]: Какие планы на следующий год?",
    ]
    target = [
        source[0],
        "[Респондент]: Предприятие расширилось, производительность выросла.",
        source[4],
    ]

    assert align_paragraphs(source, target) == [(0, 0), (1, 3), (4, 4)]


def test_short_question_does_not_join_an_answer_with_the_same_words() -> None:
    """A short intervening question is not part of the speaker's merged answer."""
    source = [
        "[Респондент]: Новая линия работает круглосуточно, производство выросло.",
        "[Интервьюер]: Линия работает?",
        "[Респондент]: Мы закупили оборудование, построили склад, наняли сотрудников.",
    ]

    assert align_paragraphs(source, [source[0], source[2]]) == [(0, 0), (2, 2)]


def test_new_insertions_do_not_borrow_audio_even_with_the_same_speaker() -> None:
    """Known neighbours do not give a new paragraph a fictitious audio range."""
    source = [Segment(7, "А", "Станки закупили, отдел открыли.", 100, 1000, (7, 7))]
    before = "[А]: Станки закупили, отдел открыли.\n\n[А]: Совершенно новая вставка."
    after = before.replace(
        "Совершенно новая вставка.", "Добавлен авторский комментарий."
    )

    segments = processed_segments(after, source, reference_texts=[before])

    assert segments[0].source_span == (7, 7)
    assert segments[1].source_span is None
    assert segments[1].start_ms is None
    assert segments[1].end_ms is None


def test_successive_manual_corrections_keep_merged_reply_audio() -> None:
    """Use earlier edited versions when ASR and edited paragraph counts differ."""
    source = [
        Segment(
            5, "А", "Мы производим оборудование, выпускаем мониторы.", 100, 1000, (5, 5)
        ),
        Segment(
            8,
            "А",
            "Мониторы поставляем в больницы разных регионов.",
            1000,
            2000,
            (8, 8),
        ),
        Segment(11, "Б", "Какие планы на следующий год?", 2000, 3000, (11, 11)),
        Segment(
            15,
            "А",
            "Будем расширять производство и нанимать сотрудников.",
            3000,
            4000,
            (15, 15),
        ),
    ]
    first = (
        "[А]: Мы производим оборудование, выпускаем мониторы. "
        "Мониторы поставляем в больницы разных регионов.\n\n"
        "[Б]: Какие планы на следующий год?\n\n"
        "[А]: Будем расширять производство и нанимать сотрудников."
    )
    second = replace_paragraph(
        first, 0, "Техника востребована медицинскими учреждениями."
    )
    final = replace_paragraph(second, 0, "Покупатели довольны качеством продукции.")

    segments = processed_segments(final, source, reference_texts=[first, second])

    assert [segment.source_span for segment in segments] == [(5, 8), (11, 11), (15, 15)]
    assert [(segment.start_ms, segment.end_ms) for segment in segments] == [
        (100, 2000),
        (2000, 3000),
        (3000, 4000),
    ]
