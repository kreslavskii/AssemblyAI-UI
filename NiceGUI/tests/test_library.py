"""Session library built from folder names and step files only."""

# Test inputs are synthetic; they are not recordings or research results.

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path

import pytest

from NiceGUI.library import (
    group_sessions,
    human_datetime,
    parse_folder_name,
    plural,
    scan_sessions,
    session_filters,
    status_text,
)


@pytest.mark.parametrize(
    ("name", "title", "created"),
    [
        (
            "20260512_234316_интервью_с_гостем",
            "интервью_с_гостем",
            datetime(2026, 5, 12, 23, 43, 16),
        ),
        (
            "20261102_232559_196472_интервью",
            "интервью",
            datetime(2026, 11, 2, 23, 25, 59),
        ),
        (
            "20261102_203121_001_010101_120000",
            "001_010101_120000",
            datetime(2026, 11, 2, 20, 31, 21),
        ),
        ("20260603_181338_Встреча_copy_2", "Встреча", datetime(2026, 6, 3, 18, 13, 38)),
        ("20260603_181338", "Без названия", datetime(2026, 6, 3, 18, 13, 38)),
        ("original-session", "original-session", None),
    ],
)
def test_folder_names_become_titles_and_dates(
    name: str, title: str, created: datetime | None
) -> None:
    """Technical folder names turn into readable titles."""
    assert parse_folder_name(name) == (title, created)


def test_human_dates_and_russian_plurals() -> None:
    """Dates read naturally; numbers agree with nouns."""
    now = datetime(2026, 11, 3, 12, 0)
    forms = ("шаг", "шага", "шагов")

    assert human_datetime(datetime(2026, 11, 3, 9, 5), now) == "сегодня, 09:05"
    assert human_datetime(datetime(2026, 11, 2, 23, 59), now) == "вчера, 23:59"
    assert human_datetime(datetime(2026, 5, 9, 8, 0), now) == "9 мая, 08:00"
    assert human_datetime(datetime(2025, 10, 30, 16, 42), now) == "30 окт. 2025, 16:42"
    assert [plural(n, forms) for n in (1, 2, 5, 11, 21, 22, 25, 112)] == [
        "1 шаг",
        "2 шага",
        "5 шагов",
        "11 шагов",
        "21 шаг",
        "22 шага",
        "25 шагов",
        "112 шагов",
    ]


def _session(root: Path, name: str, steps: list[str], mtime: float) -> Path:
    folder = root / name
    (folder / "postprocess" / "steps").mkdir(parents=True)
    for step in steps:
        (folder / "postprocess" / "steps" / step).write_text("x", encoding="utf-8")
    session_file = folder / "session.json"
    session_file.write_text("{not parsed}", encoding="utf-8")
    os.utime(session_file, (mtime, mtime))
    return session_file


def test_scan_groups_repeated_runs_and_reads_status(tmp_path: Path) -> None:
    """Runs of one file are grouped; status comes from step files only."""
    trial, legacy = tmp_path / "trial", tmp_path / "legacy"
    newest = _session(
        trial,
        "20261030_164200_интервью_Иванов",
        ["01_edit_Правка.txt", "02_edit_Повторы.txt", "03_artifact_Реферат.txt"],
        1_900_000_000,
    )
    _session(legacy, "20261030_101500_Интервью_Иванов", [], 2_000_000_000)
    _session(legacy, "20261028_101500_Интервью_Иванов", [], 1_850_000_000)
    _session(legacy, "20261015_093000_совещание", [], 1_950_000_000)

    entries = scan_sessions([(trial, False), (legacy, True)])
    groups = group_sessions(entries)

    assert [group.title for group in groups] == [
        "интервью_Иванов",
        "Интервью_Иванов",
        "совещание",
    ]
    assert [len(group.entries) for group in groups] == [2, 1, 1]
    assert [group.latest.when.strftime("%d.%m") for group in groups] == [
        "30.10",
        "28.10",
        "15.10",
    ]
    assert [entry.when.strftime("%H:%M") for entry in groups[0].entries] == [
        "16:42",
        "10:15",
    ]
    assert groups[0].latest.path == newest
    assert [entry.when.strftime("%d.%m %H:%M") for entry in entries] == [
        "30.10 16:42",
        "30.10 10:15",
        "28.10 10:15",
        "15.10 09:30",
    ]
    first = groups[0].entries[0]
    assert first.path == newest
    assert status_text(first) == "обработка: 2 шага · реферат"
    assert status_text(groups[0].entries[1]) == "распознано"
    assert groups[0].entries[1].legacy is True
    assert [g.title for g in group_sessions(entries, "  СОВЕЩ ")] == ["совещание"]
    assert group_sessions(entries, "нет такого") == []


@pytest.mark.parametrize("applied", [True, False])
def test_filters_only_include_applied_precompression(tmp_path, applied):
    """A requested but skipped precompression must not appear as applied."""
    path = tmp_path / "session.json"
    path.write_text(
        json.dumps(
            {
                "precompression": {
                    "requested": True,
                    "applied": applied,
                    "preset": "m18",
                },
                "history": [
                    {"task_label": "Удаление повторов"},
                    {"task_label": "Очистка текста"},
                ],
            }
        ),
        encoding="utf-8-sig",
    )
    expected = ["Удаление повторов", "Очистка текста"]
    if applied:
        expected.insert(0, "Предкомпрессия m18")
    assert session_filters(path) == expected


def test_unprocessed_session_has_no_filter_labels(tmp_path):
    path = tmp_path / "session.json"
    path.write_text("{}", encoding="utf-8")
    assert session_filters(path) == []


def test_titles_use_the_recognised_file_name(tmp_path: Path) -> None:
    """The name of the uploaded file is read from the head of session.json."""
    root = tmp_path / "trial"
    first = _session(root, "20261030_164200_001_010101_120000", [], 2_000_000_000)
    payload = {
        "version": 3,
        "session_id": "x",
        "audio_file": "C:\\Записи\\001_010101_120000.m4a",
        "transcription_result": {"full_text": "x" * 20000},
    }
    first.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    os.utime(first, (2_000_000_000, 2_000_000_000))
    _session(root, "20261031_090000_001_010101_120000", [], 1_900_000_000)

    entries = scan_sessions([(root, False)])

    assert [entry.title for entry in entries] == [
        "001_010101_120000",
        "001_010101_120000.m4a",
    ]
