"""Accessible audio controls and validation of fragment boundaries."""

from __future__ import annotations

from html.parser import HTMLParser

import pytest

from NiceGUI.playback import controls_html


class _Elements(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.elements: list[tuple[str, dict[str, str | None]]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.elements.append((tag, dict(attrs)))


def test_recording_controls_are_accessible_before_audio_metadata_arrives() -> None:
    parser = _Elements()
    parser.feed(controls_html())

    buttons = [attrs for tag, attrs in parser.elements if tag == "button"]
    assert [button["aria-label"] for button in buttons] == [
        "Воспроизвести",
    ]
    assert "media-skip" not in controls_html()
    assert all(button["type"] == "button" for button in buttons)
    assert all("disabled" in button for button in buttons)
    seek = next(attrs for tag, attrs in parser.elements if tag == "input")
    assert seek["type"] == "range"
    assert seek["aria-label"] == "Позиция в записи"
    assert "disabled" in seek
    assert not any(tag in {"audio", "script"} for tag, _ in parser.elements)


def test_fragment_controls_expose_the_range_and_relative_seek_label() -> None:
    parser = _Elements()
    parser.feed(controls_html(1250, 10750))

    wrapper = parser.elements[0][1]
    assert (wrapper["data-start"], wrapper["data-end"]) == ("1250", "10750")
    seek = next(attrs for tag, attrs in parser.elements if tag == "input")
    assert seek["aria-label"] == "Позиция во фрагменте"
    assert seek["min"] == "0"


@pytest.mark.parametrize(
    ("start", "end"),
    [
        (0, None),
        (None, 1000),
        (-1, 1000),
        (1000, 1000),
        (1000, 0),
        ('"><script>', 1000),
    ],
)
def test_invalid_fragment_boundaries_cannot_produce_controls(start, end) -> None:
    with pytest.raises(ValueError):
        controls_html(start, end)
