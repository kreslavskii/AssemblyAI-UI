import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

from src.transcriber import (
    TranscriptionResult,
    Utterance,
    export_docx,
    export_interview_docx,
)

WORD_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
NS = {"w": WORD_NS}


def _exported_xml(path: Path) -> ET.Element:
    with zipfile.ZipFile(path) as archive:
        assert {
            "[Content_Types].xml",
            "_rels/.rels",
            "word/document.xml",
        }.issubset(archive.namelist())
        return ET.fromstring(archive.read("word/document.xml"))


def _element_text(element: ET.Element) -> str:
    return "".join(node.text or "" for node in element.findall(".//w:t", NS))


def _paragraph(root: ET.Element, text: str) -> ET.Element:
    return next(
        paragraph
        for paragraph in root.findall(".//w:p", NS)
        if _element_text(paragraph) == text
    )


def _run(root: ET.Element, text: str) -> ET.Element:
    return next(
        run
        for run in root.findall(".//w:r", NS)
        if _element_text(run) == text
    )


def test_docx_converts_common_markdown_to_word_formatting(tmp_path: Path) -> None:
    markdown = """# Раздел

Обычный **жирный**, *курсив*, ~~зачёркнутый~~, `код` и [ссылка](https://example.com?a=1&b=2).

- Первый
  - Вложенный
- Второй

3. Третий
4. Четвёртый

> Цитата

---

| Имя | Значение |
|:---|---:|
| A | **10** |

```python
print("ok")
```
"""
    output = tmp_path / "formatted.docx"

    export_docx(TranscriptionResult(full_text=markdown), output)

    root = _exported_xml(output)
    visible_text = _element_text(root)
    for marker in ("**", "~~", "`", "# Раздел", "[ссылка]", "| Имя"):
        assert marker not in visible_text

    heading = _paragraph(root, "Раздел")
    assert heading.find("./w:pPr/w:outlineLvl", NS).get(f"{{{WORD_NS}}}val") == "0"
    assert _run(root, "Раздел").find("./w:rPr/w:b", NS) is not None
    assert _run(root, "жирный").find("./w:rPr/w:b", NS) is not None
    assert _run(root, "курсив").find("./w:rPr/w:i", NS) is not None
    assert _run(root, "зачёркнутый").find("./w:rPr/w:strike", NS) is not None
    assert _run(root, "код").find("./w:rPr/w:rFonts", NS) is not None

    link = root.find(".//w:fldSimple", NS)
    assert link is not None
    assert "https://example.com?a=1&b=2" in link.get(f"{{{WORD_NS}}}instr")
    link_run = _run(link, "ссылка")
    assert link_run.find("./w:rPr/w:u", NS) is not None

    assert _paragraph(root, "• Первый").find("./w:pPr/w:ind", NS) is not None
    assert _paragraph(root, "◦ Вложенный").find("./w:pPr/w:ind", NS) is not None
    assert _paragraph(root, "3. Третий").find("./w:pPr/w:ind", NS) is not None
    quote = _paragraph(root, "Цитата")
    assert quote.find("./w:pPr/w:pBdr/w:left", NS) is not None
    assert root.find(".//w:tbl", NS) is not None
    assert _run(root, "Имя").find("./w:rPr/w:b", NS) is not None

    code = _paragraph(root, 'print("ok")')
    assert code.find("./w:pPr/w:shd", NS) is not None
    assert _run(code, 'print("ok")').find("./w:rPr/w:rFonts", NS) is not None


def test_docx_formats_markdown_inside_speaker_utterances(tmp_path: Path) -> None:
    output = tmp_path / "speakers.docx"
    result = TranscriptionResult(
        full_text="",
        utterances=[
            Utterance(
                speaker="A",
                text="Это **важно** и *срочно*.",
                start_ms=0,
                end_ms=1000,
            )
        ],
    )

    export_docx(result, output)

    root = _exported_xml(output)
    assert "**" not in _element_text(root)
    assert _run(root, "Speaker A: ").find("./w:rPr/w:b", NS) is not None
    assert _run(root, "важно").find("./w:rPr/w:b", NS) is not None
    assert _run(root, "срочно").find("./w:rPr/w:i", NS) is not None


def test_interview_docx_keeps_template_font_while_formatting_markdown(
    tmp_path: Path,
) -> None:
    output = tmp_path / "interview.docx"

    export_interview_docx(
        TranscriptionResult(full_text="## Вывод\n\nТекст с **акцентом**."),
        output,
    )

    root = _exported_xml(output)
    assert "## Вывод" not in _element_text(root)
    heading_run = _run(root, "Вывод")
    heading_fonts = heading_run.find("./w:rPr/w:rFonts", NS)
    assert heading_fonts is not None
    assert heading_fonts.get(f"{{{WORD_NS}}}ascii") == "Times New Roman"
    assert heading_run.find("./w:rPr/w:b", NS) is not None
    assert _run(root, "акцентом").find("./w:rPr/w:b", NS) is not None
