from pathlib import Path

import pytest
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import BaseDocTemplate, Frame, PageTemplate, Paragraph, SimpleDocTemplate, Table, TableStyle

from examples.make_example import COLUMNS, make_pdf, records, register_fonts
from localrag.documents import DocumentError, load, split_header

EXAMPLES = Path(__file__).parents[1] / "examples"
PROSE = (EXAMPLES / "ornek_cihaz_kilavuzu.txt").read_text(encoding="utf-8").split("\n\n")


def rows_of(path):
    return [c.fields for c in load(path.name, path.read_bytes()) if c.kind == "row"]


def test_example_table_is_read_without_a_single_error():
    assert rows_of(EXAMPLES / "ornek_randevu_listesi.pdf") == records()


@pytest.mark.parametrize("n, repeat_header", [(2, True), (23, False), (48, False), (100, True)])
def test_tables_over_several_pages(tmp_path, n, repeat_header):
    make_pdf(tmp_path / "t.pdf", records(n), repeat_header)
    assert rows_of(tmp_path / "t.pdf") == records(n)


def test_text_outside_the_table_is_kept_once():
    chunks = load("a.pdf", (EXAMPLES / "ornek_randevu_listesi.pdf").read_bytes())
    texts = [c.content for c in chunks if c.kind == "text"]
    assert len(texts) == 1 and "UYDURMA ÖRNEK VERİ" in texts[0] and "Örnekoğlu" not in texts[0]
    assert {c.source for c in chunks} == {"a.pdf"}


def test_table_with_grid_lines_and_a_wrapped_header(tmp_path):
    register_fonts()
    data = [["Ad", "Son\nGeliş", "Not"], ["Lale", "01.06.2026", "ilk\nmuayene"], ["Umut", "02.06.2026", "kontrol"]]
    grid = TableStyle([("FONT", (0, 0), (-1, -1), "DejaVu", 9), ("GRID", (0, 0), (-1, -1), 0.5, colors.black)])
    SimpleDocTemplate(str(tmp_path / "t.pdf")).build([Table(data, style=grid)])
    assert rows_of(tmp_path / "t.pdf") == [
        {"Ad": "Lale", "Son Geliş": "01.06.2026", "Not": "ilk muayene"},
        {"Ad": "Umut", "Son Geliş": "02.06.2026", "Not": "kontrol"},
    ]


@pytest.mark.parametrize("columns", [1, 2, 3, 4])
def test_running_text_is_not_mistaken_for_a_table(tmp_path, columns):
    register_fonts()
    width = 17 * cm / columns
    frames = [Frame(2 * cm + i * width, 2 * cm, width - 0.8 * cm, 25 * cm) for i in range(columns)]
    document = BaseDocTemplate(str(tmp_path / "t.pdf"))
    document.addPageTemplates(PageTemplate(frames=frames))
    document.build([Paragraph(p, ParagraphStyle("p", fontName="DejaVu", fontSize=8)) for p in PROSE * 3])
    chunks = load("t.pdf", (tmp_path / "t.pdf").read_bytes())
    assert chunks and all(c.kind == "text" for c in chunks)


def test_header_rules():
    body = [["Lale", "a", "b"], ["Umut", "c", "d"]]
    assert split_header([["Liste", "", ""], ["Ad", "Not", "Not"], *body], None) == (["Ad", "Not", "Not (2)"], body)
    assert split_header([["1", "a", "b"], ["2", "c", "d"]], None) is None  # no column names at all
    assert split_header([["1", "a", "b"]], ["No", "X", "Y"]) == (["No", "X", "Y"], [["1", "a", "b"]])


def test_damaged_file_gives_a_readable_error():
    with pytest.raises(DocumentError, match=r"a\.pdf"):
        load("a.pdf", b"this is not a PDF")


def test_example_columns_are_the_documented_ones():
    assert list(records(1)[0]) == COLUMNS


@pytest.mark.parametrize("valign", ["TOP", "MIDDLE", "BOTTOM"])
@pytest.mark.parametrize("rules", [[], [("LINEBELOW", (0, 0), (-1, -1), 0.4, colors.grey)]])
def test_wrapped_cells_stay_in_their_row(tmp_path, valign, rules):
    register_fonts()
    data = [["No", "Ad", "Şikayet"], ["1", "Lale", "Şiddetli baş\nağrısı ve\nbaş dönmesi"], ["2", "Umut", "Öksürük"],
            ["3", "Ege", "Sırt ve bel\nağrısı"], ["4", "Nehir", "Halsizlik"]]  # fmt: skip
    style = TableStyle([("FONT", (0, 0), (-1, -1), "DejaVu", 9), ("VALIGN", (0, 0), (-1, -1), valign), *rules])
    SimpleDocTemplate(str(tmp_path / "t.pdf")).build([Table(data, style=style)])
    assert [list(r.values()) for r in rows_of(tmp_path / "t.pdf")] == [
        [cell.replace("\n", " ") for cell in row] for row in data[1:]
    ]
