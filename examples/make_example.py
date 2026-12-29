"""Create the example files. Every record is invented by this script.

    python examples/make_example.py
"""
from __future__ import annotations

import datetime as dt
import io
import random
from pathlib import Path

import matplotlib
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

HERE = Path(__file__).parent
COLUMNS = ["Kayıt No", "Ad", "Soyad", "Şikayet", "Son Geliş", "Sonraki Randevu", "Ödeme"]
FIRST = """Defne Kuzey Rüzgar Deniz Işıl Çınar Nehir Yağız Lale Umut Güneş Ozan Derya Şafak Irmak Poyraz
Bahar Doruk İpek Alp Yonca Ege Özge Tuna""".split()
# The surnames mean "example", "sample", "fiction", "template" and so on.
LAST = """Örnekoğlu Denemeci Taslak Uydurmaz Kurgu Hayali Numune Varsayım Temsili Şablon Prova Yapay Mecaz
Senaryo Farazi Tasvir""".split()
COMPLAINTS = """Baş ağrısı;Mide bulantısı;Sırt ağrısı;Uykusuzluk;Boğaz ağrısı;Diz ağrısı;Baş dönmesi;Halsizlik;
Kulak çınlaması;Göz kuruluğu;Bilek burkulması;Cilt döküntüsü""".replace("\n", "").split(";")


def records(n: int = 48, seed: int = 7) -> list[dict[str, str]]:
    """Invented rows. First names and surnames repeat, the pairs do not (up to 48 rows)."""
    rng = random.Random(seed)
    start = dt.date(2026, 6, 1)
    next_days = rng.sample(range(100, 260), n)  # every next appointment is unique
    out = []
    for i in range(n):
        values = [
            str(i + 1), FIRST[i % len(FIRST)], LAST[(i * 5 + i // 16) % len(LAST)], rng.choice(COMPLAINTS),
            f"{start + dt.timedelta(days=rng.randrange(90)):%d.%m.%Y}",
            f"{start + dt.timedelta(days=next_days[i]):%d.%m.%Y}",
            rng.choice(["Ödendi", "Ödendi", "Bekliyor"]),
        ]  # fmt: skip
        out.append(dict(zip(COLUMNS, values)))
    return out


def register_fonts() -> None:
    """The built-in PDF fonts have no ğ, ş, ı or İ."""
    fonts = Path(matplotlib.get_data_path()) / "fonts/ttf"
    pdfmetrics.registerFont(TTFont("DejaVu", fonts / "DejaVuSans.ttf"))
    pdfmetrics.registerFont(TTFont("DejaVu-Bold", fonts / "DejaVuSans-Bold.ttf"))


def text_pdf(paragraphs: list[str]) -> bytes:
    """A PDF with running text and no table."""
    register_fonts()
    style = ParagraphStyle("text", fontName="DejaVu", fontSize=10, leading=14, spaceAfter=8)
    buffer = io.BytesIO()
    SimpleDocTemplate(buffer, pagesize=A4, invariant=1).build([Paragraph(p, style) for p in paragraphs])
    return buffer.getvalue()


def make_pdf(path: Path, rows: list[dict[str, str]], repeat_header: bool = True) -> None:
    register_fonts()
    title = ParagraphStyle("title", fontName="DejaVu-Bold", fontSize=14, leading=20)
    note = ParagraphStyle("note", fontName="DejaVu", fontSize=9, leading=13, textColor=colors.HexColor("#a33000"))
    table = Table([list(rows[0]), *(list(r.values()) for r in rows)], repeatRows=int(repeat_header),
                  colWidths=[60, 80, 100, 130, 90, 120, 80])  # fmt: skip
    # Horizontal lines only, like many real reports: columns are visible by alignment alone.
    table.setStyle(TableStyle([
        ("FONT", (0, 0), (-1, -1), "DejaVu", 9), ("FONT", (0, 0), (-1, 0), "DejaVu-Bold", 9),
        ("LINEBELOW", (0, 0), (-1, -1), 0.4, colors.HexColor("#cccccc")),
    ]))  # fmt: skip
    # invariant: no time stamp, so the same input always gives the same file
    SimpleDocTemplate(str(path), pagesize=landscape(A4), title="Uydurma örnek veri", invariant=1).build([
        Paragraph("Klinik randevu listesi", title),
        Paragraph("UYDURMA ÖRNEK VERİ. Kişiler ve kayıtlar examples/make_example.py tarafından üretildi. "
                  "Gerçek kişilerle ilgisi yoktur. (Synthetic data, no real persons.)", note),
        Spacer(1, 10), table,
    ])  # fmt: skip


if __name__ == "__main__":
    make_pdf(HERE / "ornek_randevu_listesi.pdf", records())
    print("ornek_randevu_listesi.pdf yazıldı")
