"""Documents and questions for comparing prompts. The benchmark itself never uses them."""
from __future__ import annotations

import datetime as dt
import random
import tempfile
from pathlib import Path

from examples.make_example import make_pdf

from .questions import Question, _pattern, table_questions

FIRST = "Aras Beste Cem Duru Emre Figen Gizem Haluk Ilgaz Jale Kerem Leyla Mert Nisan Onur Pelin".split()
LAST = "Deneysel Kurmaca Örneksoy Taslakçı Uydurgan Varsayar Yapıntı Müsvedde Eskiz Modelci".split()
BOOKS = """Kırmızı Pencere;Uzun Köprü;Sessiz Vadi;Mavi Saat;Son Vapur;Taş Bahçe;Gece Treni;Eski Harita;Yedi Kapı;
Cam Şehir""".replace("\n", "").split(";")

TEXT = [
    ("Yurda en geç saat kaçta girebilirim, cuma değil çarşamba günü?", "23.00'te", r"\b23\b"),
    ("Odamı değiştirmek istersem ne yapmalıyım?", "ilk iki haftasında dilekçe", r"dilekce|ilk iki hafta"),
    ("Çamaşır makinesini ne kadar süre ayırabilirim?", "en fazla iki saat ayrılabilir", r"\b(iki|2) saat"),
    ("Odada mum yakabilir miyim?", "mum kullanmak yasaktır", r"yasak|hayir|yakamaz"),
    ("Arkadaşım kaça kadar kalabilir?", "saat 21.00'de ayrılır", r"\b21\b"),
    ("Yurt parasını ne zaman yatırmam gerekiyor?", "ilk beş günü içinde", r"ilk (bes|5) gun"),
    ("Akşam yemeği kaçta bitiyor?", "17.30 ile 20.00", r"\b20[.:]00|\b17[.:]30"),
    ("Anahtarımı kaybettim, ne kadar ödeyeceğim?", "150 TL öder", r"\b150\b"),
    ("İnternete kaç cihaz bağlayabilirim?", "en fazla üç cihaz", r"\b(uc|3) cihaz"),
    ("Bisiklet kaç kilo?", "13 kilogramdır", r"\b13 (kilo|kg)"),
    ("Bisiklet nasıl katlanır?", "kırmızı kolu yukarı", r"kirmizi kol|pedallar"),
    ("Arka lastiğe kaç bar basmalıyım?", "arka tekerde 4 bar", r"\b(4|dort) bar"),
    ("Zincir ne sıklıkla yağlanmalı?", "her 200 kilometrede", r"\b200 (kilometre|km)"),
    ("Balata ne zaman değişir?", "2 milimetrenin altına", r"\b(2|iki) mi?li?m"),
    ("Işığın pili kaç saat gider?", "9 saat yeter", r"\b(9|dokuz) saat"),
    ("Gövdenin garantisi kaç yıl?", "Gövde beş yıl", r"\b(bes|5) yil"),
]  # fmt: skip

UNANSWERABLE = [
    "Yurt kaç katlı?",
    "Yurt müdürünün adı nedir?",
    "Yurtta spor salonu var mı?",
    "Tek kişilik odanın aylık ücreti ne kadar?",
    "KR-7'nin fiyatı nedir?",
    "Bisikletin kaç vitesi var?",
    "Bisiklet hangi renklerde satılıyor?",
    "Kütüphane pazar günü açık mı?",
    "Zeynep Gerçeksoy'un kitabının teslim tarihi ne zaman?",
    "Aras Kurmaca'nın aldığı kitap hangisi?",  # both names occur, but not as one person
]


def rows(n: int = 40, seed: int = 21) -> list[dict[str, str]]:
    rng = random.Random(seed)
    start = dt.date(2026, 9, 1)
    due = rng.sample(range(30, 150), n)
    out = []
    for i in range(n):
        day = start + dt.timedelta(days=due[i])
        out.append({
            "Üye No": str(400 + i), "Ad": FIRST[i % len(FIRST)], "Soyad": LAST[(i * 3 + i // 16) % len(LAST)],
            "Kitap": rng.choice(BOOKS), "Veriliş": f"{day - dt.timedelta(days=21):%d.%m.%Y}",
            "Teslim Tarihi": f"{day:%d.%m.%Y}", "Durum": rng.choice(["İade edildi", "Okurda", "Gecikti"]),
        })  # fmt: skip
    return out


def files() -> dict[str, bytes]:
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "odunc_listesi.pdf"
        make_pdf(path, rows())
        table = path.read_bytes()
    texts = sorted((Path(__file__).parent / "tuning").glob("*.txt"))
    return {"odunc_listesi.pdf": table, **{p.name: p.read_bytes() for p in texts}}


def questions() -> list[Question]:
    table = rows()
    pairs = [(r["Ad"], r["Soyad"]) for r in table]
    assert len(set(pairs)) == len(pairs) and ("Aras", "Kurmaca") not in pairs
    out = table_questions(
        table,
        ask={
            "Kitap": "aldığı kitap hangisi?",
            "Teslim Tarihi": "teslim tarihi ne zaman?",
            "Durum": "kitabı ne durumda?",
        },
        typed=("Kitap", "hangi kitabi aldi"),
        date=("Teslim Tarihi", "günü kim kitap teslim edecek?"),
    )
    out += [Question("text", text, _pattern(pattern), passage) for text, passage, pattern in TEXT]
    out += [Question("unanswerable", text, lambda reply: False) for text in UNANSWERABLE]
    return out
