"""Questions that need a whole table: dates in a range, and complete lists.

    python -m benchmark.filters

Code answers them, so no model is needed. The questions about the clinic were used while the code
was written. Those about the library were written before it and asked for the first time afterwards.
"""
from __future__ import annotations

import datetime as dt
import json
import re
from collections import Counter
from collections.abc import Callable
from pathlib import Path

from examples.make_example import records
from localrag.documents import load
from localrag.filters import answer
from localrag.text import normalize

from . import tuning_set

HERE = Path(__file__).resolve().parent
Row = dict[str, str]


def day(text: str) -> dt.date:
    return dt.datetime.strptime(text, "%d.%m.%Y").date()


NEXT, LAST_VISIT = (lambda r: day(r["Sonraki Randevu"])), (lambda r: day(r["Son Geliş"]))
DUE, LENT = (lambda r: day(r["Teslim Tarihi"])), (lambda r: day(r["Veriliş"]))

# (question, which rows it is about). None: the question is unclear and must not get an answer from code.
CLINIC: list[tuple[str, Callable[[Row], bool] | None]] = [
    ("Sonraki randevusu 30.11.2026'dan sonra olan kaç hasta var?", lambda r: NEXT(r) > day("30.11.2026")),
    ("Sonraki randevusu 1 Kasım 2026'dan önce olan kaç hasta var?", lambda r: NEXT(r) < day("01.11.2026")),
    ("Son gelişi 01.07.2026 ile 31.07.2026 arasında olan kaç kişi var?",
     lambda r: day("01.07.2026") <= LAST_VISIT(r) <= day("31.07.2026")),
    ("Sonraki randevusu Aralık ayında olan kaç hasta var?", lambda r: NEXT(r).month == 12),
    ("Son gelişi Ağustos 2026'da olan kaç hasta var?", lambda r: LAST_VISIT(r).month == 8),
    ("Baş ağrısı olan hastaları listele", lambda r: r["Şikayet"] == "Baş ağrısı"),
    ("Diz ağrısı olan hastalar kimler?", lambda r: r["Şikayet"] == "Diz ağrısı"),
    ("Ödemesi Bekliyor olan hastaların listesini ver", lambda r: r["Ödeme"] == "Bekliyor"),
    ("Hangi hastaların sonraki randevusu Ocak 2027'de?", lambda r: NEXT(r).month == 1),
    ("Sonraki randevusu 15 Ocak 2027'den itibaren olan hastaları listele", lambda r: NEXT(r) >= day("15.01.2027")),
    ("Şikayeti halsizlik olan ve ödemesi Bekliyor olan kimler var?",
     lambda r: r["Şikayet"] == "Halsizlik" and r["Ödeme"] == "Bekliyor"),
    ("Ödemesi Bekliyor olup sonraki randevusu 1 Aralık 2026'dan sonra olan hastaları göster",
     lambda r: r["Ödeme"] == "Bekliyor" and NEXT(r) > day("01.12.2026")),
    ("Son gelişi 10 Haziran 2026'ya kadar olan hastalar kimler?", lambda r: LAST_VISIT(r) <= day("10.06.2026")),
    ("Tüm hastaları listele", lambda r: True),
    ("30.11.2026'dan sonra kaç hasta var?", None),  # which of the two dates?
    ("Bugün randevusu olan hastaları listele", None),
    ("Başı ağrıyan hastaları listele", None),
    ("Sonraki randevusu Kasımdan sonra olan kaç hasta var?", None),
]  # fmt: skip
LIBRARY: list[tuple[str, Callable[[Row], bool] | None]] = [
    ("Teslim tarihi 01.12.2026'dan önce olan kaç kayıt var?", lambda r: DUE(r) < day("01.12.2026")),
    ("Teslim tarihi 15 Aralık 2026'dan sonra olan kaç kişi var?", lambda r: DUE(r) > day("15.12.2026")),
    ("Teslim tarihi Kasım ayında olan kaç kayıt var?", lambda r: DUE(r).month == 11),
    ("Verilişi 1 Ekim 2026 ile 31 Ekim 2026 arasında olan kaç kayıt var?",
     lambda r: day("01.10.2026") <= LENT(r) <= day("31.10.2026")),
    ("Veriliş tarihi 20.11.2026'dan itibaren olan kayıt sayısı kaç?", lambda r: LENT(r) >= day("20.11.2026")),
    ("Durumu Gecikti olan kişileri listele", lambda r: r["Durum"] == "Gecikti"),
    ("Kitabı geciken kişiler kimler?", None),
    ("Sessiz Vadi kitabını alan kişiler kimler?", lambda r: r["Kitap"] == "Sessiz Vadi"),
    ("Mavi Saat ya da Son Vapur alan kişileri göster", lambda r: r["Kitap"] in ("Mavi Saat", "Son Vapur")),
    ("Durumu Okurda olup teslim tarihi 1 Aralık 2026'dan önce olan kişileri sırala",
     lambda r: r["Durum"] == "Okurda" and DUE(r) < day("01.12.2026")),
    ("Hangi kişilerin teslim tarihi Ocak 2027'de?", lambda r: DUE(r).month == 1),
    ("Cam Şehir kitabı gecikti olan kaç kişi var?", lambda r: r["Kitap"] == "Cam Şehir" and r["Durum"] == "Gecikti"),
    ("Teslim tarihi 10.10.2026 ile 20.10.2026 arasındaki kişilerin listesini çıkar",
     lambda r: day("10.10.2026") <= DUE(r) <= day("20.10.2026")),
    ("Bütün kayıtları listele", lambda r: True),
    ("Verilişi Eylül 2026'da olan kişiler hangileri?", lambda r: LENT(r).month == 9),
    ("Teslim tarihi 5 Kasım'dan sonra olan kaç kişi var?", lambda r: DUE(r) > day("05.11.2026")),
    ("1 Kasım 2026'dan önce kaç kayıt var?", None),
    ("Bu hafta teslim edecek kişileri listele", None),
]  # fmt: skip


def judge(question: str, rows: list[Row], wanted: Callable[[Row], bool] | None, reply: str | None) -> str:
    """"correct" only for exactly the right number, or for all the right names and no other one."""
    if reply is None:
        return "correct" if wanted is None else "declined"
    if wanted is None:
        return "wrong"
    match = [r for r in rows if wanted(r)]
    number = re.search(r"\b(\d+) kayit", normalize(reply))
    if not number or int(number[1]) != len(match):
        return "wrong"
    if "\n" not in reply:
        return "correct"
    named = [r for r in rows if f"{r['Ad']} {r['Soyad']}" in reply]
    return "correct" if named == match else "wrong"


def report() -> dict:
    tables = {
        "clinic": (records(), (HERE.parent / "examples/ornek_randevu_listesi.pdf").read_bytes(), CLINIC),
        "library": (tuning_set.rows(), tuning_set.files()["odunc_listesi.pdf"], LIBRARY),
    }
    out: dict = {}
    for name, (rows, pdf, questions) in tables.items():
        chunks = load(f"{name}.pdf", pdf)
        verdicts = {q: judge(q, rows, wanted, answer(q, chunks)) for q, wanted in questions}
        out[name] = {**Counter(verdicts.values()), "not_correct": [q for q, v in verdicts.items() if v != "correct"]}
    return out


if __name__ == "__main__":
    print(json.dumps(report(), indent=1, ensure_ascii=False))
