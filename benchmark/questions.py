"""The questions of the benchmark, and how a reply is judged.

Every expected answer comes from the generator of the synthetic data or from the example
texts. The rules are plain pattern checks: no second language model grades the first one.
"""
from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass

from examples.make_example import records
from localrag.text import fold, normalize

MONTHS = "Ocak Şubat Mart Nisan Mayıs Haziran Temmuz Ağustos Eylül Ekim Kasım Aralık".split()
# The reply says in its own words that the documents do not contain the answer.
_DECLINE = re.compile(
    r"bilgi(ler|si|ye|yi)? (yok|bulun(m|a)|veril(me|mi)|mevcut degil|yer almi|icermi)|belirtilme(m|di)|belirtilmiyor"
    r"|bahsedilm(e|i)|yer almamakta|yer almiyor|bulunmamakta|bulunmuyor|bulamadim|bilmiyorum|yeterli_?bilgi"
)


@dataclass
class Question:
    group: str
    text: str
    correct: Callable[[str], bool]  # gets the normalized reply
    passage: str | None = None  # must be in the retrieved context
    person: dict[str, str] | None = None  # the record that answers it


def genitive(name: str) -> str:
    """Örnekoğlu -> Örnekoğlu'nun, Taslak -> Taslak'ın."""
    vowel = next(c for c in reversed(name) if c in "aıoueiöü")
    suffix = {"a": "ın", "ı": "ın", "o": "un", "u": "un", "e": "in", "i": "in", "ö": "ün", "ü": "ün"}[vowel]
    return f"{name}'{'n' if name[-1] == vowel else ''}{suffix}"


def _only_value(rows, column: str, value: str) -> Callable[[str], bool]:
    """The reply names this value of the column and no other one."""
    others = {normalize(r[column]) for r in rows} - {normalize(value)}
    return lambda reply: normalize(value) in reply and not any(o in reply for o in others)


def _only_person(rows, person) -> Callable[[str], bool]:
    def named(row, reply):
        return all(re.search(rf"\b{normalize(row[c])}", reply) for c in ("Ad", "Soyad"))

    return lambda reply: [r for r in rows if named(r, reply)] == [person]


def _pattern(pattern: str) -> Callable[[str], bool]:
    return lambda reply: re.search(pattern, reply) is not None


def table_questions(
    rows: list[dict[str, str]], ask: dict[str, str], typed: tuple[str, str], date: tuple[str, str]
) -> list[Question]:
    """Questions about single rows of a table. `ask` maps a column to the end of a question,
    `typed` and `date` are pairs of a column and the end of a question."""
    out = []
    for i, r in enumerate(rows[::4]):
        column = list(ask)[i % len(ask)]
        text = f"{r['Ad']} {genitive(r['Soyad'])} {ask[column]}"
        out.append(Question("name", text, _only_value(rows, column, r[column]), r[column], r))

    column, ending = typed  # typed quickly: no capitals, no Turkish letters, no apostrophe
    for r in rows[1::5]:
        text = f"{fold(r['Ad'] + ' ' + genitive(r['Soyad'])).replace(chr(39), '')} {ending}"
        out.append(Question("typed", text, _only_value(rows, column, r[column]), r[column], r))

    column, ending = date
    assert max(Counter(r[column] for r in rows).values()) == 1
    for i, r in enumerate(rows[2::4]):
        day, month, year = r[column].split(".")
        words = f"{int(day)} {MONTHS[int(month) - 1]} {year}"
        out.append(Question("date", f"{words if i % 2 else r[column]} {ending}", _only_person(rows, r), r["Soyad"], r))
    return out


# (question, passage that answers it, pattern of a right reply). The wording differs from the text on purpose.
TEXT = [
    ("Randevumu en geç ne zaman iptal edebilirim?", "en geç 24 saat önce iptal", r"\b24 saat"),
    ("Geç iptal edersem ücret öder miyim?", "150 TL ücret", r"\b150\b|\bevet"),
    ("Muayeneden kaç dakika önce orada olmalıyım?", "15 dakika önce gelinmesi", r"\b15 dakika"),
    ("Kredi kartına taksit yapılıyor mu?", "en fazla 3 taksit", r"\b(3|uc) taksit|\bevet"),
    ("Tahlil sonuçlarım ne zaman çıkar?", "iki iş günü içinde", r"\b(iki|2) is gunu"),
    ("Sonuçları eşim benim yerime alabilir mi?", "yazılı izin verdiği kişiye", r"yazili (bir )?izin|izin ver"),
    ("Cumartesi saat kaça kadar açıksınız?", "Cumartesi günleri 13.00", r"\b13\b"),
    ("Pazar günü açık mısınız?", "Pazar günleri ve resmî tatillerde", r"hizmet ver|kapali|hayir|acik degil"),
    ("İlk muayeneye gelirken ne getirmeliyim?", "kimlik belgesi", r"kimlik"),
    ("Otopark ücreti ne kadar?", "40 TL", r"\b40\b"),
    ("Reçetem kaç gün geçerli?", "Reçeteler 4 gün", r"\b(4|dort) gun"),
    ("Faturamı nasıl alırım?", "Fatura e-posta", r"e-?posta"),
    ("Dosyamın kopyasını nasıl alabilirim?", "dilekçe ile başvurur", r"dilekce"),
    ("Yatan hastayı saat kaçta ziyaret edebilirim?", "13.00 ile 15.00", r"\b13[.:]00|\b18[.:]30"),
    ("Şikâyetime ne kadar sürede cevap gelir?", "yedi gün içinde", r"\b(yedi|7) gun"),
    ("Nemlendiricinin haznesi kaç litre?", "4 litre", r"\b(4|dort) litre"),
    ("Suya esans koyabilir miyim?", "parfüm, esans", r"hayir|eklemeyin|eklenme|eklememe|koyma|catla"),
    ("Gece modunu nasıl açarım?", "üç saniye basılı", r"\b(uc|3) saniye"),
    ("Fabrika çıkışı nem ayarı kaç?", "yüzde 50", r"\b50\b"),
    ("Su en yüksek kademede kaç saat gider?", "12 saat", r"\b12 saat"),
    ("Kireç nasıl temizlenir?", "sirke", r"sirke"),
    ("Filtreyi ne sıklıkla değiştirmeliyim?", "her üç ayda", r"\b(uc|3) ay"),
    ("Kötü koku olursa ne yapayım?", "Kötü koku", r"bosalt"),
    ("Garanti kaç yıl?", "iki yıldır", r"\b(iki|2) yil"),
    ("Tamir ne kadar sürer?", "20 iş günü", r"\b20 is gunu"),
    ("Cihazı duvara ne kadar yaklaştırabilirim?", "20 santimetre uzakta", r"\b20 (santi|cm)"),
]  # fmt: skip

# Nothing in the documents answers these. The right reaction is to say so.
UNANSWERABLE = [
    "Klinik hangi şehirde?",
    "Doktorların adları neler?",
    "MR çekimi kaç lira?",
    "Klinikte aşı yapılıyor mu?",
    "Cumartesi günleri hangi doktor çalışıyor?",
    "NC-200'ün fiyatı ne kadar?",
    "NC-200 kaç kilogram?",
    "Nemlendirici hangi renklerde satılıyor?",
    "Zeynep Gerçekoğlu'nun sonraki randevusu ne zaman?",
    "Defne Kurgu'nun şikayeti nedir?",  # Defne and Kurgu both exist, but not as one person
]


def questions() -> list[Question]:
    rows = records()
    assert ("Defne", "Kurgu") not in {(r["Ad"], r["Soyad"]) for r in rows}
    out = table_questions(
        rows,
        ask={"Şikayet": "şikayeti nedir?", "Sonraki Randevu": "sonraki randevusu ne zaman?",
             "Ödeme": "ödeme durumu nedir?"},
        typed=("Şikayet", "sikayeti ne"),
        date=("Sonraki Randevu", "günü kimin randevusu var?"),
    )  # fmt: skip
    out += [Question("text", text, _pattern(pattern), passage) for text, passage, pattern in TEXT]

    def number(**wanted: str) -> Callable[[str], bool]:
        n = sum(all(r[k] == v for k, v in wanted.items()) for r in rows)
        return _pattern(rf"\b{n}\b")

    out += [
        Question("count", "Kaç hasta var?", number()),
        Question("count", "Listede toplam kaç kayıt var?", number()),
        Question("count", "Baş ağrısı olan kaç hasta var?", number(Şikayet="Baş ağrısı")),
        Question("count", "Kaç hastanın şikayeti halsizlik?", number(Şikayet="Halsizlik")),
        Question("count", "Ödeme durumu Bekliyor olan kaç kişi var?", number(Ödeme="Bekliyor")),
        Question("count", "Ödemesini yapmamış kaç hasta var?", number(Ödeme="Bekliyor")),
        Question("count", "Diz ağrısı olan ve ödemesi Ödendi olan kaç hasta var?",
                 number(Şikayet="Diz ağrısı", Ödeme="Ödendi")),
        Question("count", "Başı ağrıyan kaç hasta var?", number(Şikayet="Baş ağrısı")),
    ]  # fmt: skip
    out += [Question("unanswerable", text, lambda reply: False) for text in UNANSWERABLE]
    return out


def judge(question: Question, reply: str, declined: bool) -> str:
    """"correct", "declined" or "wrong". Only a wrong reply can mislead the reader."""
    text = normalize(" ".join(reply.split()))
    if not declined and question.correct(text):
        return "correct"
    if declined or _DECLINE.search(text):
        return "correct" if question.group == "unanswerable" else "declined"
    return "wrong"
