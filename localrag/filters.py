"""Answer "how many" and "list all" in code. A language model only sees a few rows, never the whole table."""
from __future__ import annotations

import datetime as dt
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from .counting import NEGATION, _contains, count, is_count_question
from .documents import Chunk
from .text import MONTHS, normalize, tokens

_NOUN = r"(?:hasta|kisi|kayit|kayd|satir|uye|ogrenci|musteri|calisan)"
_LIST = re.compile(
    rf"\b(?:listele|sirala|goster|liste(?:si|sini)\b)\w*|\bhangi {_NOUN}\w*l[ae]r|\bkimler(?:dir|i)?\b|\bhangiler"
    rf"|\b(?:tum|butun) {_NOUN}\w*"
)
_ABOUT_ROWS = re.compile(rf"\b{_NOUN}\w*l[ae]r|\bkimler")

_DAY = r"(\d\d\.\d\d(?:\.\d{4})?)"
_AFTER_DAY = r"(?:['’]?[a-z]+)?(?: (?:tarih|gun)\w*)?"
_BETWEEN = re.compile(rf"{_DAY}{_AFTER_DAY} (?:ile|ve) {_DAY}{_AFTER_DAY} aras\w*")
_FROM_TO = re.compile(rf"{_DAY}['’]?[dt][ae]n {_DAY}['’]?\w* kadar\b")
_ONE_SIDE = re.compile(rf"{_DAY}{_AFTER_DAY} (sonra|once|itibaren|beri|kadar)\b")
_MONTH = re.compile(rf"\b({'|'.join(MONTHS)})(?: (\d{{4}}))?(?:['’]?[dt][ae](?:ki)?\b| ay\w*(?: (?:ici|bas|son)\w*)?)")
_OPERATORS = {
    "sonra": ("tarihinden sonra", lambda a, b: a > b),
    "once": ("tarihinden önce", lambda a, b: a < b),
    "itibaren": ("tarihinden itibaren", lambda a, b: a >= b),
    "beri": ("tarihinden itibaren", lambda a, b: a >= b),
    "kadar": ("tarihine kadar", lambda a, b: a <= b),
}
# If one of these is left over, the question asks for something that this module does not understand.
_UNCLEAR = re.compile(
    r"\b(?:sonra|once|kadar|aras\w*|itibaren|beri|bugun\w*|yarin\w*|dun|dunku|hafta\w*|bu ay|gelecek|gecen|son \d+"
    r"|en (?:az|cok|fazla|son|yakin|erken|gec)|daha)\b"
)
# Words that ask for a list or name the rows, but say nothing about which rows are wanted.
_FILLER = frozenset(
    "listele listeler misin sirala siralar goster gosterir listesi listesini ver verir cikar tum tumu tumunu butun "
    "hepsi hepsini kimler kimlerdir hangileri hangi olan olanlar olanlari olup alan bana lutfen ve ya isim isimleri "
    "adlari sayisi tane toplam su an tabloda listede belgede belgelerde kayitli".split()
)
_HARDEN = str.maketrans("bdg", "ptk")
MAX_LINES = 100
NAMES = "Ocak Şubat Mart Nisan Mayıs Haziran Temmuz Ağustos Eylül Ekim Kasım Aralık".split()


@dataclass
class Condition:
    column: str
    label: str
    test: Callable[[str], bool]


def is_list_question(question: str) -> bool:
    asked = normalize(question)
    return bool(_LIST.search(asked) and _ABOUT_ROWS.search(asked))


def _date(text: str) -> dt.date | None:
    match = re.fullmatch(r"(\d\d)\.(\d\d)\.(\d{4})", normalize(text.strip()))
    try:
        return dt.date(int(match[3]), int(match[2]), int(match[1])) if match else None
    except ValueError:
        return None


def _stems(text: str) -> set[str]:
    """Five-letter stems. The last consonant is hardened, because "kitap" becomes "kitabı"."""
    return {t[:-2] + t[-2].translate(_HARDEN) for t in tokens(text) if t.endswith("*")}


def _date_column(asked: str, rows: Sequence[dict[str, str]]) -> str | None:
    """The date column that the question names, or the only one there is."""
    columns = [c for c in rows[0] if all(_date(r.get(c, "")) for r in rows)]
    if len(columns) == 1:
        return columns[0]
    stems = _stems(re.sub(r"\bsonra\b", " ", asked))
    # "Veriliş tarihi" names the column "Veriliş", not the column "Teslim Tarihi".
    specific = {c: _stems(c) - _stems("tarihi") or _stems(c) for c in columns}
    common = set.intersection(*specific.values()) if columns else set()
    named = [c for c in columns if stems & (specific[c] - common)]
    return named[0] if len(named) == 1 else None


def _date_conditions(asked: str, rows: Sequence[dict[str, str]]) -> tuple[list[Condition], str] | None:
    """The date ranges of the question and the question without them. None if a range is unclear."""
    column = _date_column(asked, rows)
    known = sorted(_date(r[column]) for r in rows) if column else []

    def full(text: str) -> dt.date | None:
        if date := _date(text):
            return date
        # "5 Kasım" without a year is clear if it falls into the period of the column exactly once.
        years = range(known[0].year, known[-1].year + 1) if known else ()
        fitting = [d for y in years if (d := _date(f"{text}.{y}")) and known[0] <= d <= known[-1]]
        return fitting[0] if len(fitting) == 1 else None

    found: list[Condition] = []
    for pattern in (_BETWEEN, _FROM_TO):
        for m in pattern.finditer(asked):
            low, high = full(m[1]), full(m[2])
            if column is None or low is None or high is None:
                return None
            label = f"{column} {low:%d.%m.%Y} ile {high:%d.%m.%Y} arasında"
            found.append(Condition(column, label, lambda v, a=low, b=high: a <= _date(v) <= b))
        asked = pattern.sub(" ", asked)
    for m in _ONE_SIDE.finditer(asked):
        limit = full(m[1])
        if column is None or limit is None:
            return None
        words, holds = _OPERATORS[m[2]]
        label = f"{column} {limit:%d.%m.%Y} {words}"
        found.append(Condition(column, label, lambda v, a=limit, f=holds: f(_date(v), a)))
    asked = _ONE_SIDE.sub(" ", asked)
    for m in _MONTH.finditer(asked):
        if column is None:
            return None
        month, year = MONTHS.index(m[1]) + 1, m[2] and int(m[2])
        label = f"{column} {NAMES[month - 1]}" + (f" {year}" if year else " ayında")
        wanted = {d for r in rows if (d := _date(r[column])).month == month and year in (None, d.year)}
        found.append(Condition(column, label, lambda v, days=frozenset(wanted): _date(v) in days))
    return found, _MONTH.sub(" ", asked)


def _value_conditions(asked: str, rows: Sequence[dict[str, str]]) -> list[Condition]:
    """Table values that the question repeats. Two values of one column mean "or"."""
    out = []
    for column in rows[0]:
        values = {r.get(column, "") for r in rows}
        found = [v for v in values if v and not v.isdigit() and _contains(normalize(v), asked)]
        longest = sorted(v for v in found if not any(v != u and _contains(normalize(v), normalize(u)) for u in found))
        if longest:
            label = f"{column} " + " ya da ".join(f'"{v}"' for v in longest)
            out.append(Condition(column, label, lambda v, wanted=frozenset(longest): v in wanted))
    return out


def _unexplained(asked: str, conditions: list[Condition]) -> set[str]:
    """Words of the question that neither name a column nor belong to a value or to the question itself."""
    known = {s for c in conditions for s in _stems(c.column) | _stems(c.label)}
    known_words = {w for c in conditions for w in tokens(c.column) + tokens(c.label)}
    words = {t for t in tokens(asked) if not t.endswith("*") and not t.isdigit()}
    return {
        w for w in words - _FILLER - known_words
        if not re.match(_NOUN, w) and not _stems(w) & known and w not in ("tarih", "tarihi", "gunu", "ay", "ayi")
    }  # fmt: skip


def _names(rows: Sequence[dict[str, str]]) -> list[str]:
    """The columns that say who or what a row is: text that is neither a number nor a date."""
    text = [c for c in rows[0] if not any(r.get(c, "").isdigit() or _date(r.get(c, "")) for r in rows)]
    return [c for c in text if re.match(r"(?:ad|isim|soyad|unvan|baslik|urun)", normalize(c))] or text[:1]


def _sentence(conditions: list[Condition], matching: int, total: int) -> str:
    what = ", ".join(c.label for c in conditions)
    return f"{what}: {matching} kayıt. Toplam {total} kayıt." if conditions else f"Toplam {total} kayıt."


def _listing(rows: Sequence[dict[str, str]], matching: list[dict[str, str]], conditions: list[Condition]) -> str:
    dates = [c.column for c in conditions if all(_date(r.get(c.column, "")) for r in rows)]
    if dates:
        matching = sorted(matching, key=lambda r: _date(r[dates[0]]))
    names, shown = _names(rows), []
    # A column with one possible value is in the heading already.
    details = [c.column for c in conditions if len({r[c.column] for r in matching}) > 1]
    for row in matching[:MAX_LINES]:
        extra = ", ".join(row[c] for c in dict.fromkeys(details))
        shown.append("- " + " ".join(row[c] for c in names) + (f" ({extra})" if extra else ""))
    if len(matching) > MAX_LINES:
        shown.append(f"- … ve {len(matching) - MAX_LINES} kayıt daha")
    return "\n".join([_sentence(conditions, len(matching), len(rows)), "", *shown])


def answer(question: str, chunks: Sequence[Chunk]) -> str | None:
    """An exact number or a complete list, or None if code cannot answer this reliably."""
    listing = is_list_question(question)
    if not listing and not is_count_question(question):
        return None
    rows = [c.fields for c in chunks if c.kind == "row"]
    if not rows:
        return None
    asked = normalize(question)
    dates = _date_conditions(asked, rows) if len({tuple(r) for r in rows}) == 1 else ([], asked)
    if dates is None:
        return None
    ranges, rest = dates
    if _UNCLEAR.search(rest):
        return None
    if not listing and not ranges:
        return count(question, chunks)
    if NEGATION.search(rest) or len({tuple(r) for r in rows}) > 1:
        return None  # "not" in a list, or several tables with different columns
    conditions = ranges + _value_conditions(rest, rows)
    if _unexplained(rest, conditions):
        return None
    matching = [r for r in rows if all(c.test(r[c.column]) for c in conditions)]
    return _listing(rows, matching, conditions) if listing else _sentence(conditions, len(matching), len(rows))
