"""Turkish-aware text helpers: folding, dates, search terms, chunking, loop detection."""
from __future__ import annotations

import re

_LOWER = str.maketrans("İI", "iı")
_FOLD = str.maketrans("çğıöşüâîû", "cgiosuaiu")
_MONTHS = "ocak subat mart nisan mayis haziran temmuz agustos eylul ekim kasim aralik".split()
_NAMED_DATE = re.compile(rf"\b(\d{{1,2}}) ({'|'.join(_MONTHS)})\w*(?: (\d{{4}})\b)?")
_ISO_DATE = re.compile(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b")
_NUMERIC_DATE = re.compile(r"\b(\d{1,2})[./-](\d{1,2})[./-](\d{4})\b")
_FULL_DATE = re.compile(r"\d\d\.\d\d\.\d{4}")
# Dates and numbers such as 21.08.2026 or 14:30 stay one token.
_TOKEN = re.compile(r"\d+(?:[.,:/-]\d+)+|\w+")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
STEM = 5

# Question words carry no information about which record is meant. "şu" is missing on
# purpose: without its cedilla it is "su" (water).
STOP = frozenset(
    "ne nedir neydi kim kimin kimler kac hangi hangisi nasil neden nicin icin ve ile bir bu o mi mu "
    "var yok olan olarak da de ki midir mudur bana soyle soyler misin".split()
)


def turkish_lower(text: str) -> str:
    """str.lower() maps I to i. Turkish needs I -> ı and İ -> i."""
    return text.translate(_LOWER).lower()


def fold(text: str) -> str:
    """Lower-case and drop diacritics, so 'Şikâyet' matches 'sikayet'."""
    return turkish_lower(text).translate(_FOLD)


def normalize(text: str) -> str:
    """Fold the text and write every date as dd.mm.yyyy, or dd.mm if the year is missing."""

    def date(day: str, month: int, year: str | None) -> str:
        return f"{int(day):02}.{month:02}" + (f".{year}" if year else "")

    text = _NAMED_DATE.sub(lambda m: date(m[1], _MONTHS.index(m[2]) + 1, m[3]), fold(text))
    text = _ISO_DATE.sub(lambda m: date(m[3], int(m[2]), m[1]), text)
    return _NUMERIC_DATE.sub(lambda m: date(m[1], int(m[2]), m[3]), text)


def tokens(text: str) -> list[str]:
    """Search terms: every word, plus its five-letter prefix as a cheap stem.

    Turkish adds suffixes ('randevusu', 'randevuları'). Cutting words after five
    letters works about as well as a lemmatiser for Turkish retrieval
    (Can et al., JASIST 59(3), 2008).
    """
    out = []
    for word in _TOKEN.findall(normalize(text)):
        if word in STOP:
            continue
        out.append(word)
        if _FULL_DATE.fullmatch(word):
            out.append(word[:5])  # "30 Kasım" should find 30.11.2026
        elif len(word) >= STEM and not word[0].isdigit():
            out.append(word[:STEM] + "*")
    return out


def chunk_text(text: str, size: int = 800, overlap: int = 2) -> list[str]:
    """Split into chunks of at most `size` characters that end at sentence borders.

    The last `overlap` sentences are repeated at the start of the next chunk, as
    long as they fit.
    """
    pieces: list[str] = []
    for paragraph in re.split(r"\n\s*\n", text):
        for sentence in _SENTENCE_END.split(" ".join(paragraph.split())):
            pieces += [sentence[i : i + size] for i in range(0, len(sentence), size)]

    chunks: list[str] = []
    current: list[str] = []
    for piece in filter(None, pieces):
        if current and len(" ".join([*current, piece])) > size:
            chunks.append(" ".join(current))
            # current[-0:] would be the whole list, so zero needs its own case.
            current = current[-overlap:] if overlap else []
            while current and len(" ".join([*current, piece])) > size:
                current.pop(0)
        current.append(piece)
    if current:
        chunks.append(" ".join(current))
    return chunks


def is_looping(text: str, length: int = 40, times: int = 3) -> bool:
    """True if the same passage occurs `times` times: a typical small-model failure."""
    return any(text.count(text[i : i + length]) >= times for i in range(len(text) - length + 1))


def decode(data: bytes) -> str:
    """Older Turkish text files are often Windows-1254, not UTF-8."""
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("cp1254", errors="replace")
