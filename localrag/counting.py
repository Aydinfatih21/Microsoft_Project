"""Answer "how many" in code. A language model only sees a few chunks and cannot count the rest."""
from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence

from .documents import Chunk
from .text import normalize, tokens

_COUNT = re.compile(
    r"\bkac (?:tane |farkli )?(?:hasta|kisi|kayit|kayd|satir)\w*"
    r"|\b(?:hasta|kisi|kayit|satir) sayisi\b"
)
# Words that do not narrow a count down. Any other word means the question is about something else.
_GENERIC = frozenset(
    "hasta hastanin hastalar kisi kisinin kayit kaydin kayitli satir sayisi tane toplam toplamda su an "
    "listede tabloda belgede belgelerde dosyada sistemde bulunuyor mevcut icinde".split()
)
# "30.11.2026'dan sonra kaç hasta": ranges are not implemented, so refuse instead of counting something else.
_RANGE = re.compile(r"\b(?:sonra|once|kadar|arasi|arasinda|itibaren|beri)\b")
_NEGATION = re.compile(r"\b(?:degil|disinda|haric|olmayan)")
MAX_VALUES = 12  # a column with more distinct values is not a category


def is_count_question(question: str) -> bool:
    return bool(_COUNT.search(normalize(question)))


def _contains(phrase: str, text: str) -> bool:
    return re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", text) is not None


def count(question: str, chunks: Sequence[Chunk]) -> str | None:
    """A sentence with exact numbers, or None if code cannot answer this reliably."""
    rows = [c for c in chunks if c.kind == "row"]
    if not rows:
        return None
    asked = normalize(question)
    if _RANGE.search(asked):
        return None
    stems = {t for t in tokens(question) if t.endswith("*")}
    columns: dict[str, Counter[str]] = {}
    for row in rows:
        for name, value in row.fields.items():
            columns.setdefault(name, Counter())[value] += 1
    named = [name for name in columns if stems & set(tokens(name))]

    # 1. The question repeats a table value: filter by it.
    wanted: dict[str, set[str]] = {}
    for name, values in columns.items():
        found = [v for v in values if not v.isdigit() and _contains(normalize(v), asked)]
        # "şiddetli baş ağrısı" also contains "baş ağrısı". Keep the longest match.
        longest = {v for v in found if not any(v != u and _contains(normalize(v), normalize(u)) for u in found)}
        if longest:
            wanted[name] = longest
    # The same date can occur in two columns. Use the one that the question names.
    if len(wanted) > 1 and (chosen := {n: v for n, v in wanted.items() if n in named}):
        same = {normalize(v) for values in chosen.values() for v in values}
        wanted = {n: v for n, v in wanted.items() if n in chosen or not {normalize(x) for x in v} & same}
    if wanted:
        values = [normalize(v) for vs in wanted.values() for v in vs]
        if len(values) != len(set(values)):
            parts = [f'{n} sütununda "{v}": {columns[n][v]} kayıt' for n, vs in wanted.items() for v in sorted(vs)]
            return f"Bu değer birden fazla sütunda geçiyor. {', '.join(parts)}."
        matching = sum(all(r.fields.get(n) in v for n, v in wanted.items()) for r in rows)
        what = " ve ".join(
            f"{name} sütununda " + " ya da ".join(f'"{v}"' for v in sorted(values)) for name, values in wanted.items()
        )
        if _NEGATION.search(asked):
            if len(wanted) > 1:
                return None  # unclear which of the conditions is negated
            return f"{what} yazan {matching} kayıt, yazmayan {len(rows) - matching} kayıt var."
        return f"{what} yazan {matching} kayıt var. Toplam {len(rows)} kayıt."

    # 2. The question names a category column: show its full breakdown.
    for name in named:
        if 1 < len(columns[name]) <= MAX_VALUES:
            parts = ", ".join(f"{value}: {n}" for value, n in columns[name].most_common())
            return f"{name} sütununa göre {parts}. Toplam {len(rows)} kayıt var."

    # 3. A plain total, but only if nothing else was asked.
    if {t for t in tokens(question) if not t.endswith("*")} - _GENERIC:
        return None
    return f"Tablolarda toplam {len(rows)} kayıt var."
