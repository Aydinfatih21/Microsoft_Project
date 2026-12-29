"""Turn files into chunks. One table row becomes one self-describing record."""
from __future__ import annotations

import io
from collections import Counter
from dataclasses import dataclass, field
from statistics import median

import pdfplumber

from .text import chunk_text, decode, fold

# For tables without ruling lines.
MIN_COLUMNS = 3
MIN_LINES = 3


class DocumentError(ValueError):
    """The file could not be read. The message can be shown to the user."""


@dataclass
class Chunk:
    content: str
    kind: str = "text"  # "row", "text" or "note"
    fields: dict[str, str] = field(default_factory=dict)  # column -> value, rows only
    source: str = ""


@dataclass
class Table:
    bbox: tuple[float, float, float, float]
    rows: list[list[str]]
    cuts: list[float]  # x positions between columns, empty for ruled tables


def row_chunk(fields: dict[str, str]) -> Chunk:
    return Chunk(" | ".join(f"{k}: {v}" for k, v in fields.items()), "row", fields)


def _has_digit(row: list[str]) -> bool:
    return any(c.isdigit() for cell in row for c in cell)


def split_header(rows: list[list[str]], previous: list[str] | None) -> tuple[list[str], list[list[str]]] | None:
    """Separate column names from data rows. `previous` is the header of the page before."""
    rows = [[" ".join((c or "").split()) for c in r] for r in rows]
    rows = [r for r in rows if any(r)]
    if not rows:
        return None

    if previous and len(previous) == len(rows[0]):
        for i, row in enumerate(rows):
            if [fold(c) for c in row] == [fold(c) for c in previous]:
                return previous, rows[i + 1 :]  # the header is repeated on every page
        if _has_digit(rows[0]):
            return previous, rows  # the table continues without a header

    filled = Counter(sum(map(bool, r)) for r in rows)
    width = max((n for n, count in filled.items() if count >= 2), default=0)
    if width < 2:
        return None
    first = next(i for i, r in enumerate(rows) if sum(map(bool, r)) >= width)
    if _has_digit(rows[first]):
        return None  # data without column names: better kept as plain text

    # A header may wrap over several lines ("Son Geliş" / "Tarihi"). A title above the
    # table has a single cell, so it is not part of the header.
    parts = [r for r in rows[:first] if sum(map(bool, r)) >= 2] + [rows[first]]
    header: list[str] = []
    for column in zip(*parts):
        name = " ".join(filter(None, column))
        # Two columns with the same name must not overwrite each other.
        header.append(f"{name} ({header.count(name) + 1})" if name in header else name)
    return header, rows[first + 1 :]


def _gaps(line: list[dict], left: float, right: float) -> list[tuple[float, float]]:
    """Horizontal intervals of a text line that hold no word."""
    out, x = [], left
    for word in sorted(line, key=lambda w: w["x0"]):
        if word["x0"] > x:
            out.append((x, word["x0"]))
        x = max(x, word["x1"])
    return [*out, (x, right)] if x < right else out


def _intersect(a, b, width: float):
    common = [(max(p[0], q[0]), min(p[1], q[1])) for p in a for q in b]
    return [g for g in common if g[1] - g[0] >= width]


def _lines(page) -> list[list[dict]]:
    """The words of a page, grouped into text lines from top to bottom."""
    lines: list[list[dict]] = []
    for word in sorted(page.extract_words(), key=lambda w: (w["top"], w["x0"])):
        if lines and abs(word["top"] - lines[-1][0]["top"]) <= 3:
            lines[-1].append(word)
        else:
            lines.append([word])
    return lines


def _cells(line: list[dict], cuts: list[float]) -> list[str]:
    cells = [""] * (len(cuts) + 1)
    for word in sorted(line, key=lambda w: w["x0"]):
        column = sum(word["x0"] > cut for cut in cuts)
        cells[column] = f"{cells[column]} {word['text']}".strip()
    return cells


def _row_groups(cells: list[list[str]], tops: list[float]) -> list[list[int]]:
    """Which text lines form one table row? A line without a first cell is part of a wrapped
    cell. It is joined to the closest line, which can also be the one below if cells are
    centred vertically, until every group has a first cell."""
    groups = [[i] for i in range(len(cells))]

    def complete(group: list[int]) -> bool:
        return any(cells[i][0] for i in group)

    while True:
        gaps = [
            (tops[b[0]] - tops[a[-1]], k)
            for k, (a, b) in enumerate(zip(groups, groups[1:]))
            if not (complete(a) and complete(b))
        ]
        if not gaps:
            return groups
        k = min(gaps)[1]
        groups[k : k + 2] = [groups[k] + groups[k + 1]]


def _table(block: list[list[dict]], cuts: list[float]) -> Table:
    cells = [_cells(line, cuts) for line in block]
    rows = [
        [" ".join(filter(None, column)) for column in zip(*(cells[i] for i in group))]
        for group in _row_groups(cells, [line[0]["top"] for line in block])
    ]
    words = [w for line in block for w in line]
    bbox = (min(w["x0"] for w in words), min(w["top"] for w in words),
            max(w["x1"] for w in words), max(w["bottom"] for w in words))  # fmt: skip
    return Table(bbox, rows, cuts)


def continued_table(page, cuts: list[float]) -> Table | None:
    """The last one or two rows of a table can spill onto a new page. They are too few
    to find columns in, so the column borders of the page before are used."""
    block = []
    for line in _lines(page):
        crosses = any(w["x0"] < cut < w["x1"] for w in line for cut in cuts)
        if crosses or sum(map(bool, _cells(line, cuts))) <= len(cuts) / 2:
            break
        block.append(line)
    return _table(block, cuts) if block else None


def aligned_table(page) -> Table | None:
    """Find a table that has no vertical lines, only aligned columns.

    Words are never cut: a column border must be a gap that is empty in every line
    of the table. In running text such gaps do not line up, so prose is left alone.
    """
    lines = _lines(page)
    words = [w for line in lines for w in line]
    if not words:
        return None
    width = 0.7 * median(w["bottom"] - w["top"] for w in words)
    left, right = min(w["x0"] for w in words), max(w["x1"] for w in words)
    best = None
    for start in range(len(lines)):
        common = None
        for end in range(start, len(lines)):
            gaps = _gaps(lines[end], left, right)
            common = gaps if common is None else _intersect(common, gaps, width)
            borders = [g for g in common if g[0] > left and g[1] < right and g[1] - g[0] >= width]
            if len(borders) + 1 < MIN_COLUMNS:
                break
            size = (end - start + 1) * (len(borders) + 1)
            if end - start + 1 >= MIN_LINES and (best is None or size > best[0]):
                best = size, start, end, borders
    if best is None:
        return None

    _, start, end, borders = best
    table = _table(lines[start : end + 1], [(a + b) / 2 for a, b in borders])
    # A page set in columns, like a newspaper, also has gaps that line up. But there most
    # "cells" start in the middle of a sentence, so with a small letter.
    cells = [cell for row in table.rows for cell in row if cell]
    return None if sum(cell[0].islower() for cell in cells) > len(cells) / 2 else table


def pdf_chunks(data: bytes) -> list[Chunk]:
    chunks: list[Chunk] = []
    header: list[str] | None = None
    cuts: list[float] = []
    with pdfplumber.open(io.BytesIO(data)) as pdf:
        for page in pdf.pages:
            ruled = sorted((Table(t.bbox, t.extract(), []) for t in page.find_tables()), key=lambda t: -len(t.rows))
            candidates = [*ruled, aligned_table(page) or (continued_table(page, cuts) if cuts else None)]
            rest = page
            for table in filter(None, candidates):
                found = split_header(table.rows, header)
                if not found or not found[1]:
                    continue
                (header, rows), cuts = found, table.cuts
                for row in rows:
                    fields = {h: v for h, v in zip(header, row) if h and v}
                    if len(fields) >= 2:
                        chunks.append(row_chunk(fields))
                # Text inside the table is already covered by the rows.
                x0, top, x1, bottom = page.bbox
                box = table.bbox
                rest = page.outside_bbox((max(box[0], x0), max(box[1], top), min(box[2], x1), min(box[3], bottom)))
                break
            chunks += [Chunk(c) for c in chunk_text(rest.extract_text() or "")]
    return chunks


def load(name: str, data: bytes) -> list[Chunk]:
    if name.lower().endswith(".pdf"):
        try:
            chunks = pdf_chunks(data)
        except Exception as error:  # pdfminer raises many different types for damaged files
            raise DocumentError(f"'{name}' okunamadı: dosya bozuk ya da parolalı olabilir.") from error
    else:
        chunks = [Chunk(c) for c in chunk_text(decode(data))]
    for chunk in chunks:
        chunk.source = name
    return chunks
