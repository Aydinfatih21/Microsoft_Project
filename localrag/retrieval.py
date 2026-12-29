"""Hybrid search: BM25 for names, dates and numbers, embeddings for meaning."""
from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .documents import Chunk
from .text import tokens

K1, B = 1.2, 0.75
KEYWORD_WEIGHT = 0.5


@dataclass
class Hit:
    chunk: Chunk
    score: float
    keyword: float  # BM25, 0 if no word matches
    cosine: float
    terms: frozenset[str] = frozenset()  # the search terms of the question that occur in the chunk


class Index:
    def __init__(self, chunks: Sequence[Chunk], vectors: np.ndarray | None = None):
        self.chunks, self.vectors = list(chunks), vectors
        self._terms = [Counter(tokens(c.content)) for c in self.chunks]
        self._lengths = [sum(t.values()) for t in self._terms]
        self._mean_length = sum(self._lengths) / len(self._lengths) if self._lengths else 1.0
        n = len(self.chunks)
        frequency = Counter(term for terms in self._terms for term in terms)
        self._idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in frequency.items()}

    def _bm25(self, query: set[str], i: int) -> float:
        norm = K1 * (1 - B + B * self._lengths[i] / self._mean_length)
        terms = self._terms[i]
        return sum(self._idf[t] * terms[t] * (K1 + 1) / (terms[t] + norm) for t in query if t in terms)

    def search(
        self,
        question: str,
        vector: np.ndarray | None = None,
        k: int = 3,
        keyword_weight: float = KEYWORD_WEIGHT,
        rows: bool = True,
    ) -> list[Hit]:
        """Best `k` chunks. Without a query vector only the words count. `rows=False` leaves out table rows."""
        query = set(tokens(question))
        keyword = np.array([self._bm25(query, i) for i in range(len(self.chunks))])
        cosine = np.zeros(len(self.chunks))
        if vector is not None and len(self.chunks):
            norms = np.linalg.norm(self.vectors, axis=1) * np.linalg.norm(vector)
            cosine = self.vectors @ vector / np.where(norms == 0, 1, norms)
        best = keyword.max(initial=0)
        scaled = keyword / best if best > 0 else keyword
        score = keyword_weight * scaled + (1 - keyword_weight) * cosine
        order = [i for i in np.argsort(-score, kind="stable") if rows or self.chunks[i].kind != "row"][:k]
        return [
            Hit(
                self.chunks[i],
                float(score[i]),
                float(keyword[i]),
                float(cosine[i]),
                frozenset(query & self._terms[i].keys()),
            )
            for i in order
        ]


def drop_weaker_rows(hits: list[Hit]) -> list[Hit]:
    """A row that contains only some of the words that another row contains is about someone else.

    "Defne Kurgu" finds the row of Defne Kurgu, but also every other Defne and every other Kurgu.
    """
    rows = [h for h in hits if h.chunk.kind == "row"]
    return [h for h in hits if h.chunk.kind != "row" or not any(h.terms < other.terms for other in rows)]
