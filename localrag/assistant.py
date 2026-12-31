"""Ingest documents and answer questions about them."""
from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field

from .counting import is_count_question
from .documents import Chunk, load
from .filters import answer as answer_from_table
from .filters import is_list_question
from .retrieval import Hit, Index, drop_weaker_rows
from .store import Store
from .text import is_looping, normalize

NOT_FOUND = "YETERLI_BILGI_YOK"
MIN_COSINE = 0.20
NOTHING = "Belgelerde buna dair bir bilgi bulamadım."

SYSTEM = (
    "Sana belgelerden alınmış parçalar ve bir soru verilecek. Soruyu yalnızca bu parçalarda yazan bilgiyle, "
    f"Türkçe ve kısa cevapla. Cevap parçaların hiçbirinde yoksa yalnızca şunu yaz: {NOT_FOUND}"
)


def passage(hit: Hit) -> str:
    """A table row is shown as a list: small models read "column: value" lines better than one long line."""
    chunk = hit.chunk
    if not chunk.fields:
        return f"[Kaynak: {chunk.source}]\n{chunk.content}"
    return f"[Kaynak: {chunk.source}, bir kayıt]\n" + "\n".join(f"- {k}: {v}" for k, v in chunk.fields.items())


def with_numeric_date(question: str) -> str:
    """Tables contain 30.11.2026, people write "30 Kasım 2026". Small models do not always see the link."""
    dates = [d for d in re.findall(r"\d\d\.\d\d\.\d{4}", normalize(question)) if d not in question]
    return f"{question} ({', '.join(dates)})" if dates else question


def messages(question: str, hits: list[Hit]) -> list[dict[str, str]]:
    """This wording was chosen on separate documents, see benchmark/tuning.py."""
    context = "\n\n---\n\n".join(map(passage, hits))
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"Parçalar:\n\n{context}\n\nSoru: {with_numeric_date(question)}"},
    ]


@dataclass
class Answer:
    text: str
    how: str  # "computed", "model" or "none"
    hits: list[Hit] = field(default_factory=list)


class Assistant:
    """`model` needs embed(texts, progress), chat(messages) and settings.embed_model."""

    def __init__(self, store: Store, model):
        self.store, self.model = store, model
        self._index: tuple[int, Index] | None = None

    @property
    def index(self) -> Index:
        if self._index is None or self._index[0] != self.store.version:
            self._index = self.store.version, Index(*self.store.load())
        return self._index[1]

    def _save(self, chunks: list[Chunk], progress=None, replace: str | None = None) -> int:
        # Embedding can fail halfway. The database is touched only after it succeeded.
        vectors = self.model.embed([c.content for c in chunks], progress)
        self.store.add(chunks, vectors, self.model.settings.embed_model, replace)
        return len(chunks)

    def add_file(self, name: str, data: bytes, progress: Callable[[float], None] | None = None) -> int:
        """Add a file, or replace the version stored under the same name. Returns the number of chunks."""
        chunks = load(name, data)
        return self._save(chunks, progress, replace=name) if chunks else 0

    def add_note(self, text: str, source: str = "elle girilen notlar") -> int:
        return self._save([Chunk(" ".join(text.split()), "note", source=source)])

    def ask(self, question: str) -> Answer:
        current = self.model.settings.embed_model
        used = self.store.models()
        if not used:
            return Answer("Henüz belge yok. Önce soldan bir PDF ya da TXT dosyası yükle.", "none")
        if used != {current}:
            return Answer(f"Belgeler başka bir gömme modeliyle işlenmiş. '{current}' ile yeniden yükle.", "none")

        chunks, nothing = self.index.chunks, NOTHING
        counting, listing = is_count_question(question), is_list_question(question)
        if counting or listing:
            if computed := answer_from_table(question, chunks):
                return Answer(computed, "computed")
            if columns := dict.fromkeys(name for c in chunks for name in c.fields):
                failed = "Bunu kesin sayamadım" if counting else "Bu listeyi eksiksiz çıkaramadım"
                nothing = (f"{failed}. Sütunun adını ve tablodaki bir değeri ya da tarihi aynen yazarsan yapabilirim. "
                           f"Sütunlar: {', '.join(columns)}.")  # fmt: skip

        # On these questions the model must not see table rows: it would take the three
        # rows in front of it for the whole table.
        hits = self.index.search(question, self.model.embed([question])[0], rows=not (counting or listing))
        # Neither a shared word nor a similar meaning: do not even ask the model.
        if all(h.keyword == 0 and h.cosine < MIN_COSINE for h in hits):
            return Answer(nothing, "none", hits)

        hits = drop_weaker_rows(hits)
        reply = self.model.chat(messages(question, hits))
        if not reply or NOT_FOUND in reply:
            return Answer(nothing, "none", hits)
        if is_looping(reply):
            return Answer("Model kendini tekrar etti, güvenilir bir cevap çıkmadı. Soruyu daha kısa sor.", "none", hits)
        return Answer(reply, "model", hits)
