"""Ingest documents and answer questions about them."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from .counting import count, is_count_question
from .documents import Chunk, load
from .retrieval import Hit, Index
from .store import Store
from .text import is_looping

NOT_FOUND = "YETERLI_BILGI_YOK"
MIN_COSINE = 0.20
NOTHING = "Belgelerde buna dair bir bilgi bulamadım."

PROMPT = """Sen bir asistansın. Sadece aşağıdaki Metin parçalarına göre Soruyu Türkçe cevapla.

Metinde AÇIKÇA belirtilen bir bilgiyi kullanarak soruyu cevaplaman yeterlidir, bu "uydurmak"
sayılmaz — sorunun kelimeleriyle metindeki kelimeler birebir aynı olmasa bile, metinde o soruyu
açıkça cevaplayan bir bilgi (bir alan/sütun değeri) varsa onu kullan.
"Uydurma" demek, metinde hiç yer almayan bir bilgiyi (tarih, sayı, isim vb.) icat etmen demektir.

Metin parçaları birden fazla kişiye/kayda ait olabilir. Soru belirli bir isme veya kayda özgüyse,
SADECE o kişiye/kayda ait metin parçasındaki bilgiyi kullan; başka kayıtlara ait bilgileri
KESİNLİKLE karıştırma.
Yorum yapma, sadece cevabı ver.

Eğer metin parçalarının HİÇBİRİNDE soruyla ilgili hiçbir bilgi yoksa, başka HİÇBİR ŞEY yazmadan
sadece şunu yaz: {marker}

Metin parçaları:
{context}

Soru: {question}

Cevap:"""


def messages(question: str, hits: list[Hit]) -> list[dict[str, str]]:
    context = "\n\n---\n\n".join(f"[Kaynak: {h.chunk.source}]\n{h.chunk.content}" for h in hits)
    return [{"role": "user", "content": PROMPT.format(marker=NOT_FOUND, context=context, question=question)}]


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
        counting = is_count_question(question)
        if counting:
            if counted := count(question, chunks):
                return Answer(counted, "computed")
            if columns := dict.fromkeys(name for c in chunks for name in c.fields):
                nothing = ("Bunu kesin sayamadım. Tablodaki bir değeri aynen yazarsan sayabilirim. "
                           f"Sütunlar: {', '.join(columns)}.")  # fmt: skip

        # On a count question the model must not see table rows: it would count the three
        # rows in front of it and present that as the total.
        hits = self.index.search(question, self.model.embed([question])[0], rows=not counting)
        # Neither a shared word nor a similar meaning: do not even ask the model.
        if all(h.keyword == 0 and h.cosine < MIN_COSINE for h in hits):
            return Answer(nothing, "none", hits)

        reply = self.model.chat(messages(question, hits))
        if not reply or NOT_FOUND in reply:
            return Answer(nothing, "none", hits)
        if is_looping(reply):
            return Answer("Model kendini tekrar etti, güvenilir bir cevap çıkmadı. Soruyu daha kısa sor.", "none", hits)
        return Answer(reply, "model", hits)
