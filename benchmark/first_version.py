"""The first version of this project, kept as the baseline of the benchmark.

Only the Streamlit calls and the database are removed. Known problems are left in.
"""
from __future__ import annotations

import io
import re
from collections import Counter

import numpy as np
import pdfplumber

from localrag.text import is_looping

NOT_FOUND = "YETERLI_BILGI_YOK"
PROMPT = """Sen bir asistansın. Sadece aşağıdaki Metin parçalarına göre Soruyu Türkçe cevapla.

Metinde AÇIKÇA belirtilen bir bilgiyi kullanarak soruyu cevaplaman yeterlidir, bu "uydurmak"
sayılmaz — sorunun kelimeleriyle metindeki kelimeler birebir aynı olmasa bile, metinde o soruyu
açıkça cevaplayan bir bilgi (bir alan/sütun değeri) varsa onu kullan.
"Uydurma" demek, metinde hiç yer almayan bir bilgiyi (tarih, sayı, teşhis, ilaç, şikayet vb.)
icat etmen demektir; metinde zaten yazan bir bilgiyi soruya uyarlaman değil.

Metin parçaları birden fazla kişiye/kayda ait olabilir. Soru belirli bir isme veya kayda özgüyse,
SADECE o kişiye/kayda ait metin parçasındaki bilgiyi kullan; başka kişilere ait bilgileri
KESİNLİKLE karıştırma veya oraya ait olmayan bir bilgiyi cevaba taşıma.
Mümkünse hangi kaynaktan aldığını belirt.
Yorum yapma, sadece cevabı ver.

Eğer metin parçalarının HİÇBİRİNDE soruyla ilgili hiçbir bilgi yoksa, başka HİÇBİR ŞEY yazmadan
sadece şunu yaz: {marker}

Metin parçaları:
{context}

Soru: {question}

Cevap:"""


def turkish_lower(text):
    return text.translate(str.maketrans("İIĞÜŞÖÇ", "iığüşöç")).lower()


def _best_table(page):
    for settings in (
        {"vertical_strategy": "lines", "horizontal_strategy": "lines"},
        {"vertical_strategy": "text", "horizontal_strategy": "text"},
    ):
        for table in page.extract_tables(settings):
            rows = [r for r in table if any((c or "").strip() for c in r)]
            if len(rows) < 2:
                continue
            counts = Counter(sum(1 for c in r if (c or "").strip()) for r in rows)
            mode, times = counts.most_common(1)[0]
            if mode < 2 or times < 2:
                continue
            first = next(i for i, r in enumerate(rows) if sum(1 for c in r if (c or "").strip()) == mode)
            header = []
            for col in range(len(rows[0])):
                parts = [(r[col] or "").replace("\n", " ").strip() for r in rows[: first + 1]]
                header.append(" ".join(p for p in parts if p).strip())
            if rows[first + 1 :]:
                return header, rows[first + 1 :]
    return None


def chunk_text(text, chunk_size=800, overlap_sentences=2):
    chunks, current, length = [], [], 0
    for paragraph in re.split(r"\n\s*\n", text):
        for sentence in re.split(r"(?<=[.!?])\s+", paragraph.strip()):
            sentence = sentence.strip()
            if not sentence:
                continue
            if len(sentence) > chunk_size:
                if current:
                    chunks.append(" ".join(current))
                    current, length = [], 0
                chunks += [sentence[i : i + chunk_size] for i in range(0, len(sentence), chunk_size)]
                continue
            if length + len(sentence) <= chunk_size:
                current.append(sentence)
                length += len(sentence) + 1
            else:
                if current:
                    chunks.append(" ".join(current))
                current = current[-overlap_sentences:] + [sentence]  # with 0 this keeps everything
                length = sum(len(x) + 1 for x in current)
    if current:
        chunks.append(" ".join(current))
    return chunks


def pdf_chunks(data):
    chunks = []
    with pdfplumber.open(io.BytesIO(data)) as pdf:
        for page in pdf.pages:
            table = _best_table(page)
            if table:
                header, rows = table
                texts = []
                for row in rows:
                    cells = [(c or "").replace("\n", " ").strip() for c in row]
                    if sum(1 for c in cells if c) <= 1:
                        continue
                    labelled = ", ".join(f"{h}: {v}" for h, v in zip(header, cells) if h and v)
                    if labelled:
                        chunks.append(f"Kayıt — {labelled}")
                        texts.append(labelled)
                if texts:
                    numbered = "\n".join(f"{i + 1}. {t}" for i, t in enumerate(texts))
                    whole = f"Tablo (tüm satırlar bir arada):\n{numbered}"
                    chunks += [whole] if len(whole) <= 6000 else chunk_text(whole, 1500, 0)
            text = page.extract_text() or ""
            if text.strip():
                chunks += chunk_text(text)
    return chunks


def search(question, chunks, cosines, k=3, keyword_boost=0.15):
    """Indices of the best chunks."""
    words = {w for w in re.findall(r"\w+", turkish_lower(question)) if len(w) > 2}
    scores = [
        cosine + keyword_boost * len(words & set(re.findall(r"\w+", turkish_lower(chunk))))
        for chunk, cosine in zip(chunks, cosines)
    ]
    return [int(i) for i in np.argsort([-s for s in scores], kind="stable")[:k]]


def answer(question, chunks, sources, cosines, chat):
    """Returns (reply, declined). `declined` means that the reply does not claim to be an answer."""
    if any(w in turkish_lower(question) for w in ("kaç tane", "kaç hasta", "toplam kaç", "kaç kayıt", "kaç kişi")):
        return (
            f"Toplam {len(chunks)} kayıt/parça bulunuyor. "
            "(Not: bu, hasta sayısı değil kayıt/chunk sayısıdır.)", True
        )  # fmt: skip
    best = search(question, chunks, cosines)
    if cosines[best[0]] < 0.20:
        return "Buna dair bir bilgi bulamadım.", True
    context = "\n\n---\n\n".join(f"[Kaynak: {sources[i]}]\n{chunks[i]}" for i in best)
    reply = chat([{"role": "user", "content": PROMPT.format(marker=NOT_FOUND, context=context, question=question)}])
    if not reply or NOT_FOUND in reply:
        return "Buna dair bir bilgi bulamadım.", True
    if is_looping(reply):
        return "Model bir tekrar döngüsüne girdi, net bir cevap üretemedi.", True
    return reply, False
