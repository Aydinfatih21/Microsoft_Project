"""Compare prompts on the tuning set, which shares no document with the benchmark.

    python -m benchmark.tuning qwen2.5:1.5b result.json               # needs a model server
    python -m benchmark.tuning qwen2.5:1.5b result.json --prompt original
    python -m benchmark.tuning --merge result1.json result2.json
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

from localrag.assistant import MIN_COSINE, NOT_FOUND, SYSTEM, passage, with_numeric_date
from localrag.config import Settings
from localrag.documents import load
from localrag.llm import LocalModel
from localrag.retrieval import Hit, Index, drop_weaker_rows
from localrag.text import is_looping, normalize

from .questions import judge
from .tuning_set import files, questions

RESULTS = Path(__file__).parent / "results_tuning.json"
SENTENCE = "Belgelerde yok."
ORIGINAL = """Sen bir asistansın. Sadece aşağıdaki Metin parçalarına göre Soruyu Türkçe cevapla.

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


def as_line(hit: Hit) -> str:
    return f"[Kaynak: {hit.chunk.source}]\n{hit.chunk.content}"


def original(context: str, question: str) -> list[dict[str, str]]:
    return [{"role": "user", "content": ORIGINAL.format(marker=NOT_FOUND, context=context, question=question)}]


def short(marker: str):
    def build(context: str, question: str) -> list[dict[str, str]]:
        return [
            {"role": "system", "content": SYSTEM.replace(NOT_FOUND, marker)},
            {"role": "user", "content": f"Parçalar:\n\n{context}\n\nSoru: {with_numeric_date(question)}"},
        ]

    return build


PROMPTS = {"original": original, "short, code word": short(NOT_FOUND), "short, sentence": short(SENTENCE)}
CONTEXTS = {
    "all rows": (lambda hits: hits, as_line),
    "matching rows": (drop_weaker_rows, as_line),
    "matching rows as lists": (drop_weaker_rows, passage),
}


def declined(reply: str) -> bool:
    return not reply or NOT_FOUND in reply or "belgelerde yok" in normalize(reply) or is_looping(reply)


def run(chat_model: str, only: str | None) -> dict:
    settings = replace(Settings(), chat_model=chat_model)
    model = LocalModel(settings)
    chunks = [c for name, data in files().items() for c in load(name, data)]
    index = Index(chunks, model.embed([c.content for c in chunks]))
    asked = [(q, index.search(q.text, v)) for q, v in zip(questions(), model.embed([q.text for q in questions()]))]
    results = {}
    for prompt_name, prompt in PROMPTS.items():
        if only and prompt_name != only:
            continue
        for context_name, (select, render) in CONTEXTS.items():
            counts: dict[str, Counter[str]] = {}
            replies = []
            for q, hits in asked:
                if all(h.keyword == 0 and h.cosine < MIN_COSINE for h in hits):
                    reply = ""
                else:
                    reply = model.chat(prompt("\n\n---\n\n".join(map(render, select(hits))), q.text))
                verdict = judge(q, reply, declined(reply))
                counts.setdefault(q.group, Counter())[verdict] += 1
                replies.append({"group": q.group, "question": q.text, "reply": reply, "verdict": verdict})
            counts["all"] = sum(counts.values(), Counter())
            summary = {g: {v: c[v] for v in ("correct", "declined", "wrong")} for g, c in counts.items()}
            results[f"{prompt_name} | {context_name}"] = {**summary, "replies": replies}
            print(chat_model, prompt_name, context_name, json.dumps(summary), flush=True)
    return {chat_model: results}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--merge", action="store_true", help="join the given files into results_tuning.json")
    parser.add_argument("--prompt", choices=PROMPTS, help="measure only this prompt")
    parser.add_argument("arguments", nargs="+")
    args = parser.parse_args()
    if args.merge:
        merged: dict[str, dict] = {}
        for path in sorted(args.arguments):
            for chat_model, results in json.loads(Path(path).read_text(encoding="utf-8")).items():
                merged.setdefault(chat_model, {}).update(results)
        RESULTS.write_text(json.dumps(merged, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    else:
        chat_model, target = args.arguments
        results = run(chat_model, args.prompt)
        Path(target).write_text(json.dumps(results, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
