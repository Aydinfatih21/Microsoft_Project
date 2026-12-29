"""Compare prompts on the tuning set, which shares no document with the benchmark.

    python -m benchmark.tuning qwen2.5:1.5b result.json               # needs a model server
    python -m benchmark.tuning qwen2.5:1.5b result.json --prompt original
    python -m benchmark.tuning --merge result1.json result2.json
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from dataclasses import replace
from pathlib import Path

from localrag.assistant import MIN_COSINE, NOT_FOUND, PROMPT
from localrag.config import Settings
from localrag.documents import load
from localrag.llm import LocalModel
from localrag.retrieval import Hit, Index, drop_weaker_rows
from localrag.text import is_looping, normalize

from .questions import judge
from .tuning_set import files, questions

RESULTS = Path(__file__).parent / "results_tuning.json"
SENTENCE = "Belgelerde yok."
SHORT = (
    "Sana belgelerden alınmış parçalar ve bir soru verilecek. Soruyu yalnızca bu parçalarda yazan bilgiyle, "
    "Türkçe ve kısa cevapla. Cevap parçaların hiçbirinde yoksa yalnızca şunu yaz: {marker}"
)


def with_numeric_date(question: str) -> str:
    """Tables contain 30.11.2026, people write "30 Kasım 2026". Small models do not always see the link."""
    dates = [d for d in re.findall(r"\d\d\.\d\d\.\d{4}", normalize(question)) if d not in question]
    return f"{question} ({', '.join(dates)})" if dates else question


def as_line(hit: Hit) -> str:
    return f"[Kaynak: {hit.chunk.source}]\n{hit.chunk.content}"


def as_list(hit: Hit) -> str:
    if not hit.chunk.fields:
        return as_line(hit)
    return f"[Kaynak: {hit.chunk.source}, bir kayıt]\n" + "\n".join(f"- {k}: {v}" for k, v in hit.chunk.fields.items())


def original(context: str, question: str) -> list[dict[str, str]]:
    return [{"role": "user", "content": PROMPT.format(marker=NOT_FOUND, context=context, question=question)}]


def short(marker: str):
    def build(context: str, question: str) -> list[dict[str, str]]:
        return [
            {"role": "system", "content": SHORT.format(marker=marker)},
            {"role": "user", "content": f"Parçalar:\n\n{context}\n\nSoru: {with_numeric_date(question)}"},
        ]

    return build


PROMPTS = {"original": original, "short, code word": short(NOT_FOUND), "short, sentence": short(SENTENCE)}
CONTEXTS = {
    "all rows": (lambda hits: hits, as_line),
    "matching rows": (drop_weaker_rows, as_line),
    "matching rows as lists": (drop_weaker_rows, as_list),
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
