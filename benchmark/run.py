"""Compare the first version of this project with the current one on synthetic documents.

    python -m benchmark.run                                            # word search only, no model needed
    python -m benchmark.run --models qwen2.5:1.5b --output part.json   # everything, needs a model server
    python -m benchmark.run --merge part1.json part2.json              # writes results_models.json

The server address and the embedding model come from LLM_BASE_URL and EMBED_MODEL.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import numpy as np

from examples.make_example import records, text_pdf
from localrag.assistant import Assistant
from localrag.config import Settings
from localrag.documents import load
from localrag.llm import LocalModel
from localrag.retrieval import Index, drop_weaker_rows
from localrag.store import Store
from localrag.text import chunk_text

from . import first_version
from .questions import Question, judge, questions

HERE = Path(__file__).resolve().parent
FILES = sorted((HERE.parent / "examples").glob("ornek_*"))
SEARCHABLE = ("name", "typed", "date", "text")
FIRST_CHAT_MODEL = "qwen2.5:1.5b"  # the first version was built with this one
K = 3


def first_version_chunks() -> tuple[list[str], list[str]]:
    chunks, sources = [], []
    for path in FILES:
        data = path.read_bytes()
        new = first_version.pdf_chunks(data) if path.suffix == ".pdf" else first_version.chunk_text(data.decode())
        chunks += new
        sources += [path.name] * len(new)
    return chunks, sources


def retrieval(search: Callable[[Question], list[str]]) -> dict[str, dict[str, float]]:
    """Is the answer among the K chunks that the model sees? How many other people are in there?"""
    people = [(r["Ad"], r["Soyad"]) for r in records()]
    results: dict[str, list[tuple[bool, int, int]]] = {}
    for q in questions():
        if q.group not in SEARCHABLE:
            continue
        context = [" ".join(c.split()) for c in search(q)]
        if q.person:
            wanted = (q.person["Ad"], q.person["Soyad"])
            found = any(q.passage in c and all(name in c for name in wanted) for c in context)
        else:
            wanted = None
            found = any(q.passage in c for c in context)
        others = sum(p != wanted and any(p[0] in c and p[1] in c for c in context) for p in people)
        results.setdefault(q.group, []).append((found, others, sum(map(len, context))))
    results["all"] = [row for rows in results.values() for row in rows]
    return {
        group: {
            "questions": len(rows),
            "answer_found": sum(found for found, _, _ in rows),
            "other_people": round(float(np.mean([others for _, others, _ in rows])), 1),
            "context_characters": round(float(np.mean([size for _, _, size in rows]))),
        }
        for group, rows in results.items()
    }


def answers(ask: Callable[[str], tuple[str, bool]]) -> tuple[dict[str, dict[str, int]], list[dict[str, str]]]:
    """Ask every question and count correct, declined and wrong replies."""
    summary: dict[str, Counter[str]] = {}
    replies = []
    for q in questions():
        reply, declined = ask(q.text)
        verdict = judge(q, reply, declined)
        summary.setdefault(q.group, Counter())[verdict] += 1
        replies.append({"group": q.group, "question": q.text, "reply": reply, "verdict": verdict})
    summary["all"] = sum(summary.values(), Counter())
    return {g: {v: c[v] for v in ("correct", "declined", "wrong")} for g, c in summary.items()}, replies


def cosines(vectors: np.ndarray, vector: np.ndarray) -> np.ndarray:
    return vectors @ vector / (np.linalg.norm(vectors, axis=1) * np.linalg.norm(vector))


def extraction() -> dict[str, dict[str, int]]:
    """Two faults of the first version that do not depend on any model."""
    paragraphs = [p for path in FILES if path.suffix == ".txt" for p in path.read_text(encoding="utf-8").split("\n\n")]
    pdf = text_pdf(paragraphs)
    # The first version joined a long table into one text and split it without overlap.
    rows = records(60)
    table = "\n".join(f"{i}. " + ", ".join(f"{k}: {v}" for k, v in row.items()) for i, row in enumerate(rows, 1))
    return {
        "records_in_a_pdf_without_tables": {
            "first_version": sum(c.startswith("Kayıt —") for c in first_version.pdf_chunks(pdf)),
            "current": sum(c.kind == "row" for c in load("text.pdf", pdf)),
        },
        "characters_after_splitting_60_rows": {
            "input": len(table),
            "first_version": sum(map(len, first_version.chunk_text(table, 1500, 0))),
            "current": sum(map(len, chunk_text(table, 1500, 0))),
        },
    }


def keyword_report() -> dict:
    old, _ = first_version_chunks()
    new = [c for path in FILES for c in load(path.name, path.read_bytes())]
    index = Index(new)
    return {
        "extraction": extraction(),
        "chunks": {"first_version": len(old), "current": len(new)},
        "retrieval_keywords_only": {
            "first_version": retrieval(lambda q: [old[i] for i in first_version.search(q.text, old, [0] * len(old))]),
            "current": retrieval(lambda q: [h.chunk.content for h in drop_weaker_rows(index.search(q.text, k=K))]),
        },
    }


def model_report(chat_models: list[str], note: str) -> dict:
    settings = Settings()
    model = LocalModel(settings)
    old, sources = first_version_chunks()
    print(f"embedding {len(old)} chunks of the first version", flush=True)
    old_vectors = model.embed(old)
    store = Store(":memory:")
    for path in FILES:
        print(f"adding {path.name}", flush=True)
        Assistant(store, model).add_file(path.name, path.read_bytes())
    index = Index(*store.load())
    asked = {q.text: v for q, v in zip(questions(), model.embed([q.text for q in questions()]))}

    def search(weight: float):
        return lambda q: [
            h.chunk.content for h in drop_weaker_rows(index.search(q.text, asked[q.text], K, weight))
        ]

    report = {
        "environment": note,
        "embedding_model": settings.embed_model,
        "chunks": {"first_version": len(old), "current": len(index.chunks)},
        "retrieval": {
            "first_version": retrieval(
                lambda q: [old[i] for i in first_version.search(q.text, old, cosines(old_vectors, asked[q.text]))]
            ),
            "current, embeddings only": retrieval(search(0.0)),
            "current, keywords only": retrieval(search(1.0)),
            "current": retrieval(search(0.5)),
        },
        "answers": {},
        "replies": {},
    }
    for name in chat_models:
        chat = LocalModel(replace(settings, chat_model=name))
        assistant = Assistant(store, chat)

        def ask_first(text: str, chat=chat) -> tuple[str, bool]:
            return first_version.answer(text, old, sources, cosines(old_vectors, asked[text]), chat.chat)

        def ask_current(text: str, assistant=assistant) -> tuple[str, bool]:
            answer = assistant.ask(text)
            return answer.text, answer.how == "none"

        for version, ask in (("first_version", ask_first), ("current", ask_current)):
            if version == "first_version" and name != FIRST_CHAT_MODEL:
                continue
            start = time.time()
            summary, replies = answers(ask)
            key = f"{version}, {name}"
            seconds = round((time.time() - start) / len(replies), 1)
            report["answers"][key] = {"seconds_per_question": seconds, **summary}
            report["replies"][key] = replies
            print(key, json.dumps(report["answers"][key]), flush=True)
    return report


def merge(paths: list[str]) -> dict:
    """Join reports that were measured with different chat models.

    Embeddings differ in the last digits between processors, so the search results can differ by
    one question from one machine to the next. The first report provides them.
    """
    parts = [json.loads(Path(p).read_text(encoding="utf-8")) for p in sorted(paths)]
    report = parts[0]
    for part in parts[1:]:
        if part["chunks"] != report["chunks"]:
            raise ValueError("the reports do not belong to the same version")
        report["answers"] |= part["answers"]
        report["replies"] |= part["replies"]
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", metavar="CHAT_MODEL", help="ask these chat models every question")
    parser.add_argument("--note", default="", help="describe the server and the computer, stored with the results")
    parser.add_argument("--merge", nargs="+", metavar="FILE")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.merge:
        report, path = merge(args.merge), HERE / "results_models.json"
    elif args.models:
        report, path = model_report(args.models, args.note), HERE / "results_models.json"
    else:
        report, path = keyword_report(), HERE / "results_keywords.json"
    (args.output or path).write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "replies"}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
