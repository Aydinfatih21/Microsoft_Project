"""Print the tables of the README from the stored results: python -m benchmark.table"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
VERDICTS = ("correct", "declined", "wrong")
GROUPS = {
    "name": "Person, full name",
    "typed": "Person, typed quickly",
    "date": "Date to person",
    "text": "Rules and manual",
    "count": "How many",
    "unanswerable": "Not in the documents",
}
SEARCH = {
    "first_version": "First version",
    "current, keywords only": "Now, words only",
    "current, embeddings only": "Now, embeddings only",
    "current": "Now, both",
}
CONTEXTS = ("all rows", "matching rows", "matching rows as lists")


def answer_table(results: dict) -> list[str]:
    lines = []
    answers = results["answers"]
    for key in sorted(answers, key=lambda k: (k.startswith("current"), answers[k]["all"]["correct"])):
        groups = answers[key]
        version, model = key.split(", ")
        label = "First version" if version == "first_version" else "Now"
        lines.append(f"| {label} | `{model}` | " + " | ".join(str(groups["all"][v]) for v in VERDICTS) + " |")
    return lines


def group_table(results: dict, *keys: str) -> list[str]:
    """Right answers by kind of question."""
    columns = [results["answers"][key] for key in keys]
    lines = []
    for group, label in GROUPS.items():
        n = sum(columns[0][group][v] for v in VERDICTS)
        lines.append(f"| {label} | {n} | " + " | ".join(str(c[group]["correct"]) for c in columns) + " |")
    return lines


def search_table(results: dict) -> list[str]:
    lines = []
    for key, label in SEARCH.items():
        row = results["retrieval"][key]["all"]
        lines.append(f"| {label} | {row['answer_found']} of {row['questions']} | {row['other_people']} |")
    return lines


def tuning_table(results: dict) -> list[str]:
    """Right and wrong answers of all chat models together, for every prompt and form of the passages."""
    lines = []
    prompts = dict.fromkeys(key.split(" | ")[0] for variants in results.values() for key in variants)
    for prompt in sorted(prompts):
        cells = []
        for context in CONTEXTS:
            rows = [variants[f"{prompt} | {context}"]["all"] for variants in results.values()]
            cells.append(f"{sum(r['correct'] for r in rows)} / {sum(r['wrong'] for r in rows)}")
        lines.append(f"| {prompt} | " + " | ".join(cells) + " |")
    return lines


def tables(models: dict, tuning: dict) -> list[str]:
    first, small, best = "first_version, qwen2.5:1.5b", "current, qwen2.5:1.5b", "current, gemma3:4b"
    return [*answer_table(models), "", *group_table(models, first, small, best), "", *search_table(models), "",
            *tuning_table(tuning)]  # fmt: skip


if __name__ == "__main__":
    stored = [json.loads((HERE / f"results_{n}.json").read_text(encoding="utf-8")) for n in ("models", "tuning")]
    print("\n".join(tables(*stored)))
