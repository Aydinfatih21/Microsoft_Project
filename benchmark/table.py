"""Print the tables of the README from the stored results: python -m benchmark.table"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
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


def tables(results: dict) -> list[str]:
    answers = results["answers"]
    lines = ["| Version | Chat model | Right | Declined | Wrong |", "|---|---|---|---|---|"]
    for key, groups in answers.items():
        version, model = key.split(", ")
        right, declined, wrong = (groups["all"][k] for k in ("correct", "declined", "wrong"))
        label = "First version" if version == "first_version" else "Now"
        lines.append(f"| {label} | `{model}` | {right} | {declined} | {wrong} |")

    old, new = (next(v for k, v in answers.items() if k.startswith(start)) for start in ("first_version", "current"))
    lines += ["", "| Right answers | Questions | First version | Now |", "|---|---|---|---|"]
    for group, label in GROUPS.items():
        lines.append(f"| {label} | {sum(old[group][k] for k in ('correct', 'declined', 'wrong'))} "
                     f"| {old[group]['correct']} | {new[group]['correct']} |")  # fmt: skip

    lines += ["", "| Search | Answer among the 3 passages | Other people in them, on average |", "|---|---|---|"]
    for key, label in SEARCH.items():
        row = results["retrieval"][key]["all"]
        lines.append(f"| {label} | {row['answer_found']} of {row['questions']} | {row['other_people']} |")
    return lines


if __name__ == "__main__":
    print("\n".join(tables(json.loads((HERE / "results_models.json").read_text(encoding="utf-8")))))
