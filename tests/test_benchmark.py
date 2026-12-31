import json

from benchmark import filters, run
from benchmark.questions import genitive, judge, questions
from benchmark.table import tables


def test_committed_keyword_results_are_current():
    committed = json.loads((run.HERE / "results_keywords.json").read_text(encoding="utf-8"))
    assert run.keyword_report() == committed


def test_genitive():
    assert [genitive(n) for n in ("Örnekoğlu", "Taslak", "Tasvir")] == ["Örnekoğlu'nun", "Taslak'ın", "Tasvir'in"]


def test_judging():
    by_text = {q.text: q for q in questions()}
    q = by_text["Garanti kaç yıl?"]
    assert judge(q, "Garanti süresi 2 yıldır.", False) == "correct"
    assert judge(q, "Metinde bu konuda bilgi bulunmuyor.", False) == "declined"
    assert judge(q, "Garanti süresi 5 yıldır.", False) == "wrong"
    q = by_text["Klinik hangi şehirde?"]
    assert judge(q, "", True) == "correct" and judge(q, "Ankara'da.", False) == "wrong"

    q = next(q for q in questions() if q.group == "name")
    right = q.passage
    other = next(p.passage for p in questions() if p.group == "typed" and p.passage != right)
    assert judge(q, right, False) == "correct" and judge(q, f"{right}, {other}", False) == "wrong"


def test_readme_shows_the_stored_results():
    results = [json.loads((run.HERE / f"results_{n}.json").read_text(encoding="utf-8")) for n in ("models", "tuning")]
    readme = (run.HERE.parent / "README.md").read_text(encoding="utf-8")
    for line in tables(*results):
        assert line in readme


def test_stored_filter_results_are_current():
    stored = json.loads((run.HERE / "results_filters.json").read_text(encoding="utf-8"))
    assert stored["now"] == filters.report()
    assert stored["first_try"]["library"]["correct"] == 15
