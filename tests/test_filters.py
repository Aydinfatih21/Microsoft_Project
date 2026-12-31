import pytest

from benchmark import filters as questions
from localrag.documents import row_chunk
from localrag.filters import MAX_LINES, answer, is_list_question


def table(*rows):
    return [row_chunk(r) for r in rows]


PEOPLE = table(
    {"Ad": "Ada", "Şikayet": "Baş ağrısı", "Geliş": "01.10.2026", "Randevu": "05.11.2026"},
    {"Ad": "Ege", "Şikayet": "Uykusuzluk", "Geliş": "05.11.2026", "Randevu": "20.11.2026"},
    {"Ad": "Işıl", "Şikayet": "Baş ağrısı", "Geliş": "10.11.2026", "Randevu": "03.02.2027"},
)


def names(question, chunks=PEOPLE):
    reply = answer(question, chunks)
    return reply and [line[2:].split(" (")[0] for line in reply.splitlines() if line.startswith("- ")]


def test_every_benchmark_question_is_answered_exactly():
    for name, result in questions.report().items():
        assert result["not_correct"] == [], name


@pytest.mark.parametrize(
    "question, expected",
    [
        ("Randevusu 5 Kasım 2026'dan sonra olan hastaları listele", ["Ege", "Işıl"]),
        ("Randevusu 5 Kasım 2026'dan itibaren olan hastaları listele", ["Ada", "Ege", "Işıl"]),
        ("Randevusu 20 Kasım'dan önce olan hastaları listele", ["Ada"]),  # the year follows from the column
        ("Randevusu 01.11.2026'dan 20.11.2026'ya kadar olan hastaları listele", ["Ada", "Ege"]),
        ("Gelişi Kasım ayında olan hastaları listele", ["Ege", "Işıl"]),
        ("Baş ağrısı olup gelişi Kasım 2026'da olan hastalar kimler?", ["Işıl"]),
        ("Randevusu 2028-01-01'den sonra olan hastaları listele", []),
    ],
)
def test_lists(question, expected):
    assert names(question) == expected


@pytest.mark.parametrize(
    "question",
    [
        "5 Kasım 2026'dan sonra olan hastaları listele",  # which date column?
        "Migreni olan hastaları listele",  # not a value of the table
        "Migreni olup randevusu 5 Kasım 2026'dan sonra olan kaç hasta var?",
        "Baş ağrısı olmayan hastaları listele",
        "Randevusu yarın olan hastaları listele",
        "Randevusu en yakın olan hastaları listele",
        "Randevusu 45.13.2026'dan sonra olan hastaları listele",
    ],
)
def test_unclear_questions_get_no_answer_from_code(question):
    assert answer(question, PEOPLE) is None


def test_tables_with_different_columns_are_not_mixed():
    other = table({"Ürün": "Kalem", "Tarih": "01.11.2026"})
    assert answer("Randevusu 5 Kasım 2026'dan sonra olan hastaları listele", PEOPLE + other) is None


def test_long_lists_are_cut_but_the_number_is_right():
    chunks = table(*({"Ad": f"Kişi{i}", "Durum": "Açık"} for i in range(MAX_LINES + 5)))
    reply = answer("Durumu Açık olan kişileri listele", chunks)
    assert f"{MAX_LINES + 5} kayıt" in reply and reply.endswith("… ve 5 kayıt daha")


def test_questions_about_rules_are_not_list_questions():
    for question in ("Kapıda hangi belgeler isteniyor?", "Randevu kurallarını listele", "Garanti kaç yıl?"):
        assert not is_list_question(question)
