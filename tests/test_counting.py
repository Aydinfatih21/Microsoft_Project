import pytest

from examples.make_example import records
from localrag.counting import count, is_count_question
from localrag.documents import Chunk, row_chunk

ROWS = records()
CHUNKS = [*map(row_chunk, ROWS), Chunk("Klinik hafta içi açıktır.")]


def number(**wanted):
    return sum(all(r[k] == v for k, v in wanted.items()) for r in ROWS)


@pytest.mark.parametrize(
    "question, expected",
    [
        ("Kaç hasta var?", number()),
        ("Şu an toplam hasta sayısı kaç?", number()),
        ("Baş ağrısı olan kaç hasta var?", number(Şikayet="Baş ağrısı")),
        ("kac hastanin sikayeti bas agrisi", number(Şikayet="Baş ağrısı")),
        ("Ödemesi Bekliyor, şikayeti baş ağrısı olan kaç kişi var?", number(Şikayet="Baş ağrısı", Ödeme="Bekliyor")),
        ("Baş ağrısı dışında şikayeti olan kaç kişi var?", number() - number(Şikayet="Baş ağrısı")),
    ],
)  # fmt: skip
def test_exact_numbers(question, expected):
    assert is_count_question(question)
    assert f"{expected} kayıt" in count(question, CHUNKS)


def test_a_category_without_an_exact_value_gives_the_full_breakdown():
    answer = count("Ödemesini yapmamış kaç hasta var?", CHUNKS)
    assert f"Bekliyor: {number(Ödeme='Bekliyor')}" in answer and f"Ödendi: {number(Ödeme='Ödendi')}" in answer


@pytest.mark.parametrize(
    "question",
    [
        "Bir odada kaç hasta kalabilir?",
        "Başı ağrıyan kaç hasta var?",
        "30.11.2026 tarihinden sonra kaç hasta gelecek?",
        "Baş ağrısı olmayan ve ödemesi Bekliyor olan kaç hasta var?",
    ],
)
def test_unclear_questions_are_not_answered_with_a_wrong_number(question):
    assert count(question, CHUNKS) is None


def test_the_longest_matching_value_wins():
    rows = [row_chunk({"Ad": n, "Şikayet": s}) for n, s in [("A", "Baş ağrısı"), ("B", "Şiddetli baş ağrısı")]]
    assert "1 kayıt" in count("Şiddetli baş ağrısı olan kaç hasta var?", rows)


def test_a_date_that_occurs_in_two_columns():
    rows = [row_chunk({"Ad": "A", "Geliş": "01.06.2026", "Randevu": "05.06.2026"}),
            row_chunk({"Ad": "B", "Geliş": "05.06.2026", "Randevu": "09.06.2026"})]  # fmt: skip
    assert "birden fazla sütunda" in count("05.06.2026 için kaç kayıt var?", rows)
    assert 'Randevu sütununda "05.06.2026" yazan 1 kayıt' in count("Randevusu 5 Haziran 2026 olan kaç kayıt var?", rows)


def test_other_questions_are_not_count_questions():
    assert not is_count_question("Kaç taksit yapılıyor?")
