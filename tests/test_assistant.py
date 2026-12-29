from pathlib import Path

import pytest

from examples.make_example import records
from localrag.assistant import NOTHING, Assistant
from localrag.llm import ModelError

from .conftest import FakeModel

EXAMPLES = Path(__file__).parents[1] / "examples"


@pytest.fixture
def loaded(assistant):
    for path in sorted(EXAMPLES.glob("ornek_*")):
        assistant.add_file(path.name, path.read_bytes())
    return assistant


def test_the_model_only_sees_the_person_in_question(loaded, model):
    row = records()[0]
    answer = loaded.ask(f"{row['Ad']} {row['Soyad']} hangi şikayetle geldi?")
    assert answer.how == "model" and answer.text == "cevap"
    assert [h.chunk.fields for h in answer.hits] == [row]
    assert model.prompts[-1].count("[Kaynak:") == 1 and f"- Şikayet: {row['Şikayet']}" in model.prompts[-1]


def test_at_most_three_passages_reach_the_model(loaded, model):
    loaded.ask("Otopark ücreti ne kadar?")
    assert model.prompts[-1].count("[Kaynak:") <= 3 and "ornek_klinik_kurallari.txt" in model.prompts[-1]


def test_dates_in_words_are_repeated_in_digits(loaded, model):
    loaded.ask("30 Kasım 2026 günü kimin randevusu var?")
    assert "30 Kasım 2026 günü kimin randevusu var? (30.11.2026)" in model.prompts[-1]


def test_counting_never_reaches_the_model(loaded, model):
    answer = loaded.ask("Kaç hasta var?")
    assert answer.how == "computed" and "48" in answer.text and model.prompts == []


def test_the_model_never_counts_table_rows(loaded, model):
    model.reply = "YETERLI_BILGI_YOK"
    answer = loaded.ask("Başı ağrıyan kaç hasta var?")
    assert answer.how == "none" and "Şikayet" in answer.text
    assert "Kayıt No" not in model.prompts[-1]

    model.reply = "Aynı anda en fazla iki kişi."
    answer = loaded.ask("Bir hastayı aynı anda kaç kişi ziyaret edebilir?")
    assert answer.how == "model" and "en fazla iki ziyaretçi" in model.prompts[-1]


@pytest.mark.parametrize("reply", ["YETERLI_BILGI_YOK", "", "Bu cümle durmadan kendini tekrar eden bir cevaptır. " * 5])
def test_unusable_replies_are_not_shown(loaded, model, reply):
    model.reply = reply
    answer = loaded.ask("Otopark ücreti ne kadar?")
    assert answer.how == "none" and (reply == "" or reply not in answer.text)


def test_unrelated_question_does_not_reach_the_model(loaded, model):
    answer = loaded.ask("qqqq wwww")
    assert (answer.how, answer.text) == ("none", NOTHING) and model.prompts == []


def test_failure_halfway_keeps_the_old_version(assistant, model):
    assistant.add_file("a.txt", b"Eski metin.")
    model.fail_after = 1
    with pytest.raises(ModelError):
        assistant.add_file("a.txt", ("Yeni metin. " * 200).encode())
    model.fail_after = None
    assert [c.content for c in assistant.index.chunks] == ["Eski metin."]


def test_adding_a_file_twice_replaces_it(assistant):
    assistant.add_file("a.txt", b"Bir.")
    assistant.add_file("a.txt", "İki.".encode())
    assistant.add_note("Elle yazılan   not.")
    assert [c.content for c in assistant.index.chunks] == ["İki.", "Elle yazılan not."]


def test_vectors_of_two_models_are_not_mixed(loaded):
    other = Assistant(loaded.store, FakeModel(embed_model="other"))
    answer = other.ask("Otopark ücreti ne kadar?")
    assert answer.how == "none" and "other" in answer.text


def test_no_documents_yet(assistant):
    assert "Henüz belge yok" in assistant.ask("Merhaba").text
