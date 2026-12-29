from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from .conftest import FakeModel

APP = Path(__file__).parents[1] / "app.py"


@pytest.fixture
def app(tmp_path, monkeypatch):
    model = FakeModel(reply="Otoparkın saati 40 TL.")

    def fake_model(settings):
        model.settings = settings
        return model

    monkeypatch.setenv("RAG_DB", str(tmp_path / "a.db"))
    monkeypatch.setattr("localrag.llm.LocalModel", fake_model)
    test = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not test.exception
    test.model = model
    return test


def click(app, label):
    return next(b for b in app.button if b.label == label).click().run()


def test_examples_question_and_answer(app):
    click(app, "Uydurma örnek dosyaları ekle")
    assert [s.value for s in app.success][-1] == "ornek_randevu_listesi.pdf: 49 parça eklendi."

    app.chat_input[0].set_value("Kaç hasta var?").run()
    app.chat_input[0].set_value("Otopark ücreti ne kadar?").run()
    shown = " ".join(m.value for m in app.markdown)
    assert "Tablolarda toplam 48 kayıt var." in shown and "Otoparkın saati 40 TL." in shown
    assert len(app.chat_message) == 4 and not app.exception


def test_note_and_delete(app):
    app.text_area[0].set_value("Lale Uydurmaz 3 Mart'ta arayacak.")
    click(app, "Notu kaydet")
    assert [s.value for s in app.success] == ["Not eklendi."]
    click(app, "Sil")
    assert "Henüz belge yok." in [c.value for c in app.caption]


def test_model_server_is_down(app):
    app.model.fail_after = 0
    click(app, "Uydurma örnek dosyaları ekle")
    assert [e.value for e in app.error] == ["server stopped"] * 3 and not app.exception


def test_warning_for_a_remote_server(app):
    app.text_input[0].set_value("https://api.example.com/v1").run()
    assert "bilgisayarında değil" in app.warning[0].value
