import numpy as np
import pytest

from examples.make_example import records
from localrag.documents import Chunk, row_chunk
from localrag.retrieval import Index

ROWS = records()


@pytest.fixture(scope="module")
def index():
    return Index([row_chunk(r) for r in ROWS])


def test_name_without_capitals_or_turkish_letters(index):
    row = next(r for r in ROWS if r["Soyad"] == "Şablon")
    question = f"{row['Ad']} sablonun sikayeti ne".lower()
    assert index.search(question, k=1)[0].chunk.fields == row


@pytest.mark.parametrize("question", ["30.11.2026 günü kim geliyor?", "30 Kasım'da kim geliyor?"])
def test_date_in_digits_or_words(question):
    rows = [{"Ad": "Lale", "Randevu": "29.11.2026"}, {"Ad": "Umut", "Randevu": "30.11.2026"}]
    assert Index([row_chunk(r) for r in rows]).search(question)[0].chunk.fields["Ad"] == "Umut"


def test_embeddings_decide_if_no_word_matches():
    vectors = np.array([[1, 0], [0, 1]], dtype=np.float32)
    hits = Index([Chunk("elma"), Chunk("onarım")], vectors).search("tamir", np.array([0.1, 0.9]))
    assert hits[0].chunk.content == "onarım" and hits[0].keyword == 0


def test_empty_index_finds_nothing():
    assert Index([]).search("soru") == []
