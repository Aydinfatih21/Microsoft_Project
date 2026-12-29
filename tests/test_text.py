import pytest

from localrag.text import chunk_text, decode, fold, is_looping, normalize, tokens, turkish_lower


def test_turkish_capital_i():
    assert turkish_lower("IŞIK İLAÇ") == "ışık ilaç"
    assert fold("ŞİKÂYET Işıl ÇĞÖÜ") == "sikayet isil cgou"


@pytest.mark.parametrize(
    "text, expected",
    [
        ("30 Kasım 2026", "30.11.2026"),
        ("3 Eylül'de", "03.09'de"),
        ("3.9.2026", "03.09.2026"),
        ("30/11/2026", "30.11.2026"),
        ("2026-11-30", "30.11.2026"),
        ("saat 13.00, 1.500 TL", "saat 13.00, 1.500 tl"),
    ],
)
def test_dates_get_one_format(text, expected):
    assert normalize(text) == expected


def test_inflected_words_share_a_search_term():
    assert set(tokens("randevusu")) & set(tokens("Randevuları"))
    assert set(tokens("30 Kasım")) & set(tokens("30.11.2026"))
    assert tokens("ne nedir kim") == []


def test_chunks_respect_the_size_and_overlap():
    text = " ".join(f"Bu {i}. cümle biraz uzun." for i in range(200))
    chunks = chunk_text(text, size=300, overlap=2)
    assert max(map(len, chunks)) <= 300
    for a, b in zip(chunks, chunks[1:]):
        assert b.startswith(". ".join(a.split(". ")[-2:])[:10]) or a[-20:] in b


@pytest.mark.parametrize("overlap", [0, 1, 2])
def test_chunking_does_not_inflate_the_text(overlap):
    # In the first version `current[-0:]` kept every sentence: 8,689 characters became 1,676,444.
    text = " ".join(f"Kayıt {i} için kısa bir cümle." for i in range(300))
    assert sum(map(len, chunk_text(text, 1500, overlap))) < 1.2 * len(text)


def test_a_sentence_longer_than_a_chunk_is_split_completely():
    assert "".join(chunk_text("a" * 2000, size=800)) == "a" * 2000


def test_loop_detection():
    passage = "Metinde yer alan bilgilere göre randevu tarihi budur. "
    assert is_looping(passage * 3)
    assert not is_looping(passage * 2)
    assert not is_looping("kısa cevap")


def test_old_windows_files_are_readable():
    assert decode("Şikâyet: baş ağrısı ığ".encode("cp1254")) == "Şikâyet: baş ağrısı ığ"
    assert decode("\ufeffşu".encode()) == "şu"
