import sqlite3

import numpy as np
import pytest

from localrag.documents import Chunk, row_chunk
from localrag.store import Store


def vectors(n):
    return np.ones((n, 4), dtype=np.float32)


def test_chunks_survive_a_restart(tmp_path):
    path = str(tmp_path / "a.db")
    row = row_chunk({"Ad": "Işıl", "Ödeme": "Ödendi"})
    row.source = "a.pdf"
    Store(path).add([row], vectors(1), "m")
    chunks, loaded = Store(path).load()
    assert chunks == [row] and np.array_equal(loaded, vectors(1))


def test_replacing_a_file_is_all_or_nothing():
    store = Store(":memory:")
    store.add([Chunk("eski", source="a.txt")], vectors(1), "m")
    broken = Chunk("x", kind="?", source="a.txt")
    with pytest.raises(sqlite3.IntegrityError):
        store.add([Chunk("yeni", source="a.txt"), broken], vectors(2), "m", replace="a.txt")
    assert [c.content for c in store.load()[0]] == ["eski"]
    store.add([Chunk("yeni", source="a.txt")], vectors(1), "m", replace="a.txt")
    assert [c.content for c in store.load()[0]] == ["yeni"]


def test_delete_only_removes_that_source():
    store = Store(":memory:")
    store.add([Chunk("1", source="a"), Chunk("2", source="b")], vectors(2), "m")
    store.delete("a")
    assert store.sources() == {"b": 1} and store.models() == {"m"}
