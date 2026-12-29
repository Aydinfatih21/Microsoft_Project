"""SQLite storage. A document is written completely or not at all."""
from __future__ import annotations

import json
import sqlite3
from collections.abc import Sequence

import numpy as np

from .documents import Chunk

_SCHEMA = """
CREATE TABLE IF NOT EXISTS chunks (
    id        INTEGER PRIMARY KEY,
    source    TEXT NOT NULL,
    kind      TEXT NOT NULL CHECK (kind IN ('row', 'text', 'note')),
    content   TEXT NOT NULL,
    fields    TEXT NOT NULL,
    model     TEXT NOT NULL,
    embedding BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS chunks_source ON chunks (source);
"""


class Store:
    def __init__(self, path: str):
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.executescript(_SCHEMA)
        self.version = 0  # grows with every change, so that an index knows when it is outdated

    def add(self, chunks: Sequence[Chunk], vectors: np.ndarray, model: str, replace: str | None = None) -> None:
        """Insert chunks. With `replace`, the old version of that source goes in the same transaction."""
        if len(chunks) != len(vectors):
            raise ValueError("one vector per chunk expected")
        with self._db:
            if replace is not None:
                self._db.execute("DELETE FROM chunks WHERE source = ?", (replace,))
            self._db.executemany(
                "INSERT INTO chunks (source, kind, content, fields, model, embedding) VALUES (?, ?, ?, ?, ?, ?)",
                [
                    (c.source, c.kind, c.content, json.dumps(c.fields, ensure_ascii=False), model,
                     np.asarray(v, dtype=np.float32).tobytes())
                    for c, v in zip(chunks, vectors)
                ],
            )  # fmt: skip
        self.version += 1

    def delete(self, source: str) -> None:
        with self._db:
            self._db.execute("DELETE FROM chunks WHERE source = ?", (source,))
        self.version += 1

    def load(self) -> tuple[list[Chunk], np.ndarray]:
        rows = self._db.execute("SELECT content, kind, fields, source, embedding FROM chunks ORDER BY id").fetchall()
        chunks = [Chunk(content, kind, json.loads(fields), source) for content, kind, fields, source, _ in rows]
        vectors = [np.frombuffer(r[4], dtype=np.float32) for r in rows]
        return chunks, np.stack(vectors) if vectors else np.empty((0, 0), dtype=np.float32)

    def sources(self) -> dict[str, int]:
        return dict(self._db.execute("SELECT source, COUNT(*) FROM chunks GROUP BY source ORDER BY source"))

    def models(self) -> set[str]:
        return {m for (m,) in self._db.execute("SELECT DISTINCT model FROM chunks")}
