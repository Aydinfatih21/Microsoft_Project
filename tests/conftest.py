from __future__ import annotations

import zlib

import numpy as np
import pytest

from localrag.assistant import Assistant
from localrag.config import Settings
from localrag.llm import ModelError
from localrag.store import Store
from localrag.text import tokens


class FakeModel:
    """Stands in for the model server. Texts with common words get similar vectors."""

    def __init__(self, reply: str = "cevap", embed_model: str = "fake"):
        self.settings = Settings(embed_model=embed_model)
        self.reply = reply
        self.prompts: list[str] = []
        self.fail_after: int | None = None

    def embed(self, texts, progress=None):
        vectors = np.zeros((len(texts), 256), dtype=np.float32)
        for i, text in enumerate(texts):
            if self.fail_after is not None and i >= self.fail_after:
                raise ModelError("server stopped")
            for term in tokens(text):
                vectors[i, zlib.crc32(term.encode()) % 256] += 1
            if progress:
                progress((i + 1) / len(texts))
        return vectors

    def chat(self, messages):
        self.prompts.append("\n".join(m["content"] for m in messages))
        return self.reply


@pytest.fixture
def model():
    return FakeModel()


@pytest.fixture
def assistant(model):
    return Assistant(Store(":memory:"), model)
