"""Thin wrapper around any OpenAI-compatible server on this machine."""
from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
from openai import OpenAI, OpenAIError

from .config import Settings


class ModelError(RuntimeError):
    """The local model server did not answer. The message can be shown to the user."""


class LocalModel:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._client = OpenAI(base_url=settings.base_url, api_key="local", timeout=120, max_retries=1)

    def _error(self, error: Exception) -> ModelError:
        return ModelError(
            f"Yerel model sunucusuna ulaşılamadı ({self.settings.base_url}). Sunucu açık mı, adres doğru mu? Foundry "
            "Local'in adresini 'foundry server status' (eski sürümde 'foundry service status') yazdırır. "
            f"Ayrıntı: {error}"
        )

    def embed(self, texts: Sequence[str], progress: Callable[[float], None] | None = None) -> np.ndarray:
        vectors = []
        for i, text in enumerate(texts, 1):
            try:
                reply = self._client.embeddings.create(input=text, model=self.settings.embed_model)
            except OpenAIError as error:
                raise self._error(error) from error
            vectors.append(reply.data[0].embedding)
            if progress:
                progress(i / len(texts))
        return np.asarray(vectors, dtype=np.float32)

    def chat(self, messages: list[dict[str, str]]) -> str:
        try:
            reply = self._client.chat.completions.create(
                model=self.settings.chat_model,
                messages=messages,
                temperature=0.0,
                max_tokens=300,
            )
        except OpenAIError as error:
            raise self._error(error) from error
        return (reply.choices[0].message.content or "").strip()
