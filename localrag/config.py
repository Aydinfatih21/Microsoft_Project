"""Settings, all overridable through environment variables."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from urllib.parse import urlsplit


def _env(name: str, default: str):
    return field(default_factory=lambda: os.environ.get(name, default))


@dataclass
class Settings:
    # Foundry Local picks its own port. `foundry server status` prints it
    # (`foundry service status` before CLI version 0.10).
    base_url: str = _env("LLM_BASE_URL", "http://127.0.0.1:51592/v1")
    embed_model: str = _env("EMBED_MODEL", "qwen3-embedding-0.6b")
    chat_model: str = _env("CHAT_MODEL", "qwen2.5-1.5b")
    db_path: str = _env("RAG_DB", "documents.db")

    @property
    def is_local(self) -> bool:
        """False if the text of the documents would be sent to another machine."""
        return urlsplit(self.base_url).hostname in {"localhost", "127.0.0.1", "::1"}
