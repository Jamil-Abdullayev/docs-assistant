from __future__ import annotations

import os
from dataclasses import dataclass


def _flag(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    """Runtime settings, read from environment variables."""

    database_path: str = "data/assistant.db"
    ollama_url: str = "http://localhost:11434"
    chat_model: str = "deepseek-r1:8b"
    embed_model: str = "nomic-embed-text"

    # Retrieval
    top_k: int = 5
    # Below this cosine similarity a chunk is treated as unrelated to the question.
    min_score: float = 0.35

    # Chunking
    chunk_size: int = 900
    chunk_overlap: int = 150

    # Extract durable facts from user messages and add them to the shared memory.
    auto_memory: bool = True
    # A new fact this similar to an existing memory is considered a duplicate.
    memory_duplicate_score: float = 0.92

    @classmethod
    def from_env(cls) -> Settings:
        defaults = cls()
        return cls(
            database_path=os.environ.get("ASSISTANT_DB", defaults.database_path),
            ollama_url=os.environ.get("OLLAMA_URL", defaults.ollama_url),
            chat_model=os.environ.get("CHAT_MODEL", defaults.chat_model),
            embed_model=os.environ.get("EMBED_MODEL", defaults.embed_model),
            top_k=int(os.environ.get("TOP_K", defaults.top_k)),
            min_score=float(os.environ.get("MIN_SCORE", defaults.min_score)),
            chunk_size=int(os.environ.get("CHUNK_SIZE", defaults.chunk_size)),
            chunk_overlap=int(os.environ.get("CHUNK_OVERLAP", defaults.chunk_overlap)),
            auto_memory=_flag("AUTO_MEMORY", defaults.auto_memory),
            memory_duplicate_score=float(
                os.environ.get("MEMORY_DUPLICATE_SCORE", defaults.memory_duplicate_score)
            ),
        )
