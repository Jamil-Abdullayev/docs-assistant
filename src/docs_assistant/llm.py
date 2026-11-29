from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Protocol

import httpx

_REASONING = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


class Embedder(Protocol):
    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


class ChatModel(Protocol):
    def complete(self, system: str, user: str) -> str: ...


def strip_reasoning(text: str) -> str:
    """Remove the ``<think>`` block that reasoning models such as DeepSeek-R1 emit.

    The block is the model's scratchpad, not part of the answer, and must not
    reach the user or be stored in memory.
    """
    return _REASONING.sub("", text).strip()


class OllamaClient:
    """Embeddings and chat completions from a local Ollama server."""

    def __init__(
        self,
        base_url: str,
        chat_model: str,
        embed_model: str,
        timeout: float = 120.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._http = httpx.Client(base_url=base_url, timeout=timeout, transport=transport)
        self._chat_model = chat_model
        self._embed_model = embed_model

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        response = self._http.post(
            "/api/embed", json={"model": self._embed_model, "input": list(texts)}
        )
        response.raise_for_status()
        embeddings: list[list[float]] = response.json()["embeddings"]
        return embeddings

    def complete(self, system: str, user: str) -> str:
        response = self._http.post(
            "/api/chat",
            json={
                "model": self._chat_model,
                "stream": False,
                # Answers must come from the documents, so keep the model deterministic.
                "options": {"temperature": 0},
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            },
        )
        response.raise_for_status()
        content: str = response.json()["message"]["content"]
        return strip_reasoning(content)

    def close(self) -> None:
        self._http.close()
