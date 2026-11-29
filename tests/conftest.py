from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence

import pytest

from docs_assistant.assistant import Assistant
from docs_assistant.config import Settings
from docs_assistant.store import Store

DIMENSIONS = 512
_STOPWORDS = {"the", "and", "for", "that", "with", "are", "does", "what", "how", "many", "when"}


class FakeEmbedder:
    """Deterministic bag-of-words embedding: texts that share words are similar.

    Good enough to test retrieval logic without a model, and it never changes
    between runs.
    """

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    @staticmethod
    def _embed(text: str) -> list[float]:
        vector = [0.0] * DIMENSIONS
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            if len(word) < 3 or word in _STOPWORDS:
                continue
            bucket = int(hashlib.md5(word.encode()).hexdigest(), 16) % DIMENSIONS
            vector[bucket] += 1.0
        return vector


class FakeChat:
    """Records every call and returns scripted replies for the two prompt types."""

    def __init__(self, answer: str = "Scripted answer [1].", memory: str = "NONE") -> None:
        self.answer = answer
        self.memory = memory
        self.calls: list[tuple[str, str]] = []

    def complete(self, system: str, user: str) -> str:
        self.calls.append((system, user))
        return self.memory if system.startswith("You maintain") else self.answer

    @property
    def answer_calls(self) -> list[tuple[str, str]]:
        return [call for call in self.calls if not call[0].startswith("You maintain")]

    @property
    def memory_calls(self) -> list[tuple[str, str]]:
        return [call for call in self.calls if call[0].startswith("You maintain")]


@pytest.fixture
def settings() -> Settings:
    return Settings(min_score=0.25, chunk_size=300, chunk_overlap=40)


@pytest.fixture
def store() -> Store:
    return Store(":memory:")


@pytest.fixture
def chat() -> FakeChat:
    return FakeChat()


@pytest.fixture
def assistant(store: Store, chat: FakeChat, settings: Settings) -> Assistant:
    return Assistant(store, FakeEmbedder(), chat, settings)
