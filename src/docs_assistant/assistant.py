from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from pypdf import PdfReader

from .chunking import split_into_chunks
from .config import Settings
from .llm import ChatModel, Embedder
from .store import Hit, Store, content_hash

NOT_FOUND = "I could not find this in the company documents."

_ANSWER_SYSTEM = """\
You are an internal company assistant. Answer the question using only the numbered \
sources below. Cite the sources you used in square brackets, for example [1]. \
If the sources do not contain the answer, reply exactly: {not_found}

Sources:
{sources}"""

_MEMORY_SYSTEM = """\
You maintain a shared company memory. Read the employee's message. If it states a \
durable fact about the company (a decision, a rule, a contact, a deadline, how \
something works), rewrite that fact as one self-contained sentence. If the message is \
only a question, small talk or a personal remark, reply exactly: NONE"""

SUPPORTED_SUFFIXES = {".txt", ".md", ".pdf"}


@dataclass(frozen=True)
class Source:
    number: int
    name: str
    kind: str
    score: float
    excerpt: str


@dataclass(frozen=True)
class Answer:
    text: str
    sources: list[Source] = field(default_factory=list)
    remembered: str | None = None


class Assistant:
    """Answers questions from ingested documents and a shared memory."""

    def __init__(
        self, store: Store, embedder: Embedder, chat: ChatModel, settings: Settings
    ) -> None:
        self._store = store
        self._embedder = embedder
        self._chat = chat
        self._settings = settings

    def ingest_text(self, name: str, text: str) -> int | None:
        """Add a document. Returns its id, or None if this exact content is already stored."""
        text = text.strip()
        if not text:
            raise ValueError(f"{name} is empty")

        sha256 = content_hash(text)
        if self._store.has_content(sha256):
            return None

        chunks = split_into_chunks(text, self._settings.chunk_size, self._settings.chunk_overlap)
        return self._store.add(name, "document", sha256, chunks, self._embedder.embed(chunks))

    def ingest_file(self, path: Path) -> int | None:
        return self.ingest_text(path.name, read_file(path))

    def remember(self, fact: str) -> bool:
        """Add a fact to the shared memory. Returns False if it is already known."""
        fact = " ".join(fact.split())
        if not fact:
            raise ValueError("a memory cannot be empty")

        (vector,) = self._embedder.embed([fact])
        duplicates = self._store.search(
            vector, top_k=1, min_score=self._settings.memory_duplicate_score, kind="memory"
        )
        sha256 = content_hash(fact)
        if duplicates or self._store.has_content(sha256):
            return False

        self._store.add("shared memory", "memory", sha256, [fact], [vector])
        return True

    def ask(self, question: str) -> Answer:
        question = question.strip()
        if not question:
            raise ValueError("the question is empty")

        (vector,) = self._embedder.embed([question])
        hits = self._store.search(vector, self._settings.top_k, self._settings.min_score)

        if hits:
            text = self._chat.complete(
                _ANSWER_SYSTEM.format(not_found=NOT_FOUND, sources=_format_sources(hits)),
                question,
            )
        else:
            # Nothing relevant was retrieved. Asking the model anyway would only
            # invite it to answer from its own training data, so it is not called.
            text = NOT_FOUND

        return Answer(
            text=text,
            sources=[
                Source(number, hit.source, hit.kind, round(hit.score, 3), _excerpt(hit.text))
                for number, hit in enumerate(hits, start=1)
            ],
            remembered=self._learn_from(question) if self._settings.auto_memory else None,
        )

    def _learn_from(self, message: str) -> str | None:
        """Store a durable fact from the user's own message, if it contains one."""
        fact = self._chat.complete(_MEMORY_SYSTEM, message).strip()
        if not fact or fact.upper().rstrip(".") == "NONE":
            return None
        return fact if self.remember(fact) else None


def read_file(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise ValueError(f"unsupported file type: {path.suffix or path.name}")
    if suffix == ".pdf":
        reader = PdfReader(path)
        return "\n\n".join(page.extract_text() or "" for page in reader.pages)
    return path.read_text(encoding="utf-8")


def _format_sources(hits: list[Hit]) -> str:
    return "\n\n".join(
        f"[{number}] ({hit.source})\n{hit.text}" for number, hit in enumerate(hits, start=1)
    )


def _excerpt(text: str, limit: int = 200) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[: limit - 1].rstrip() + "…"
