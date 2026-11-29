from __future__ import annotations

import hashlib
import sqlite3
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import numpy.typing as npt

Kind = Literal["document", "memory"]
Vector = npt.NDArray[np.float32]

_SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    name        TEXT NOT NULL,
    kind        TEXT NOT NULL CHECK (kind IN ('document', 'memory')),
    sha256      TEXT NOT NULL UNIQUE,
    created_at  TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS chunks (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id  INTEGER NOT NULL REFERENCES documents (id) ON DELETE CASCADE,
    position     INTEGER NOT NULL,
    text         TEXT NOT NULL,
    embedding    BLOB NOT NULL
);

CREATE INDEX IF NOT EXISTS chunks_document_id ON chunks (document_id);
"""


@dataclass(frozen=True)
class Document:
    id: int
    name: str
    kind: Kind
    chunks: int
    created_at: str


@dataclass(frozen=True)
class Hit:
    text: str
    source: str
    kind: Kind
    score: float


def content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class Store:
    """Documents, memories and their embeddings in a single SQLite file.

    Search is a brute-force cosine similarity over an in-memory matrix. For
    the tens of thousands of chunks a company knowledge base holds, that is
    a few milliseconds and avoids running a separate vector database. The
    matrix is rebuilt lazily after every write.
    """

    def __init__(self, path: str | Path) -> None:
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.execute("PRAGMA foreign_keys = ON")
        self._db.executescript(_SCHEMA)
        self._lock = threading.Lock()
        self._index: tuple[Vector, list[tuple[str, str, Kind]]] | None = None

    def close(self) -> None:
        self._db.close()

    def has_content(self, sha256: str) -> bool:
        row = self._db.execute("SELECT 1 FROM documents WHERE sha256 = ?", (sha256,)).fetchone()
        return row is not None

    def add(
        self,
        name: str,
        kind: Kind,
        sha256: str,
        chunks: Sequence[str],
        embeddings: Sequence[Sequence[float]],
    ) -> int:
        if len(chunks) != len(embeddings):
            raise ValueError("every chunk needs exactly one embedding")
        if not chunks:
            raise ValueError("a document needs at least one chunk")

        with self._lock, self._db:
            cursor = self._db.execute(
                "INSERT INTO documents (name, kind, sha256) VALUES (?, ?, ?)", (name, kind, sha256)
            )
            document_id = cursor.lastrowid
            assert document_id is not None
            self._db.executemany(
                "INSERT INTO chunks (document_id, position, text, embedding) VALUES (?, ?, ?, ?)",
                [
                    (document_id, position, text, _normalise(vector).tobytes())
                    for position, (text, vector) in enumerate(zip(chunks, embeddings, strict=True))
                ],
            )
            self._index = None

        return document_id

    def delete(self, document_id: int) -> bool:
        with self._lock, self._db:
            cursor = self._db.execute("DELETE FROM documents WHERE id = ?", (document_id,))
            self._index = None
        return cursor.rowcount > 0

    def documents(self) -> list[Document]:
        rows = self._db.execute(
            """
            SELECT d.id, d.name, d.kind, COUNT(c.id), d.created_at
            FROM documents d LEFT JOIN chunks c ON c.document_id = d.id
            GROUP BY d.id ORDER BY d.id
            """
        ).fetchall()
        return [Document(*row) for row in rows]

    def search(
        self,
        query: Sequence[float],
        top_k: int,
        min_score: float,
        kind: Kind | None = None,
    ) -> list[Hit]:
        """The ``top_k`` chunks most similar to ``query``, best first."""
        matrix, meta = self._load_index()
        if len(meta) == 0:
            return []

        scores = matrix @ _normalise(query)
        hits: list[Hit] = []

        for row in np.argsort(scores)[::-1]:
            score = float(scores[row])
            if score < min_score or len(hits) == top_k:
                break
            text, source, chunk_kind = meta[row]
            if kind is None or chunk_kind == kind:
                hits.append(Hit(text=text, source=source, kind=chunk_kind, score=score))

        return hits

    def _load_index(self) -> tuple[Vector, list[tuple[str, str, Kind]]]:
        with self._lock:
            if self._index is None:
                rows = self._db.execute(
                    """
                    SELECT c.text, d.name, d.kind, c.embedding
                    FROM chunks c JOIN documents d ON d.id = c.document_id
                    ORDER BY c.id
                    """
                ).fetchall()
                meta: list[tuple[str, str, Kind]] = [(row[0], row[1], row[2]) for row in rows]
                vectors = [np.frombuffer(row[3], dtype=np.float32) for row in rows]
                matrix = np.vstack(vectors) if vectors else np.zeros((0, 0), dtype=np.float32)
                self._index = (matrix, meta)
            return self._index


def _normalise(vector: Sequence[float]) -> Vector:
    """Unit-length float32 copy, so cosine similarity becomes a dot product."""
    array = np.asarray(vector, dtype=np.float32)
    norm = float(np.linalg.norm(array))
    return array / norm if norm > 0 else array
