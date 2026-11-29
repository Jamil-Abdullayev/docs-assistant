from __future__ import annotations

import re

_PARAGRAPH_BREAK = re.compile(r"\n\s*\n")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def split_into_chunks(text: str, max_chars: int = 900, overlap: int = 150) -> list[str]:
    """Split text into chunks of at most ``max_chars`` characters.

    Paragraphs are kept whole where possible, because a paragraph is usually
    one complete thought and retrieval works better on complete thoughts.
    A paragraph longer than the limit is split by sentences. Each chunk
    starts with the tail of the previous one, so a fact that straddles a
    boundary is still found.
    """
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    if not 0 <= overlap < max_chars:
        raise ValueError("overlap must be >= 0 and smaller than max_chars")

    pieces = _pieces(text, max_chars)
    chunks: list[str] = []
    current = ""

    for piece in pieces:
        candidate = f"{current}\n\n{piece}" if current else piece
        if len(candidate) <= max_chars:
            current = candidate
            continue

        chunks.append(current)
        tail = _tail(current, overlap)
        fits = bool(tail) and len(tail) + 2 + len(piece) <= max_chars
        current = f"{tail}\n\n{piece}" if fits else piece

    if current:
        chunks.append(current)

    return chunks


def _pieces(text: str, max_chars: int) -> list[str]:
    """Paragraphs, with oversized paragraphs broken down further."""
    pieces: list[str] = []

    for paragraph in _PARAGRAPH_BREAK.split(text):
        paragraph = " ".join(paragraph.split())
        if not paragraph:
            continue
        if len(paragraph) <= max_chars:
            pieces.append(paragraph)
            continue

        sentence_group = ""
        for sentence in _SENTENCE_END.split(paragraph):
            candidate = f"{sentence_group} {sentence}" if sentence_group else sentence
            if len(candidate) <= max_chars:
                sentence_group = candidate
                continue
            if sentence_group:
                pieces.append(sentence_group)
            # A single sentence longer than the limit is cut hard.
            while len(sentence) > max_chars:
                pieces.append(sentence[:max_chars])
                sentence = sentence[max_chars:]
            sentence_group = sentence
        if sentence_group:
            pieces.append(sentence_group)

    return pieces


def _tail(chunk: str, overlap: int) -> str:
    """The last ``overlap`` characters of a chunk, starting at a word boundary."""
    if overlap == 0 or len(chunk) <= overlap:
        return ""
    tail = chunk[-overlap:]
    first_space = tail.find(" ")
    return tail[first_space + 1 :] if first_space != -1 else tail
