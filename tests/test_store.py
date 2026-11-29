from __future__ import annotations

import pytest

from docs_assistant.store import Store


def test_search_returns_the_most_similar_chunks_first(store: Store) -> None:
    store.add(
        "handbook.md",
        "document",
        "hash-1",
        ["about vacation", "about salary", "about parking"],
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.6, 0.0, 0.8]],
    )

    hits = store.search([1.0, 0.0, 0.0], top_k=2, min_score=0.1)

    assert [hit.text for hit in hits] == ["about vacation", "about parking"]
    assert hits[0].score == pytest.approx(1.0)
    assert hits[1].score == pytest.approx(0.6)
    assert hits[0].source == "handbook.md"


def test_search_ignores_vector_length(store: Store) -> None:
    store.add("a.md", "document", "hash-1", ["long vector"], [[10.0, 0.0]])

    (hit,) = store.search([0.5, 0.0], top_k=1, min_score=0.0)

    assert hit.score == pytest.approx(1.0)


def test_chunks_below_the_minimum_score_are_dropped(store: Store) -> None:
    store.add("a.md", "document", "hash-1", ["unrelated"], [[0.0, 1.0]])

    assert store.search([1.0, 0.0], top_k=5, min_score=0.2) == []


def test_search_on_an_empty_store(store: Store) -> None:
    assert store.search([1.0, 0.0], top_k=5, min_score=0.0) == []


def test_search_can_be_limited_to_memories(store: Store) -> None:
    store.add("a.md", "document", "hash-1", ["from a document"], [[1.0, 0.0]])
    store.add("shared memory", "memory", "hash-2", ["from memory"], [[1.0, 0.0]])

    hits = store.search([1.0, 0.0], top_k=5, min_score=0.0, kind="memory")

    assert [hit.text for hit in hits] == ["from memory"]


def test_deleted_documents_disappear_from_search(store: Store) -> None:
    document_id = store.add("a.md", "document", "hash-1", ["text"], [[1.0, 0.0]])
    assert len(store.search([1.0, 0.0], top_k=5, min_score=0.0)) == 1

    assert store.delete(document_id) is True
    assert store.search([1.0, 0.0], top_k=5, min_score=0.0) == []
    assert store.delete(document_id) is False


def test_documents_are_listed_with_their_chunk_count(store: Store) -> None:
    store.add("a.md", "document", "hash-1", ["one", "two"], [[1.0, 0.0], [0.0, 1.0]])

    (document,) = store.documents()

    assert (document.name, document.kind, document.chunks) == ("a.md", "document", 2)


def test_known_content_is_detected_by_hash(store: Store) -> None:
    store.add("a.md", "document", "hash-1", ["text"], [[1.0]])

    assert store.has_content("hash-1") is True
    assert store.has_content("hash-2") is False


def test_chunks_and_embeddings_must_match(store: Store) -> None:
    with pytest.raises(ValueError):
        store.add("a.md", "document", "hash-1", ["one", "two"], [[1.0]])


def test_data_survives_reopening_the_database(tmp_path: object) -> None:
    path = f"{tmp_path}/nested/assistant.db"
    first = Store(path)
    first.add("a.md", "document", "hash-1", ["persisted"], [[1.0, 0.0]])
    first.close()

    (hit,) = Store(path).search([1.0, 0.0], top_k=1, min_score=0.0)

    assert hit.text == "persisted"
