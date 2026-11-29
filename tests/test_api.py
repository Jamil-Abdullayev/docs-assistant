from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from docs_assistant.api import create_app
from docs_assistant.assistant import NOT_FOUND, Assistant
from docs_assistant.store import Store

from .conftest import FakeChat


@pytest.fixture
def client(assistant: Assistant, store: Store) -> TestClient:
    return TestClient(create_app(assistant, store))


def upload(client: TestClient, name: str, content: bytes) -> object:
    return client.post("/documents", files={"file": (name, content, "text/plain")})


def test_health(client: TestClient) -> None:
    assert client.get("/health").json() == {"status": "ok"}


def test_upload_then_ask(client: TestClient, chat: FakeChat) -> None:
    chat.answer = "24 days [1]."

    created = upload(client, "handbook.md", b"Employees get 24 vacation days per year.")
    assert created.status_code == 201
    assert created.json()["name"] == "handbook.md"

    response = client.post("/ask", json={"question": "How many vacation days do employees get?"})

    assert response.status_code == 200
    body = response.json()
    assert body["text"] == "24 days [1]."
    assert body["sources"][0]["name"] == "handbook.md"
    assert body["sources"][0]["number"] == 1


def test_ask_without_matching_documents(client: TestClient) -> None:
    body = client.post("/ask", json={"question": "Anything about parking?"}).json()

    assert body == {"text": NOT_FOUND, "sources": [], "remembered": None}


def test_uploading_the_same_content_twice_is_a_conflict(client: TestClient) -> None:
    assert upload(client, "a.txt", b"Standup is at 10:30.").status_code == 201
    assert upload(client, "b.txt", b"Standup is at 10:30.").status_code == 409


def test_unsupported_and_empty_uploads_are_rejected(client: TestClient) -> None:
    assert upload(client, "photo.png", b"\x89PNG").status_code == 415
    assert upload(client, "empty.txt", b"   ").status_code == 422
    assert upload(client, "binary.txt", b"\xff\xfe\x00bad").status_code == 422


def test_documents_can_be_listed_and_deleted(client: TestClient) -> None:
    document_id = upload(client, "a.txt", b"Standup is at 10:30.").json()["id"]

    assert [document["name"] for document in client.get("/documents").json()] == ["a.txt"]
    assert client.delete(f"/documents/{document_id}").status_code == 204
    assert client.get("/documents").json() == []
    assert client.delete(f"/documents/{document_id}").status_code == 404


def test_memory_endpoint_reports_duplicates(client: TestClient) -> None:
    fact = {"fact": "Invoices are sent on the first working day of the month."}

    assert client.post("/memory", json=fact).json() == {"stored": True}
    assert client.post("/memory", json=fact).json() == {"stored": False}


def test_an_empty_question_is_a_validation_error(client: TestClient) -> None:
    assert client.post("/ask", json={"question": ""}).status_code == 422
