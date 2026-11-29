from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from docs_assistant.assistant import NOT_FOUND, Assistant
from docs_assistant.config import Settings
from docs_assistant.store import Store

from .conftest import FakeChat, FakeEmbedder

HANDBOOK = """\
Employees get 24 vacation days per year.

The office is open from 9:00 to 19:00 on working days.

Production deploys go out through GitLab CI after code review.
"""


def test_answers_from_the_most_relevant_source(assistant: Assistant, chat: FakeChat) -> None:
    assistant.ingest_text("handbook.md", HANDBOOK)
    chat.answer = "Employees get 24 vacation days per year [1]."

    answer = assistant.ask("How many vacation days do employees get?")

    assert answer.text == "Employees get 24 vacation days per year [1]."
    assert answer.sources[0].name == "handbook.md"
    assert "24 vacation days" in answer.sources[0].excerpt

    ((system, user),) = chat.answer_calls
    assert user == "How many vacation days do employees get?"
    assert "[1] (handbook.md)" in system
    assert "24 vacation days" in system


def test_the_model_is_not_called_when_nothing_relevant_is_found(
    assistant: Assistant, chat: FakeChat
) -> None:
    assistant.ingest_text("handbook.md", HANDBOOK)

    answer = assistant.ask("Which quantum computer should we buy?")

    assert answer.text == NOT_FOUND
    assert answer.sources == []
    assert chat.answer_calls == []


def test_the_same_document_is_not_ingested_twice(assistant: Assistant, store: Store) -> None:
    assert assistant.ingest_text("handbook.md", HANDBOOK) is not None
    assert assistant.ingest_text("copy-of-handbook.md", HANDBOOK) is None

    assert len(store.documents()) == 1


def test_empty_documents_are_rejected(assistant: Assistant) -> None:
    with pytest.raises(ValueError):
        assistant.ingest_text("empty.md", "   ")


def test_text_and_markdown_files_are_ingested(assistant: Assistant, tmp_path: Path) -> None:
    path = tmp_path / "policy.md"
    path.write_text(HANDBOOK, encoding="utf-8")

    assert assistant.ingest_file(path) is not None
    assert assistant.ask("When is the office open?").sources[0].name == "policy.md"


def test_unsupported_files_are_rejected(assistant: Assistant, tmp_path: Path) -> None:
    path = tmp_path / "archive.zip"
    path.write_bytes(b"PK")

    with pytest.raises(ValueError, match="unsupported file type"):
        assistant.ingest_file(path)


def test_a_fact_from_a_conversation_is_remembered_and_used_later(
    assistant: Assistant, chat: FakeChat
) -> None:
    chat.memory = "The office moves to the Port Baku tower on 1 March."

    first = assistant.ask("Heads up: the office moves to the Port Baku tower on 1 March.")

    assert first.remembered == "The office moves to the Port Baku tower on 1 March."

    chat.memory = "NONE"
    second = assistant.ask("Which tower does the office move to in March?")

    assert second.sources[0].kind == "memory"
    assert "Port Baku" in second.sources[0].excerpt
    assert second.remembered is None


def test_questions_and_small_talk_are_not_remembered(
    assistant: Assistant, chat: FakeChat, store: Store
) -> None:
    chat.memory = "NONE."

    answer = assistant.ask("Good morning, how are you?")

    assert answer.remembered is None
    assert store.documents() == []


def test_a_fact_that_is_already_known_is_not_stored_again(
    assistant: Assistant, store: Store
) -> None:
    assert assistant.remember("Standup is at 10:30 every working day.") is True
    assert assistant.remember("Standup is at 10:30  every working day.") is False
    assert assistant.remember("Standup is every working day at 10:30.") is False

    assert len(store.documents()) == 1


def test_memory_extraction_can_be_switched_off(
    store: Store, chat: FakeChat, settings: Settings
) -> None:
    assistant = Assistant(store, FakeEmbedder(), chat, replace(settings, auto_memory=False))

    answer = assistant.ask("The office moves to the Port Baku tower on 1 March.")

    assert answer.remembered is None
    assert chat.memory_calls == []


def test_only_the_best_chunks_are_sent_to_the_model(
    store: Store, chat: FakeChat, settings: Settings
) -> None:
    assistant = Assistant(store, FakeEmbedder(), chat, replace(settings, top_k=2))
    for number in range(5):
        assistant.ingest_text(f"note-{number}.md", f"Vacation policy note {number} about days off.")

    answer = assistant.ask("vacation policy days")

    assert len(answer.sources) == 2
    assert "[3]" not in chat.answer_calls[0][0]
