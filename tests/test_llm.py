from __future__ import annotations

import json

import httpx

from docs_assistant.llm import OllamaClient, strip_reasoning


def test_reasoning_block_is_removed() -> None:
    raw = "<think>\nThe user asks about vacation.\nSource 1 says 24.\n</think>\n\n24 days [1]."

    assert strip_reasoning(raw) == "24 days [1]."


def test_text_without_reasoning_is_untouched() -> None:
    assert strip_reasoning("  24 days [1].  ") == "24 days [1]."


def client_with(handler: httpx.MockTransport) -> OllamaClient:
    return OllamaClient(
        "http://ollama.test", "deepseek-r1:8b", "nomic-embed-text", transport=handler
    )


def test_embed_sends_all_texts_in_one_request() -> None:
    requests: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append({"path": request.url.path, **json.loads(request.content)})
        return httpx.Response(200, json={"embeddings": [[0.1, 0.2], [0.3, 0.4]]})

    vectors = client_with(httpx.MockTransport(handler)).embed(["first", "second"])

    assert vectors == [[0.1, 0.2], [0.3, 0.4]]
    assert requests == [
        {"path": "/api/embed", "model": "nomic-embed-text", "input": ["first", "second"]}
    ]


def test_embed_skips_the_request_when_there_is_nothing_to_embed() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("no request expected")

    assert client_with(httpx.MockTransport(handler)).embed([]) == []


def test_complete_returns_the_answer_without_reasoning() -> None:
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(json.loads(request.content))
        return httpx.Response(
            200, json={"message": {"role": "assistant", "content": "<think>hm</think>Done."}}
        )

    answer = client_with(httpx.MockTransport(handler)).complete("system prompt", "user question")

    assert answer == "Done."
    assert seen["model"] == "deepseek-r1:8b"
    assert seen["stream"] is False
    assert seen["options"] == {"temperature": 0}
    assert seen["messages"] == [
        {"role": "system", "content": "system prompt"},
        {"role": "user", "content": "user question"},
    ]
