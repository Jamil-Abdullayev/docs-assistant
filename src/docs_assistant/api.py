from __future__ import annotations

import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, UploadFile
from pydantic import BaseModel, Field

from .assistant import SUPPORTED_SUFFIXES, Assistant, read_file
from .config import Settings
from .llm import OllamaClient
from .store import Store


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


class Fact(BaseModel):
    fact: str = Field(min_length=1, max_length=1000)


def create_app(assistant: Assistant | None = None, store: Store | None = None) -> FastAPI:
    """Build the HTTP API. Dependencies can be passed in, which is how the tests run it."""
    if assistant is None or store is None:
        settings = Settings.from_env()
        store = Store(settings.database_path)
        ollama = OllamaClient(settings.ollama_url, settings.chat_model, settings.embed_model)
        assistant = Assistant(store, ollama, ollama, settings)

    app = FastAPI(title="Docs Assistant", version="0.1.0")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/documents")
    def list_documents() -> list[dict[str, Any]]:
        return [asdict(document) for document in store.documents()]

    @app.post("/documents", status_code=201)
    async def upload_document(file: UploadFile) -> dict[str, Any]:
        name = Path(file.filename or "upload").name
        suffix = Path(name).suffix.lower()
        if suffix not in SUPPORTED_SUFFIXES:
            supported = ", ".join(sorted(SUPPORTED_SUFFIXES))
            raise HTTPException(415, f"Supported file types: {supported}")

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / f"upload{suffix}"
            path.write_bytes(await file.read())
            try:
                document_id = assistant.ingest_text(name, read_file(path))
            except (ValueError, UnicodeDecodeError) as error:
                raise HTTPException(422, str(error)) from error

        if document_id is None:
            raise HTTPException(409, "This exact document is already in the knowledge base.")
        return {"id": document_id, "name": name}

    @app.delete("/documents/{document_id}", status_code=204)
    def delete_document(document_id: int) -> None:
        if not store.delete(document_id):
            raise HTTPException(404, "Document not found.")

    @app.post("/ask")
    def ask(body: Question) -> dict[str, Any]:
        return asdict(assistant.ask(body.question))

    @app.post("/memory", status_code=201)
    def remember(body: Fact) -> dict[str, bool]:
        return {"stored": assistant.remember(body.fact)}

    return app
