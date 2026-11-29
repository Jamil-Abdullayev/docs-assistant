# Docs Assistant

A self-hosted assistant that answers employees' questions from company documents and keeps a shared memory of facts it learns in conversations. It runs entirely on your own hardware with a local model served by [Ollama](https://ollama.com), so no document ever leaves the company network.

I built an assistant like this for a team of about 20 people on a self-hosted DeepSeek model. This repository is a compact version of the same idea, written to show the moving parts clearly.

## How it works

```
                 ┌────────────┐   chunks + embeddings   ┌──────────────┐
 .md .txt .pdf ─▶│  ingest    │────────────────────────▶│              │
                 └────────────┘                         │  SQLite      │
                                                        │  documents   │
                 ┌────────────┐   top-k similar chunks  │  + memory    │
 question ──────▶│  retrieve  │◀────────────────────────│              │
                 └─────┬──────┘                         └──────▲───────┘
                       │ sources                               │
                       ▼                                       │ new fact
                 ┌────────────┐                         ┌──────┴───────┐
                 │  answer    │──── answer + sources ──▶│  learn       │
                 │  (LLM)     │                         │  (LLM)       │
                 └────────────┘                         └──────────────┘
```

1. **Ingest.** A document is split into chunks along paragraph boundaries, each chunk is embedded, and both are stored in SQLite.
2. **Retrieve.** The question is embedded and compared with every stored chunk by cosine similarity.
3. **Answer.** The best chunks are passed to the model as numbered sources. The model must answer only from them and cite them.
4. **Learn.** If the employee's message states a durable fact ("the office moves on 1 March"), the fact is rewritten as one sentence and added to the shared memory. Next time anyone asks, it is retrieved like any other source.

## Design decisions worth a look

| Decision | Where | Why |
|---|---|---|
| The model is not called when retrieval finds nothing relevant | `assistant.py`, `Assistant.ask` | With no sources, a model answers from its training data and sounds just as confident. Returning "not found" without a model call is both safer and faster. |
| Embeddings live in SQLite and search is a NumPy dot product | `store.py` | A company knowledge base is tens of thousands of chunks, not billions. Brute-force search over that takes milliseconds and removes a whole vector database from the deployment. |
| Chunks follow paragraphs and overlap | `chunking.py` | A paragraph is usually one complete thought. The overlap keeps a fact that straddles a boundary retrievable. |
| Memory is deduplicated by similarity, not only by exact text | `Assistant.remember` | People repeat the same fact in different words. Without this the memory fills with near-copies that crowd out other sources. |
| The reasoning block of DeepSeek-R1 is stripped | `llm.py`, `strip_reasoning` | The `<think>` scratchpad is not part of the answer and must not be shown or stored. |
| The model and embedder are protocols | `llm.py` | The whole pipeline is tested with deterministic fakes, so the test suite needs no GPU and no network. |

## Running it

You need Python 3.11+ and Ollama with a chat model and an embedding model:

```bash
ollama pull deepseek-r1:8b
ollama pull nomic-embed-text

pip install -e .
docs-assistant ingest sample-docs/
docs-assistant ask "How many vacation days do I get?"
```

The output looks like this (the wording and the score depend on the models you use):

```
Full-time employees get 24 working days of paid vacation per year [1].
  [1] employee-handbook.md (0.71)
```

Or with Docker, which starts the API and Ollama together:

```bash
docker compose up -d
docker compose exec ollama ollama pull deepseek-r1:8b
docker compose exec ollama ollama pull nomic-embed-text
```

### HTTP API

Start it with `docs-assistant serve`. Interactive documentation is at `/docs`.

| Method | Route | Description |
|---|---|---|
| POST | `/documents` | Upload a `.md`, `.txt` or `.pdf` file |
| GET | `/documents` | List documents and memories |
| DELETE | `/documents/{id}` | Remove a document or a memory |
| POST | `/ask` | Ask a question; returns the answer, its sources and any fact that was remembered |
| POST | `/memory` | Add a fact to the shared memory directly |

```bash
curl -X POST localhost:8000/ask -H "Content-Type: application/json" \
  -d '{"question": "Who approves production deploys?"}'
```

The response has this shape:

```json
{
  "text": "Production deploys are approved by the tech lead after code review [1].",
  "sources": [
    {"number": 1, "name": "engineering-process.md", "kind": "document", "score": 0.68,
     "excerpt": "Every change goes through a merge request in GitLab. Production deploys are approved by…"}
  ],
  "remembered": null
}
```

### Configuration

Set through environment variables.

| Variable | Default | Meaning |
|---|---|---|
| `OLLAMA_URL` | `http://localhost:11434` | Ollama server |
| `CHAT_MODEL` | `deepseek-r1:8b` | Model that writes answers |
| `EMBED_MODEL` | `nomic-embed-text` | Model that embeds text |
| `ASSISTANT_DB` | `data/assistant.db` | SQLite file |
| `TOP_K` | `5` | Sources passed to the model |
| `MIN_SCORE` | `0.35` | Similarity below which a chunk is ignored |
| `AUTO_MEMORY` | `true` | Learn facts from conversations |

## Tests and code quality

```bash
pip install -e ".[dev]"
pytest          # unit and API tests, no model required
ruff check .    # lint
mypy            # strict type checking
```

All three run in GitHub Actions on every push.

## Limitations

- Search is exact and in-memory. Past a few hundred thousand chunks it should move to an approximate index such as sqlite-vec or pgvector.
- There is no per-user access control: everyone who can reach the API sees every document. In production this sits behind the company SSO.
- Answer quality depends on the local model. The retrieval threshold `MIN_SCORE` needs tuning for each embedding model.

## Stack

Python 3.11+, FastAPI, SQLite, NumPy, httpx, Ollama. Tested with pytest, checked with ruff and mypy (strict).
