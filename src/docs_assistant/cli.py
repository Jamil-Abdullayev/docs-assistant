from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .assistant import SUPPORTED_SUFFIXES, Assistant
from .config import Settings
from .llm import OllamaClient
from .store import Store


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="docs-assistant", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    ingest = commands.add_parser("ingest", help="add a file or a folder of files")
    ingest.add_argument("path", type=Path)

    ask = commands.add_parser("ask", help="ask a question")
    ask.add_argument("question")

    remember = commands.add_parser("remember", help="add a fact to the shared memory")
    remember.add_argument("fact")

    serve = commands.add_parser("serve", help="run the HTTP API")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)

    args = parser.parse_args(argv)

    if args.command == "serve":
        import uvicorn

        uvicorn.run("docs_assistant.api:create_app", factory=True, host=args.host, port=args.port)
        return 0

    settings = Settings.from_env()
    ollama = OllamaClient(settings.ollama_url, settings.chat_model, settings.embed_model)
    assistant = Assistant(Store(settings.database_path), ollama, ollama, settings)

    if args.command == "ingest":
        return _ingest(assistant, args.path)

    if args.command == "remember":
        print("Stored." if assistant.remember(args.fact) else "Already known.")
        return 0

    answer = assistant.ask(args.question)
    print(answer.text)
    for source in answer.sources:
        print(f"  [{source.number}] {source.name} ({source.score:.2f})")
    if answer.remembered:
        print(f"  Remembered: {answer.remembered}")
    return 0


def _ingest(assistant: Assistant, path: Path) -> int:
    if not path.exists():
        print(f"{path} does not exist", file=sys.stderr)
        return 1

    files = (
        sorted(p for p in path.rglob("*") if p.suffix.lower() in SUPPORTED_SUFFIXES)
        if path.is_dir()
        else [path]
    )

    for file in files:
        try:
            added = assistant.ingest_file(file)
        except ValueError as error:
            print(f"skipped  {file.name}: {error}")
            continue
        print(f"{'added  ' if added else 'known  '}  {file.name}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
