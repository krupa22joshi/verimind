from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import get_settings
from app.rag.store import upsert_chunks


def _splitter() -> RecursiveCharacterTextSplitter:
    settings = get_settings()
    return RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )


def ingest_text(source: str, text: str) -> int:
    chunks = _splitter().split_text(text)
    return upsert_chunks(source, chunks)


def ingest_directory(directory: Path) -> tuple[int, int]:
    documents = 0
    chunks = 0
    for path in sorted(directory.rglob("*")):
        if path.suffix.lower() not in {".md", ".txt"}:
            continue
        chunks += ingest_text(path.name, path.read_text(encoding="utf-8"))
        documents += 1
    return documents, chunks
