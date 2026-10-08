"""Index a directory of .md/.txt files into ChromaDB.

Usage: python -m scripts.load_corpus ../data/sample_docs
"""

import sys
from pathlib import Path

from app.rag.ingest import ingest_directory
from app.rag.store import chunk_count


def main() -> None:
    directory = Path(sys.argv[1] if len(sys.argv) > 1 else "../data/sample_docs")
    if not directory.is_dir():
        raise SystemExit(f"Not a directory: {directory}")

    documents, chunks = ingest_directory(directory)
    print(f"Indexed {documents} document(s), {chunks} chunk(s).")
    print(f"Collection now holds {chunk_count()} chunk(s).")


if __name__ == "__main__":
    main()
