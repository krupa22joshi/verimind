import hashlib
from functools import lru_cache

import chromadb
from chromadb.utils import embedding_functions

from app.config import get_settings
from app.schemas import Evidence


@lru_cache
def get_embedder() -> embedding_functions.SentenceTransformerEmbeddingFunction:
    return embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=get_settings().embedding_model
    )


@lru_cache
def get_collection() -> chromadb.Collection:
    settings = get_settings()
    client = chromadb.PersistentClient(path=settings.chroma_path)
    return client.get_or_create_collection(
        name=settings.collection_name,
        embedding_function=get_embedder(),
        metadata={"hnsw:space": "cosine"},
    )


def warm_up() -> None:
    """Load the embedding model now so the first question isn't the slow one."""
    get_collection()
    get_embedder()(["warm up"])


def chunk_id(source: str, index: int) -> str:
    digest = hashlib.sha1(f"{source}:{index}".encode()).hexdigest()[:12]
    return f"c_{digest}"


def upsert_chunks(source: str, chunks: list[str]) -> int:
    collection = get_collection()
    collection.upsert(
        ids=[chunk_id(source, i) for i in range(len(chunks))],
        documents=chunks,
        metadatas=[{"source": source, "chunk_index": i} for i in range(len(chunks))],
    )
    return len(chunks)


def search(query: str, top_k: int) -> list[Evidence]:
    collection = get_collection()
    if collection.count() == 0:
        return []
    result = collection.query(
        query_texts=[query],
        n_results=min(top_k, collection.count()),
        include=["documents", "metadatas", "distances"],
    )
    hits = []
    for doc, meta, distance in zip(
        result["documents"][0], result["metadatas"][0], result["distances"][0]
    ):
        hits.append(
            Evidence(
                id=chunk_id(meta["source"], meta["chunk_index"]),
                text=doc,
                source=meta["source"],
                chunk_index=meta["chunk_index"],
                score=round(1.0 - distance, 4),
            )
        )
    return hits


def chunk_count() -> int:
    return get_collection().count()
