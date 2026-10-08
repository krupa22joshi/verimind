from app.rag.store import search
from app.schemas import Evidence


def retrieve(queries: list[str], top_k: int) -> list[Evidence]:
    """Fan retrieval across sub-questions, then fuse by reciprocal rank."""
    fused: dict[str, Evidence] = {}
    scores: dict[str, float] = {}

    for query in queries:
        for rank, hit in enumerate(search(query, top_k)):
            fused.setdefault(hit.id, hit)
            scores[hit.id] = scores.get(hit.id, 0.0) + 1.0 / (60 + rank)

    ranked = sorted(fused.values(), key=lambda e: scores[e.id], reverse=True)
    return ranked[:top_k]
