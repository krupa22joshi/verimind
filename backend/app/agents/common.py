from app.schemas import Evidence


def format_evidence(evidence: list[Evidence]) -> str:
    if not evidence:
        return "(no evidence retrieved)"
    return "\n\n".join(
        f"[{item.id}] (source: {item.source}, chunk {item.chunk_index})\n{item.text}"
        for item in evidence
    )


def clamp(value: float) -> float:
    return max(0.0, min(1.0, value))
