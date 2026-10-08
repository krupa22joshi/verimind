from dataclasses import dataclass

from app.config import get_settings
from app.schemas import ClaimResult


@dataclass
class Assessment:
    confidence: float
    abstain: bool
    reason: str | None
    weak_claims: list[ClaimResult]


def assess(results: list[ClaimResult], evidence_count: int) -> Assessment:
    """Decide whether the validated answer may be returned as fact."""
    settings = get_settings()

    if evidence_count == 0:
        return Assessment(0.0, True, "No evidence was retrieved for this question.", [])
    if not results:
        return Assessment(
            0.0,
            True,
            "The retrieved documents do not contain an answer to this question.",
            [],
        )

    contradicted = [r for r in results if r.verdict == "CONTRADICTED"]
    supported = [r for r in results if r.verdict == "SUPPORTED"]
    weak = [
        r
        for r in results
        if r.verdict != "SUPPORTED" or r.confidence < settings.claim_confidence_floor
    ]

    # Unsupported and contradicted claims contribute nothing to answer confidence.
    confidence = round(
        sum(r.confidence for r in supported if r.confidence >= settings.claim_confidence_floor)
        / len(results),
        3,
    )
    supported_ratio = len(supported) / len(results)

    if contradicted:
        reason = (
            f"{len(contradicted)} of {len(results)} claims contradict the retrieved "
            "evidence."
        )
    elif supported_ratio < settings.min_supported_ratio:
        reason = (
            f"Only {len(supported)} of {len(results)} claims are grounded in the "
            "retrieved evidence."
        )
    elif confidence < settings.abstain_confidence_floor:
        reason = (
            f"Validation confidence {confidence:.2f} is below the "
            f"{settings.abstain_confidence_floor:.2f} threshold."
        )
    else:
        return Assessment(confidence, False, None, weak)

    return Assessment(confidence, True, reason, weak)
