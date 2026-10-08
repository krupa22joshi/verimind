from app.agents.common import format_evidence
from app.config import get_settings
from app.llm import structured_call
from app.schemas import ClaimSet, Draft, Evidence

DRAFT_SYSTEM = """You are the drafting agent in a retrieval-augmented question \
answering system. You answer strictly from the evidence passages provided.

Rules:
- Every factual sentence must be traceable to a passage. Cite inline with the \
bracketed evidence id, e.g. "Sepsis bundles must start within one hour [c_4f1a2b]."
- Never use outside knowledge, even when you are confident it is correct.
- If the evidence does not cover part of the question, say so plainly in the answer \
rather than filling the gap.
- No preamble, no restatement of the question. Answer directly.
- cited_evidence_ids must list exactly the ids you cited in the answer text."""

CLAIM_SYSTEM = """You decompose a drafted answer into atomic, independently \
checkable claims.

Rules:
- One assertion per claim. Split conjunctions and multi-part sentences.
- Each claim must be self-contained: resolve pronouns and elided subjects using the \
answer's context so the claim reads correctly on its own.
- Copy the evidence ids the answer cited for that assertion into \
cited_evidence_ids. Use an empty list when the answer cited nothing for it.
- Ignore hedges, transitions, and sentences that assert nothing (e.g. "The evidence \
does not address dosing.")."""


def draft_answer(question: str, evidence: list[Evidence]) -> Draft:
    settings = get_settings()
    prompt = (
        f"Question:\n{question}\n\n"
        f"Evidence passages:\n{format_evidence(evidence)}\n\n"
        "Write the answer."
    )
    return structured_call(
        model=settings.generator_model,
        system=DRAFT_SYSTEM,
        prompt=prompt,
        output_model=Draft,
        effort="high",
    )


def extract_claims(question: str, draft: Draft) -> ClaimSet:
    settings = get_settings()
    prompt = (
        f"Question:\n{question}\n\nDrafted answer:\n{draft.answer}\n\n"
        "Decompose the answer into atomic claims. Number claim ids k1, k2, k3, ..."
    )
    return structured_call(
        model=settings.generator_model,
        system=CLAIM_SYSTEM,
        prompt=prompt,
        output_model=ClaimSet,
        effort="medium",
    )
