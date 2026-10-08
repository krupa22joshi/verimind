from functools import lru_cache
from typing import TypedDict

from langgraph.graph import END, StateGraph

from app.agents import arbiter, generator, planner, retriever, validator
from app.config import get_settings
from app.schemas import (
    AnswerResponse,
    Claim,
    ClaimResult,
    ClaimVerdict,
    Evidence,
    Plan,
)

ABSTENTION_TEXT = (
    "I can't answer this from the indexed documents with enough confidence to "
    "present it as fact."
)


class State(TypedDict, total=False):
    question: str
    top_k: int
    plan: Plan
    queries: list[str]
    evidence: list[Evidence]
    answer: str
    claims: list[Claim]
    verdicts: list[ClaimVerdict]
    results: list[ClaimResult]
    assessment: arbiter.Assessment
    refinement_rounds: int
    trace: list[str]


def _plan_node(state: State) -> State:
    result = planner.plan(state["question"])
    trace = [f"planner: {len(result.sub_questions)} sub-question(s)"]
    if not result.answerable_from_corpus:
        trace.append("planner: flagged as not answerable from a document corpus")
    return {
        "plan": result,
        "queries": result.sub_questions,
        "refinement_rounds": 0,
        "trace": trace,
    }


def _retrieve_node(state: State) -> State:
    evidence = retriever.retrieve(state["queries"], state["top_k"])
    return {
        "evidence": evidence,
        "trace": state["trace"] + [f"retriever: {len(evidence)} passage(s)"],
    }


def _generate_node(state: State) -> State:
    draft = generator.draft_answer(state["question"], state["evidence"])
    claim_set = generator.extract_claims(state["question"], draft)
    return {
        "answer": draft.answer,
        "claims": claim_set.claims,
        "trace": state["trace"] + [f"generator: {len(claim_set.claims)} claim(s)"],
    }


def _validate_node(state: State) -> State:
    report = validator.validate_claims(state["claims"], state["evidence"])
    by_id = {verdict.claim_id: verdict for verdict in report.verdicts}

    results = []
    for claim in state["claims"]:
        verdict = by_id.get(claim.id)
        results.append(
            ClaimResult(
                id=claim.id,
                text=claim.text,
                verdict=verdict.verdict if verdict else "UNSUPPORTED",
                confidence=verdict.confidence if verdict else 0.0,
                rationale=(
                    verdict.rationale if verdict else "Validator returned no verdict."
                ),
                cited_evidence_ids=claim.cited_evidence_ids,
                contradicting_evidence_ids=(
                    verdict.contradicting_evidence_ids if verdict else []
                ),
            )
        )

    assessment = arbiter.assess(results, len(state["evidence"]))
    verdict_counts = {
        name: sum(1 for r in results if r.verdict == name)
        for name in ("SUPPORTED", "CONTRADICTED", "UNSUPPORTED")
    }
    summary = ", ".join(f"{count} {name.lower()}" for name, count in verdict_counts.items())

    return {
        "verdicts": report.verdicts,
        "results": results,
        "assessment": assessment,
        "trace": state["trace"] + [f"validator: {summary}"],
    }


def _refine_node(state: State) -> State:
    """Re-retrieve using the claims validation could not ground."""
    rounds = state["refinement_rounds"] + 1
    queries = [claim.text for claim in state["assessment"].weak_claims] or state["queries"]
    return {
        "queries": state["plan"].sub_questions + queries,
        "refinement_rounds": rounds,
        "trace": state["trace"]
        + [f"refiner: round {rounds}, re-querying on {len(queries)} weak claim(s)"],
    }


def _should_refine(state: State) -> str:
    settings = get_settings()
    if not state["assessment"].abstain:
        return "accept"
    if state["refinement_rounds"] >= settings.max_refinement_rounds:
        return "accept"
    if not state["assessment"].weak_claims:
        return "accept"
    return "refine"


@lru_cache
def build_graph():
    graph = StateGraph(State)
    graph.add_node("plan", _plan_node)
    graph.add_node("retrieve", _retrieve_node)
    graph.add_node("generate", _generate_node)
    graph.add_node("validate", _validate_node)
    graph.add_node("refine", _refine_node)

    graph.set_entry_point("plan")
    graph.add_edge("plan", "retrieve")
    graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", "validate")
    graph.add_conditional_edges(
        "validate", _should_refine, {"refine": "refine", "accept": END}
    )
    graph.add_edge("refine", "retrieve")
    return graph.compile()


def answer_question(question: str, top_k: int | None = None) -> AnswerResponse:
    settings = get_settings()
    state = build_graph().invoke(
        {"question": question, "top_k": top_k or settings.top_k}
    )
    assessment: arbiter.Assessment = state["assessment"]

    return AnswerResponse(
        question=question,
        answer=ABSTENTION_TEXT if assessment.abstain else state["answer"],
        abstained=assessment.abstain,
        abstention_reason=assessment.reason,
        confidence=assessment.confidence,
        sub_questions=state["plan"].sub_questions,
        claims=state["results"],
        evidence=state["evidence"],
        refinement_rounds=state["refinement_rounds"],
        trace=state["trace"],
    )
