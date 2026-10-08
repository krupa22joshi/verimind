from app.config import get_settings
from app.llm import structured_call
from app.schemas import Plan

SYSTEM = """You are the planning agent in a retrieval-augmented question answering \
system. You decompose a user question into the minimal set of self-contained \
sub-questions whose answers together answer the original question.

Rules:
- Each sub-question must be answerable on its own and phrased for semantic search \
over a document corpus (keyword-rich, no pronouns, no references to "the above").
- Do not invent sub-questions about topics the user did not ask about.
- If the question is already atomic, return it unchanged as a single sub-question.
- Set answerable_from_corpus to false only when the question asks for something no \
document corpus could supply: real-time data, personal opinion, or arithmetic on \
values the user never provided."""


def plan(question: str) -> Plan:
    settings = get_settings()
    prompt = (
        f"User question:\n{question}\n\n"
        f"Produce at most {settings.max_subquestions} sub-questions."
    )
    result = structured_call(
        model=settings.planner_model,
        system=SYSTEM,
        prompt=prompt,
        output_model=Plan,
        effort="low",
    )
    result.sub_questions = result.sub_questions[: settings.max_subquestions] or [question]
    return result
