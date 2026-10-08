from typing import Literal

from pydantic import BaseModel, Field

Verdict = Literal["SUPPORTED", "CONTRADICTED", "UNSUPPORTED"]


class Evidence(BaseModel):
    id: str
    text: str
    source: str
    chunk_index: int
    score: float


class Plan(BaseModel):
    sub_questions: list[str]
    answerable_from_corpus: bool
    reasoning: str


class Draft(BaseModel):
    answer: str
    cited_evidence_ids: list[str]


class Claim(BaseModel):
    id: str
    text: str
    cited_evidence_ids: list[str]


class ClaimSet(BaseModel):
    claims: list[Claim]


class ClaimVerdict(BaseModel):
    claim_id: str
    verdict: Verdict
    confidence: float
    rationale: str
    contradicting_evidence_ids: list[str]


class ValidationReport(BaseModel):
    verdicts: list[ClaimVerdict]


class ClaimResult(BaseModel):
    id: str
    text: str
    verdict: Verdict
    confidence: float
    rationale: str
    cited_evidence_ids: list[str]
    contradicting_evidence_ids: list[str]


class AnswerResponse(BaseModel):
    question: str
    answer: str
    abstained: bool
    abstention_reason: str | None
    confidence: float
    sub_questions: list[str]
    claims: list[ClaimResult]
    evidence: list[Evidence]
    refinement_rounds: int
    trace: list[str]


class AskRequest(BaseModel):
    question: str = Field(min_length=3)
    top_k: int | None = None


class IngestRequest(BaseModel):
    documents: list["IngestDocument"]


class IngestDocument(BaseModel):
    source: str
    text: str


class IngestResponse(BaseModel):
    documents_ingested: int
    chunks_written: int


class HealthResponse(BaseModel):
    status: Literal["ok"]
    collection: str
    chunk_count: int


IngestRequest.model_rebuild()
