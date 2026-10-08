from fastapi import APIRouter, HTTPException

from app.config import get_settings
from app.graph import answer_question
from app.rag import store
from app.rag.ingest import ingest_text
from app.schemas import (
    AnswerResponse,
    AskRequest,
    HealthResponse,
    IngestRequest,
    IngestResponse,
)

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    settings = get_settings()
    return HealthResponse(
        status="ok",
        collection=settings.collection_name,
        chunk_count=store.chunk_count(),
    )


@router.post("/ingest", response_model=IngestResponse)
def ingest(request: IngestRequest) -> IngestResponse:
    if not request.documents:
        raise HTTPException(status_code=400, detail="No documents supplied.")
    chunks = sum(ingest_text(doc.source, doc.text) for doc in request.documents)
    return IngestResponse(documents_ingested=len(request.documents), chunks_written=chunks)


@router.post("/ask", response_model=AnswerResponse)
def ask(request: AskRequest) -> AnswerResponse:
    return answer_question(request.question, request.top_k)
