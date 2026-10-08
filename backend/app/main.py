from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.routes import router
from app.llm import LLMError, MissingCredentials
from app.rag import store


@asynccontextmanager
async def lifespan(app: FastAPI):
    store.warm_up()
    yield


app = FastAPI(
    title="VeriMind",
    description="Multi-agent RAG with a self-validation layer and controlled abstention.",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)


@app.exception_handler(MissingCredentials)
async def missing_credentials(request: Request, exc: MissingCredentials):
    return JSONResponse(status_code=503, content={"detail": str(exc)})


@app.exception_handler(LLMError)
async def llm_error(request: Request, exc: LLMError):
    return JSONResponse(status_code=exc.status_code, content={"detail": str(exc)})
