"""HTTP API: upload PDFs and ask questions. Interactive docs are served at /docs."""
from __future__ import annotations

import logging
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, UploadFile
from pydantic import BaseModel, Field

from rag.embeddings import Embedder
from rag.generate import OpenAICompatLLM
from rag.service import RagService

logger = logging.getLogger(__name__)
app = FastAPI(title="PDF RAG Assistant", version="0.1.0")


@lru_cache(maxsize=1)
def get_service() -> RagService:
    load_dotenv()
    return RagService(Embedder(), OpenAICompatLLM())


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)


class CitationOut(BaseModel):
    number: int
    doc_name: str
    page_number: int
    snippet: str


class AskResponse(BaseModel):
    answer: str
    grounded: bool
    citations: list[CitationOut]


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/documents")
def list_documents(service: RagService = Depends(get_service)) -> dict[str, list[str]]:
    return {"documents": service.documents()}


@app.post("/documents")
def upload_document(file: UploadFile, service: RagService = Depends(get_service)) -> dict:
    name = Path(file.filename or "upload.pdf").name
    try:
        chunks = service.add_pdf_bytes(name, file.file.read())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    return {"document": name, "chunks": chunks}


@app.post("/ask", response_model=AskResponse)
def ask(body: AskRequest, service: RagService = Depends(get_service)) -> AskResponse:
    try:
        answer = service.ask(body.question)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    except Exception:
        logger.exception("Question failed")
        raise HTTPException(status_code=502, detail="The language model call failed. Try again in a minute.") from None
    return AskResponse(
        answer=answer.text,
        grounded=answer.grounded,
        citations=[CitationOut(**asdict(c)) for c in answer.citations],
    )