"""Service layer: one place that wires ingestion, indexing, retrieval and generation."""
from __future__ import annotations

import tempfile
from pathlib import Path

from rag.chunking import ChunkConfig, chunk_pages
from rag.embeddings import Embedder
from rag.generate import LLM, Answer, answer_question
from rag.ingest import load_pdf
from rag.retrieval import Retriever
from rag.store import VectorStore

DEFAULT_CHUNKS = ChunkConfig(500, 100)  # best setting from the chunking experiments
DEFAULT_MODE = "hybrid"  # best quality/speed trade-off in the retrieval evaluation


class RagService:
    def __init__(
        self,
        embedder: Embedder,
        llm: LLM | None = None,
        db_path: str | Path = "chroma_db",
        collection: str = "default",
        chunk_config: ChunkConfig = DEFAULT_CHUNKS,
        mode: str = DEFAULT_MODE,
        top_k: int = 5,
        max_upload_mb: float = 20,
    ) -> None:
        self.embedder = embedder
        self.llm = llm
        self.store = VectorStore(db_path, collection)
        self.retriever = Retriever(self.store, embedder)
        self.chunk_config = chunk_config
        self.mode = mode
        self.top_k = top_k
        self.max_upload_mb = max_upload_mb

    def add_pdf(self, path: str | Path) -> int:
        pages = load_pdf(path)
        chunks = chunk_pages(pages, self.chunk_config)
        self.store.add(chunks, self.embedder.embed_documents([c.text for c in chunks]))
        self.retriever.refresh_index()  # so keyword search sees the new document
        return len(chunks)

    def add_pdf_bytes(self, filename: str, data: bytes) -> int:
        if len(data) > self.max_upload_mb * 1024 * 1024:
            raise ValueError(f"File is too large (limit {self.max_upload_mb:g} MB).")
        if not data.startswith(b"%PDF-"):
            raise ValueError("That file is not a PDF.")
        safe_name = Path(filename).name or "upload.pdf"  # drop any folder parts
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / safe_name
            path.write_bytes(data)
            return self.add_pdf(path)

    def documents(self) -> list[str]:
        return self.store.doc_names()
   


    def ask(self, question: str) -> Answer:
         if self.llm is None:
             raise RuntimeError("This service has no LLM configured.")
         question = question.strip()
         if not question:
            raise ValueError("Please type a question.")
         results = self.retriever.search(question, k=self.top_k, mode=self.mode)
         return answer_question(question, results, self.llm)