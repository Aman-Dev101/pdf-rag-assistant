"""Vector store: ChromaDB wrapper that keeps page metadata with every chunk."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import chromadb
import re

from rag.chunking import Chunk


@dataclass(frozen=True)
class SearchResult:
    chunk: Chunk
    score: float  # cosine similarity, higher is better


class VectorStore:
    def __init__(self, path: str | Path = "chroma_db", collection: str = "default") -> None:
         if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]{1,510}[a-zA-Z0-9]", collection):
            raise ValueError(
                "collection must be 3-512 characters (letters, digits, . _ -) "
                "and start and end with a letter or digit"
         )
         self._client = chromadb.PersistentClient(path=str(path))
         self._collection = self._client.get_or_create_collection(
            name=collection, metadata={"hnsw:space": "cosine"}
        )

    def add(self, chunks: list[Chunk], embeddings: list[list[float]], batch_size: int = 256) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length")
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            self._collection.upsert(  # upsert = re-indexing never duplicates
                ids=[c.chunk_id for c in batch],
                embeddings=embeddings[start : start + batch_size],
                documents=[c.text for c in batch],
                metadatas=[{"doc_name": c.doc_name, "page_number": c.page_number} for c in batch],
            )

    def search(self, query_embedding: list[float], k: int = 5) -> list[SearchResult]:
        total = self._collection.count()
        if total == 0:
            return []
        res = self._collection.query(query_embeddings=[query_embedding], n_results=min(k, total))
        results: list[SearchResult] = []
        for chunk_id, text, meta, dist in zip(
            res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]
        ):
            chunk = Chunk(chunk_id, meta["doc_name"], int(meta["page_number"]), text)
            results.append(SearchResult(chunk=chunk, score=1.0 - dist))  # distance -> similarity
        return results

    def count(self) -> int:
        return self._collection.count()
    def all_chunks(self) -> list[Chunk]:
        res = self._collection.get(include=["documents", "metadatas"])
        chunks = [
            Chunk(chunk_id, meta["doc_name"], int(meta["page_number"]), text)
            for chunk_id, text, meta in zip(res["ids"], res["documents"], res["metadatas"])
        ]
        return sorted(chunks, key=lambda c: c.chunk_id)     # deterministic order
    def doc_names(self) -> list[str]:
        res = self._collection.get(include=["metadatas"])
        return sorted({meta["doc_name"] for meta in res["metadatas"]})    