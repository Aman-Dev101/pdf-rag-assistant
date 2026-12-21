"""Retrieval: vector, BM25, hybrid (RRF) and cross-encoder reranking."""
from __future__ import annotations

import re
from collections import defaultdict

from rank_bm25 import BM25Okapi

from rag.chunking import Chunk
from rag.embeddings import Embedder
from rag.store import SearchResult, VectorStore

MODES = ("vector", "bm25", "hybrid", "hybrid_rerank")
DEFAULT_RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def reciprocal_rank_fusion(rankings: list[list[Chunk]], k: int = 60) -> list[tuple[Chunk, float]]:
    """Merge several ranked lists: a chunk scores 1/(k+rank) in each list it appears in."""
    scores: dict[str, float] = defaultdict(float)
    by_id: dict[str, Chunk] = {}
    for ranking in rankings:
        for rank, chunk in enumerate(ranking, start=1):
            scores[chunk.chunk_id] += 1.0 / (k + rank)
            by_id[chunk.chunk_id] = chunk
    fused = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    return [(by_id[chunk_id], score) for chunk_id, score in fused]


class BM25Index:
    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        self._bm25 = BM25Okapi([tokenize(c.text) for c in chunks]) if chunks else None

    def search(self, query: str, k: int) -> list[SearchResult]:
        if self._bm25 is None:
            return []
        scores = self._bm25.get_scores(tokenize(query))
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [SearchResult(self.chunks[i], float(scores[i])) for i in order if scores[i] > 0]


class Reranker:
    def __init__(self, model_name: str = DEFAULT_RERANKER) -> None:
        self.model_name = model_name
        self._model = None

    @property
    def model(self):
        if self._model is None:  # load lazily
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name, device="cpu")
        return self._model

    def rerank(self, query: str, results: list[SearchResult], k: int) -> list[SearchResult]:
        if not results:
            return []
        scores = self.model.predict([(query, r.chunk.text) for r in results])
        ranked = sorted(zip(results, scores), key=lambda pair: pair[1], reverse=True)[:k]
        return [SearchResult(r.chunk, float(score)) for r, score in ranked]


class Retriever:
    def __init__(
        self,
        store: VectorStore,
        embedder: Embedder,
        reranker: Reranker | None = None,
        candidates: int = 20,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.reranker = reranker
        self.candidates = candidates  # how many chunks each retriever contributes
        self._bm25: BM25Index | None = None

    @property
    def bm25(self) -> BM25Index:
        if self._bm25 is None:
            self._bm25 = BM25Index(self.store.all_chunks())
        return self._bm25

    def refresh_index(self) -> None:
        """Call after adding new documents so BM25 sees them."""
        self._bm25 = None

    def search(self, query: str, k: int = 5, mode: str = "hybrid_rerank") -> list[SearchResult]:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if mode == "vector":
            return self.store.search(self.embedder.embed_query(query), k)
        if mode == "bm25":
            return self.bm25.search(query, k)

        n = max(self.candidates, k)
        vector_hits = self.store.search(self.embedder.embed_query(query), n)
        keyword_hits = self.bm25.search(query, n)
        fused = reciprocal_rank_fusion(
            [[r.chunk for r in vector_hits], [r.chunk for r in keyword_hits]]
        )
        fused_results = [SearchResult(chunk, score) for chunk, score in fused]
        if mode == "hybrid":
            return fused_results[:k]

        if self.reranker is None:
            raise ValueError("hybrid_rerank mode needs a reranker")
        return self.reranker.rerank(query, fused_results[:n], k)