"""Embeddings: turn text into vectors with a small CPU-friendly model."""
from __future__ import annotations

from sentence_transformers import SentenceTransformer

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"
# bge models work best when *queries* (not documents) get this instruction prefix.
DEFAULT_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Embedder:
    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        query_prefix: str = DEFAULT_QUERY_PREFIX,
        batch_size: int = 32,
    ) -> None:
        self.model_name = model_name
        self.query_prefix = query_prefix
        self.batch_size = batch_size
        self._model: SentenceTransformer | None = None

    @property
    def model(self) -> SentenceTransformer:
        if self._model is None:  # load lazily so importing this module stays fast
            self._model = SentenceTransformer(self.model_name, device="cpu")
        return self._model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors = self.model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=len(texts) > 50,
        )
        return vectors.tolist()

    def embed_query(self, query: str) -> list[float]:
        vector = self.model.encode(self.query_prefix + query, normalize_embeddings=True)
        return vector.tolist()