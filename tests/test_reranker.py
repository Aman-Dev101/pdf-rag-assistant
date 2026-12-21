import pytest

from rag.chunking import Chunk
from rag.retrieval import Reranker
from rag.store import SearchResult

pytestmark = pytest.mark.slow


def test_reranker_puts_relevant_chunk_first():
    good = SearchResult(Chunk("a", "d.pdf", 1, "The Transformer uses 8 parallel attention heads."), 0.0)
    bad = SearchResult(Chunk("b", "d.pdf", 2, "The weather in Paris is rainy in November."), 0.0)
    ranked = Reranker().rerank("How many attention heads does the Transformer use?", [bad, good], k=2)
    assert ranked[0].chunk.chunk_id == "a"