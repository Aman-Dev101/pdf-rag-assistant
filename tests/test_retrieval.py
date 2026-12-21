import pytest

from rag.chunking import Chunk
from rag.retrieval import BM25Index, Retriever, reciprocal_rank_fusion, tokenize
from rag.store import VectorStore


def chunk(i, text, page=1):
    return Chunk(f"d.pdf::p{page}::c{i}", "d.pdf", page, text)


CORPUS = [
    chunk(0, "The encoder is a stack of six identical layers."),
    chunk(1, "The model reached a BLEU score of 28.4 on translation."),
    chunk(2, "Label smoothing of value 0.1 was used during training."),
    chunk(3, "Dropout was applied to the output of each sub-layer."),
    chunk(4, "Attention maps a query and key-value pairs to an output."),
]


def test_tokenize_lowercases_and_splits():
    assert tokenize("Hello, World-42!") == ["hello", "world", "42"]


def test_rrf_rewards_chunks_found_by_both_rankers():
    a, b, c, d = (chunk(i, t) for i, t in enumerate("abcd"))
    fused = reciprocal_rank_fusion([[a, b, c], [c, a, d]])
    assert [x.chunk_id for x, _ in fused] == [a.chunk_id, c.chunk_id, b.chunk_id, d.chunk_id]


def test_bm25_finds_exact_keyword():
    top = BM25Index(CORPUS).search("BLEU score", k=3)[0]
    assert top.chunk.chunk_id == CORPUS[1].chunk_id


def test_bm25_returns_nothing_when_no_word_matches():
    assert BM25Index(CORPUS).search("zebra", k=3) == []


def test_bm25_on_empty_corpus():
    assert BM25Index([]).search("anything", k=3) == []


class FakeEmbedder:
    def embed_query(self, query):
        return [1.0, 0.0, 0.0]  # always "looks like" the cat chunk


class ReverseReranker:
    def rerank(self, query, results, k):
        return list(reversed(results))[:k]


@pytest.fixture
def retriever(tmp_path):
    chunks = [
        chunk(0, "cats purr softly"),
        chunk(1, "stocks fell sharply today"),
        chunk(2, "the food was tasty"),
    ]
    store = VectorStore(path=tmp_path / "db", collection="retrieval")
    store.add(chunks, [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    return Retriever(store, FakeEmbedder(), ReverseReranker())


def test_vector_and_bm25_disagree_but_hybrid_keeps_both(retriever):
    vec = retriever.search("stocks", k=1, mode="vector")
    kw = retriever.search("stocks", k=1, mode="bm25")
    hybrid = retriever.search("stocks", k=2, mode="hybrid")
    assert vec[0].chunk.text == "cats purr softly"
    assert kw[0].chunk.text == "stocks fell sharply today"
    assert {r.chunk.text for r in hybrid} == {"cats purr softly", "stocks fell sharply today"}


def test_reranker_output_is_used(retriever):
    hybrid = retriever.search("stocks", k=3, mode="hybrid")
    reranked = retriever.search("stocks", k=3, mode="hybrid_rerank")
    assert [r.chunk.chunk_id for r in reranked] == [r.chunk.chunk_id for r in reversed(hybrid)]


def test_hybrid_rerank_without_reranker_raises(retriever):
    retriever.reranker = None
    with pytest.raises(ValueError):
        retriever.search("stocks", mode="hybrid_rerank")


def test_unknown_mode_raises(retriever):
    with pytest.raises(ValueError):
        retriever.search("stocks", mode="magic")