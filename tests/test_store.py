import pytest

from rag.chunking import Chunk
from rag.store import VectorStore

VECTORS = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]


def make_chunks():
    return [
        Chunk("d.pdf::p1::c0", "d.pdf", 1, "about cats"),
        Chunk("d.pdf::p2::c0", "d.pdf", 2, "about stocks"),
        Chunk("d.pdf::p3::c0", "d.pdf", 3, "about food"),
    ]


@pytest.fixture
def store(tmp_path):
    s = VectorStore(path=tmp_path / "db", collection="test")
    s.add(make_chunks(), VECTORS)
    return s


def test_nearest_chunk_comes_first_with_page_metadata(store):
    results = store.search([0.9, 0.1, 0.0], k=2)
    assert results[0].chunk.text == "about cats"
    assert results[0].chunk.page_number == 1
    assert results[0].score > results[1].score


def test_adding_same_chunks_twice_does_not_duplicate(store):
    store.add(make_chunks(), VECTORS)
    assert store.count() == 3


def test_k_larger_than_collection_is_capped(store):
    assert len(store.search([1.0, 0.0, 0.0], k=10)) == 3


def test_empty_store_returns_no_results(tmp_path):
    empty = VectorStore(path=tmp_path / "db2", collection="empty")
    assert empty.search([1.0, 0.0, 0.0]) == []


def test_mismatched_lengths_raise(tmp_path):
    s = VectorStore(path=tmp_path / "db3", collection="mismatch")
    with pytest.raises(ValueError):
        s.add(make_chunks(), VECTORS[:2])

def test_invalid_collection_name_raises_clear_error(tmp_path):
    with pytest.raises(ValueError, match="collection must be"):
        VectorStore(path=tmp_path / "db4", collection="x")

def test_all_chunks_returns_everything(store):
    ids = {c.chunk_id for c in store.all_chunks()}
    assert ids == {c.chunk_id for c in make_chunks()}