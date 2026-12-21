import pytest

from rag.chunking import ChunkConfig
from rag.experiments import build_collection, collection_name, parse_config
from rag.ingest import Page

TEXT = " ".join(f"Sentence {i} is here." for i in range(30))


class CountingEmbedder:
    def __init__(self):
        self.calls = 0

    def embed_documents(self, texts):
        self.calls += 1
        return [[1.0, 0.0, 0.0] for _ in texts]


def test_parse_config():
    config = parse_config("500:100")
    assert (config.chunk_size, config.overlap) == (500, 100)


@pytest.mark.parametrize("bad", ["500", "a:b", "500:100:5", "500:-1"])
def test_parse_config_rejects_bad_input(bad):
    with pytest.raises(ValueError):
        parse_config(bad)


def test_collection_name_is_valid_for_chroma():
    assert collection_name(ChunkConfig(200, 50)) == "cs200_ov50"


def test_build_collection_indexes_once_and_reuses(tmp_path):
    pages = [[Page("a.pdf", 1, TEXT), Page("a.pdf", 2, TEXT)]]
    embedder = CountingEmbedder()
    config = ChunkConfig(100, 20)

    store, n_chunks, avg_chars = build_collection(pages, config, tmp_path / "db", embedder)
    assert store.count() == n_chunks
    assert n_chunks > 2
    assert 0 < avg_chars <= 100

    build_collection(pages, config, tmp_path / "db", embedder)
    assert embedder.calls == 1  # second call reused the index