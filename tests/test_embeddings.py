import math

import pytest

from rag.embeddings import Embedder

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def embedder():
    return Embedder()


def test_vectors_have_expected_size_and_unit_length(embedder):
    vec = embedder.embed_documents(["hello world"])[0]
    assert len(vec) == 384
    assert math.sqrt(sum(x * x for x in vec)) == pytest.approx(1.0, abs=1e-3)


def test_related_text_is_closer_than_unrelated(embedder):
    docs = embedder.embed_documents(["A cat is resting on the rug.", "Stock markets fell sharply today."])
    query = embedder.embed_query("feline sleeping on a carpet")
    sims = [sum(q * d for q, d in zip(query, doc)) for doc in docs]
    assert sims[0] > sims[1]