import re

import pytest

from rag.chunking import ChunkConfig, chunk_pages, split_text
from rag.ingest import Page

TEXT = " ".join(f"Sentence {i} is here." for i in range(20))


def test_chunks_never_exceed_chunk_size():
    chunks = split_text(TEXT, 60, 25)
    assert all(len(c) <= 60 for c in chunks)


def test_without_overlap_nothing_is_lost_or_duplicated():
    chunks = split_text(TEXT, 60, 0)
    assert " ".join(chunks) == TEXT


def test_overlap_repeats_last_sentence_of_previous_chunk():
    chunks = split_text(TEXT, 60, 25)
    assert len(chunks) > 2
    for a, b in zip(chunks, chunks[1:]):
        last_sentence = re.split(r"(?<=\.)\s+", a)[-1]
        assert b.startswith(last_sentence)
    assert chunks[0].startswith("Sentence 0")
    assert chunks[-1].endswith("Sentence 19 is here.")


def test_very_long_sentence_is_split_on_words():
    chunks = split_text("word " * 100, 50, 0)
    assert len(chunks) > 1
    assert all(len(c) <= 50 for c in chunks)


def test_giant_token_is_hard_cut():
    chunks = split_text("x" * 120, 50, 0)
    assert [len(c) for c in chunks] == [50, 50, 20]


def test_page_metadata_is_preserved():
    chunks = chunk_pages([Page("doc.pdf", 7, TEXT)], ChunkConfig(60, 25))
    assert all(c.page_number == 7 and c.doc_name == "doc.pdf" for c in chunks)


def test_chunk_ids_are_unique_and_stable():
    pages = [Page("a.pdf", 1, TEXT), Page("a.pdf", 2, TEXT)]
    first = [c.chunk_id for c in chunk_pages(pages, ChunkConfig(60, 25))]
    second = [c.chunk_id for c in chunk_pages(pages, ChunkConfig(60, 25))]
    assert len(first) == len(set(first))
    assert first == second


def test_invalid_config_raises():
    with pytest.raises(ValueError):
        ChunkConfig(chunk_size=100, overlap=100)
    with pytest.raises(ValueError):
        ChunkConfig(chunk_size=0)