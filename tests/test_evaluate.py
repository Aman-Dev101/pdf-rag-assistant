import pytest

from rag.chunking import Chunk
from rag.evaluate import (
    EvalQuestion,
    Outcome,
    evaluate_mode,
    first_relevant_rank,
    load_questions,
    summarize,
)
from rag.store import SearchResult


def sr(doc, page):
    return SearchResult(Chunk(f"{doc}::p{page}::c0", doc, page, "text"), 0.5)


def question(pages=(5,), doc="a.pdf"):
    return EvalQuestion("q1", "?", doc, frozenset(pages), "fact")


def test_rank_counts_only_matching_doc_and_page():
    results = [sr("b.pdf", 5), sr("a.pdf", 4), sr("a.pdf", 5)]
    assert first_relevant_rank(results, question()) == 3


def test_rank_is_none_when_not_retrieved():
    assert first_relevant_rank([sr("a.pdf", 1)], question()) is None


def test_multi_page_answer_matches_any_listed_page():
    assert first_relevant_rank([sr("a.pdf", 6)], question(pages=(5, 6))) == 1


def test_summarize_computes_hit_rates_and_mrr():
    outcomes = [Outcome(question(), rank, []) for rank in (1, 3, None, 2)]
    scores = summarize(outcomes)
    assert scores["hit@1"] == 0.25
    assert scores["hit@3"] == 0.75
    assert scores["hit@5"] == 0.75
    assert scores["mrr@5"] == pytest.approx((1 + 1 / 3 + 1 / 2) / 4)


def test_load_questions_reads_pages_and_unanswerable(tmp_path):
    f = tmp_path / "q.csv"
    f.write_text(
        "id,question,doc,pages,type\n"
        "q1,What is X?,a.pdf,5;6,fact\n"
        "q2,Who won?,,,unanswerable\n",
        encoding="utf-8-sig",
    )
    qs = load_questions(f)
    assert qs[0].pages == frozenset({5, 6})
    assert qs[0].doc == "a.pdf"
    assert qs[1].pages == frozenset()
    assert qs[1].type == "unanswerable"


def test_answerable_question_without_pages_is_rejected(tmp_path):
    f = tmp_path / "q.csv"
    f.write_text("id,question,doc,pages,type\nq1,What is X?,a.pdf,,fact\n", encoding="utf-8")
    with pytest.raises(ValueError, match="q1"):
        load_questions(f)


def test_evaluate_mode_collects_ranks():
    class StubRetriever:
        def search(self, query, k, mode):
            return [sr("a.pdf", 1), sr("a.pdf", 5)]

    outcomes, latency_ms = evaluate_mode(StubRetriever(), [question()], "vector", 5)
    assert outcomes[0].rank == 2
    assert latency_ms >= 0