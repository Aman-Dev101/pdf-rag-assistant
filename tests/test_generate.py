import pytest

from rag.chunking import Chunk
from rag.generate import (
    NOT_FOUND,
    OpenAICompatLLM,
    answer_question,
    build_context,
    extract_citation_numbers,
)
from rag.store import SearchResult


def result(i, text, page):
    return SearchResult(Chunk(f"d.pdf::p{page}::c{i}", "d.pdf", page, text), 0.5)


RESULTS = [
    result(0, "The dropout rate is 0.1.", 4),
    result(1, "Label smoothing of value 0.1 was used.", 8),
    result(2, "The Adam optimizer was used.", 7),
]


class FakeLLM:
    def __init__(self, reply):
        self.reply = reply
        self.calls = []

    def complete(self, system, user):
        self.calls.append((system, user))
        return self.reply


def test_build_context_numbers_excerpts_and_shows_page():
    context = build_context(RESULTS)
    assert "[1] (d.pdf, p. 4)" in context
    assert "[2] (d.pdf, p. 8)" in context
    assert "The Adam optimizer was used." in context


def test_extract_citation_numbers_handles_formats_and_ignores_invalid():
    assert extract_citation_numbers("A [1] B [2][3] C [1, 3] D [9]", 3) == [1, 2, 3]


def test_answer_maps_citations_to_real_pages():
    answer = answer_question("What label smoothing?", RESULTS, FakeLLM("Label smoothing of 0.1 was used [2]."))
    assert answer.grounded
    assert [(c.number, c.page_number) for c in answer.citations] == [(2, 8)]


def test_question_and_excerpts_are_sent_to_the_llm():
    llm = FakeLLM("Adam [3].")
    answer_question("What optimizer?", RESULTS, llm)
    system, user = llm.calls[0]
    assert "What optimizer?" in user
    assert "The Adam optimizer was used." in user
    assert NOT_FOUND in system


def test_invented_citation_is_not_grounded():
    answer = answer_question("q", RESULTS, FakeLLM("It is 42 [7]."))
    assert not answer.grounded
    assert answer.citations == []


def test_not_found_reply_is_passed_through():
    answer = answer_question("q", RESULTS, FakeLLM(NOT_FOUND))
    assert answer.text == NOT_FOUND
    assert answer.grounded
    assert answer.citations == []


def test_no_results_skips_the_llm_call():
    class MustNotBeCalled:
        def complete(self, system, user):
            raise AssertionError("LLM must not be called without excerpts")

    assert answer_question("q", [], MustNotBeCalled()).text == NOT_FOUND


def test_llm_requires_settings(monkeypatch):
    for name in ("LLM_API_KEY", "LLM_BASE_URL", "LLM_MODEL"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(RuntimeError, match="LLM_API_KEY"):
        OpenAICompatLLM()


def test_extract_handles_fullwidth_and_dagger_citations():
    assert extract_citation_numbers("A 【2】 B 【1†L5-L9】", 3) == [2, 1]


def test_answer_with_fullwidth_brackets_is_grounded_and_normalized():
    answer = answer_question("q", RESULTS, FakeLLM("Eight heads 【2】."))
    assert answer.grounded
    assert answer.text == "Eight heads [2]."
    assert answer.citations[0].page_number == 8