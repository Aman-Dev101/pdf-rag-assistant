import pymupdf
import pytest

from rag.service import RagService


class FakeEmbedder:
    def embed_documents(self, texts):
        return [[1.0, 0.0, 0.0] for _ in texts]

    def embed_query(self, query):
        return [1.0, 0.0, 0.0]


class FakeLLM:
    def complete(self, system, user):
        return "Eight heads [1]."


def make_pdf_bytes(*page_texts):
    doc = pymupdf.open()
    for text in page_texts:
        doc.new_page().insert_text((72, 72), text)
    data = doc.tobytes()
    doc.close()
    return data


@pytest.fixture
def service(tmp_path):
    return RagService(FakeEmbedder(), FakeLLM(), db_path=tmp_path / "db", collection="svc_test")


def test_upload_indexes_and_lists_the_document(service):
    n = service.add_pdf_bytes("paper.pdf", make_pdf_bytes("Intro text.", "The model uses eight heads."))
    assert n >= 2
    assert service.documents() == ["paper.pdf"]


def test_ask_returns_answer_with_page_citation(service):
    pdf = make_pdf_bytes(
        "Intro about nothing.",
        "Related work on training data.",
        "The model uses eight heads.",
        "Conclusion and future directions.",
    )
    service.add_pdf_bytes("paper.pdf", pdf)
    answer = service.ask("How many heads?")
    assert answer.grounded
    assert answer.citations[0].doc_name == "paper.pdf"
    assert answer.citations[0].page_number == 3


def test_non_pdf_is_rejected(service):
    with pytest.raises(ValueError, match="not a PDF"):
        service.add_pdf_bytes("notes.pdf", b"just some text")


def test_oversized_upload_is_rejected(tmp_path):
    small = RagService(FakeEmbedder(), FakeLLM(), db_path=tmp_path / "db", collection="small_test", max_upload_mb=0.0001)
    with pytest.raises(ValueError, match="too large"):
        small.add_pdf_bytes("big.pdf", make_pdf_bytes("x" * 500))


def test_empty_question_is_rejected(service):
    with pytest.raises(ValueError):
        service.ask("   ")


def test_folder_parts_are_removed_from_uploaded_file_name(service):
    service.add_pdf_bytes("../../evil/paper.pdf", make_pdf_bytes("Some text here."))
    assert service.documents() == ["paper.pdf"]