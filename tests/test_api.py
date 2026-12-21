import pytest
from fastapi.testclient import TestClient

from rag.api import app, get_service
from rag.generate import Answer, Citation


class FakeService:
    def documents(self):
        return ["a.pdf"]

    def add_pdf_bytes(self, filename, data):
        if not data.startswith(b"%PDF-"):
            raise ValueError("That file is not a PDF.")
        return 3

    def ask(self, question):
        return Answer("Eight heads [1].", [Citation(1, "a.pdf", 5, "some text")], True)


@pytest.fixture
def client():
    app.dependency_overrides[get_service] = lambda: FakeService()
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_list_documents(client):
    assert client.get("/documents").json() == {"documents": ["a.pdf"]}


def test_upload_pdf(client):
    files = {"file": ("a.pdf", b"%PDF-1.4 fake", "application/pdf")}
    response = client.post("/documents", files=files)
    assert response.status_code == 200
    assert response.json() == {"document": "a.pdf", "chunks": 3}


def test_upload_non_pdf_returns_400(client):
    files = {"file": ("a.pdf", b"hello", "application/pdf")}
    response = client.post("/documents", files=files)
    assert response.status_code == 400
    assert "not a PDF" in response.json()["detail"]


def test_ask_returns_answer_and_page_citations(client):
    response = client.post("/ask", json={"question": "How many heads?"})
    body = response.json()
    assert response.status_code == 200
    assert body["grounded"] is True
    assert body["citations"][0]["page_number"] == 5


def test_empty_question_is_rejected(client):
    assert client.post("/ask", json={"question": ""}).status_code == 422