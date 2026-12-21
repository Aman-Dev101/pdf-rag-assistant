import pymupdf
import pytest

from rag.ingest import clean_text, load_pdf


def make_pdf(path, page_texts):
    doc = pymupdf.open()
    for text in page_texts:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
    doc.save(path)
    doc.close()

def test_page_numbers_are_one_based(tmp_path):
    f = tmp_path / "a.pdf"
    make_pdf(f, ["first page", "second page"])
    pages = load_pdf(f)
    assert [p.page_number for p in pages] == [1, 2]
    assert pages[1].text == "second page"


def test_blank_pages_are_skipped_but_numbering_is_kept(tmp_path):
    f = tmp_path / "b.pdf"
    make_pdf(f, ["one", "", "three"])
    pages = load_pdf(f)
    assert [p.page_number for p in pages] == [1, 3]


def test_hyphenated_line_breaks_are_rejoined():
    assert clean_text("retriev-\nal works") == "retrieval works"


def test_pdf_without_text_raises(tmp_path):
    f = tmp_path / "c.pdf"
    make_pdf(f, [""])
    with pytest.raises(ValueError):
        load_pdf(f)