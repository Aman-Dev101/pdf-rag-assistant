"""PDF ingestion: extract clean text page by page, keeping page numbers."""
from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path

import pymupdf  # PyMuPDF


@dataclass(frozen=True)
class Page:
    doc_name: str
    page_number: int  # 1-based, matches what the PDF viewer shows
    text: str


def clean_text(text: str) -> str:
    """Normalize text extracted from a PDF page."""
    text = text.replace("\x00", "")
    # Re-join words split by a hyphen at a line break: "retriev-\nal" -> "retrieval"
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    # Single newlines inside a paragraph become spaces; blank lines stay
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_pdf(path: str | Path) -> list[Page]:
    """Return one Page per PDF page that has extractable text."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)

    pages: list[Page] = []
    with pymupdf.open(path) as doc:
        for number, page in enumerate(doc, start=1):
            text = clean_text(page.get_text("text"))
            if text:
                pages.append(Page(doc_name=path.name, page_number=number, text=text))
    if not pages:
        raise ValueError(
            f"No extractable text in {path.name}. It may be a scanned PDF (OCR is not supported)."
        )
    return pages


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preview PDF extraction")
    parser.add_argument("pdf", help="Path to a PDF file")
    args = parser.parse_args()

    pages = load_pdf(args.pdf)
    print(f"{pages[0].doc_name}: {len(pages)} pages with text")
    for p in pages[:3]:
        print(f"\n--- page {p.page_number} ({len(p.text)} chars) ---")
        print(p.text[:300])