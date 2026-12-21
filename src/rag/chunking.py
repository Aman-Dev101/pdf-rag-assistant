"""Chunking: split pages into overlapping, sentence-aware chunks that remember their page."""
from __future__ import annotations

import argparse
import re
from dataclasses import dataclass

from rag.ingest import Page, load_pdf


@dataclass(frozen=True)
class ChunkConfig:
    chunk_size: int = 500  # max characters per chunk
    overlap: int = 100  # max characters repeated between consecutive chunks

    def __post_init__(self) -> None:
        if self.chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if not 0 <= self.overlap < self.chunk_size:
            raise ValueError("overlap must be >= 0 and smaller than chunk_size")


@dataclass(frozen=True)
class Chunk:
    chunk_id: str  # stable, e.g. "attention.pdf::p3::c1"
    doc_name: str
    page_number: int
    text: str


_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def _length(units: list[str]) -> int:
    return len(" ".join(units))


def _split_long(sentence: str, size: int) -> list[str]:
    """Break a sentence longer than `size` into word-boundary pieces."""
    pieces: list[str] = []
    current = ""
    for word in sentence.split():
        if len(word) > size:  # giant token such as a URL: hard cut
            if current:
                pieces.append(current)
                current = ""
            pieces.extend(word[i : i + size] for i in range(0, len(word), size))
            continue
        candidate = f"{current} {word}".strip()
        if len(candidate) > size:
            pieces.append(current)
            current = word
        else:
            current = candidate
    if current:
        pieces.append(current)
    return pieces


def _overlap_tail(units: list[str], overlap: int) -> list[str]:
    """Trailing units of the previous chunk that fit within `overlap` characters."""
    tail: list[str] = []
    for unit in reversed(units):
        if _length([unit] + tail) > overlap:
            break
        tail.insert(0, unit)
    return tail


def split_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    units: list[str] = []
    for sentence in _SENTENCE_END.split(text):
        sentence = sentence.strip()
        if not sentence:
            continue
        units.extend([sentence] if len(sentence) <= chunk_size else _split_long(sentence, chunk_size))

    chunks: list[str] = []
    current: list[str] = []
    for unit in units:
        if current and _length(current + [unit]) > chunk_size:
            chunks.append(" ".join(current))
            current = _overlap_tail(current, overlap)
            while current and _length(current + [unit]) > chunk_size:
                current.pop(0)  # overlap must never push the chunk over the limit
        current.append(unit)
    if current:
        chunks.append(" ".join(current))
    return chunks


def chunk_pages(pages: list[Page], config: ChunkConfig | None = None) -> list[Chunk]:
    config = config or ChunkConfig()
    chunks: list[Chunk] = []
    for page in pages:
        for i, text in enumerate(split_text(page.text, config.chunk_size, config.overlap)):
            chunks.append(
                Chunk(
                    chunk_id=f"{page.doc_name}::p{page.page_number}::c{i}",
                    doc_name=page.doc_name,
                    page_number=page.page_number,
                    text=text,
                )
            )
    return chunks


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preview chunking of a PDF")
    parser.add_argument("pdf")
    parser.add_argument("--size", type=int, default=500)
    parser.add_argument("--overlap", type=int, default=100)
    args = parser.parse_args()

    chunks = chunk_pages(load_pdf(args.pdf), ChunkConfig(args.size, args.overlap))
    lengths = [len(c.text) for c in chunks]
    print(f"{len(chunks)} chunks | avg {sum(lengths) / len(lengths):.0f} chars | max {max(lengths)}")
    for c in chunks[:3]:
        print(f"\n--- {c.chunk_id} ({len(c.text)} chars) ---\n{c.text}")