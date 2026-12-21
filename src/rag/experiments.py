"""Chunking experiments: re-index with several settings and compare retrieval quality."""
from __future__ import annotations

import argparse
from pathlib import Path

from rag.chunking import ChunkConfig, chunk_pages
from rag.embeddings import Embedder
from rag.evaluate import KS, UNANSWERABLE, evaluate_mode, load_questions, markdown_table, summarize
from rag.ingest import Page, load_pdf
from rag.retrieval import MODES, Reranker, Retriever
from rag.store import VectorStore

DEFAULT_CONFIGS = ["200:0", "200:50", "500:0", "500:100", "1000:0", "1000:200"]


def parse_config(text: str) -> ChunkConfig:
    parts = text.split(":")
    if len(parts) != 2 or not all(p.isdigit() for p in parts):
        raise ValueError(f"Bad config '{text}'. Use size:overlap, for example 500:100")
    return ChunkConfig(int(parts[0]), int(parts[1]))


def collection_name(config: ChunkConfig) -> str:
    return f"cs{config.chunk_size}_ov{config.overlap}"


def build_collection(
    pdf_pages: list[list[Page]], config: ChunkConfig, db: str | Path, embedder: Embedder
) -> tuple[VectorStore, int, float]:
    """Index every PDF with this chunk config. Reuses an existing index of the same size."""
    chunks = [chunk for pages in pdf_pages for chunk in chunk_pages(pages, config)]
    if not chunks:
        raise ValueError("No chunks were produced")
    store = VectorStore(db, collection_name(config))
    if store.count() == len(chunks):
        print(f"  reusing existing index {collection_name(config)}")
    else:
        store.add(chunks, embedder.embed_documents([c.text for c in chunks]))
    avg_chars = sum(len(c.text) for c in chunks) / len(chunks)
    return store, len(chunks), avg_chars


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare chunking settings")
    parser.add_argument("--questions", default="eval/questions.csv")
    parser.add_argument("--pdf-dir", default="data/sample_pdfs")
    parser.add_argument("--db", default="chroma_experiments")
    parser.add_argument("--configs", nargs="+", default=DEFAULT_CONFIGS, help="size:overlap pairs")
    parser.add_argument("--modes", nargs="+", choices=MODES, default=["vector", "hybrid"])
    parser.add_argument("--out", default="eval/chunking_results.md")
    args = parser.parse_args()

    configs = [parse_config(c) for c in args.configs]
    questions = [q for q in load_questions(args.questions) if q.type != UNANSWERABLE]
    pdf_paths = sorted(Path(args.pdf_dir).glob("*.pdf"))
    if not pdf_paths or not questions:
        raise SystemExit("Need PDFs in --pdf-dir and answerable questions in --questions.")

    print(f"Loading {len(pdf_paths)} PDFs ...")
    pdf_pages = [load_pdf(p) for p in pdf_paths]
    embedder = Embedder()
    reranker = Reranker() if "hybrid_rerank" in args.modes else None

    header = [
        "chunk size", "overlap", "chunks", "avg chars", "mode",
        *[f"hit@{k}" for k in KS], f"mrr@{max(KS)}", "ms/query",
    ]
    rows: list[list[str]] = []
    for config in configs:
        print(f"\nChunk size {config.chunk_size}, overlap {config.overlap}")
        store, n_chunks, avg_chars = build_collection(pdf_pages, config, args.db, embedder)
        retriever = Retriever(store, embedder, reranker)
        for mode in args.modes:
            outcomes, latency = evaluate_mode(retriever, questions, mode)
            scores = summarize(outcomes)
            rows.append(
                [
                    str(config.chunk_size), str(config.overlap), str(n_chunks), f"{avg_chars:.0f}",
                    mode, *[f"{v:.2f}" for v in scores.values()], f"{latency:.0f}",
                ]
            )
            print(f"  {mode}: hit@3={scores['hit@3']:.2f}  mrr@5={scores['mrr@5']:.2f}")

    report = (
        f"{len(questions)} answerable questions, {len(pdf_paths)} PDFs, top-5 chunks per query\n\n"
        + markdown_table(header, rows)
    )
    print("\n" + report)
    Path(args.out).write_text(report + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()