"""Command line tool: index a PDF, search it, compare retrieval modes, ask questions."""
from __future__ import annotations

import argparse

from dotenv import load_dotenv

from rag.chunking import ChunkConfig, chunk_pages
from rag.embeddings import Embedder
from rag.generate import OpenAICompatLLM, answer_question
from rag.ingest import load_pdf
from rag.retrieval import MODES, Reranker, Retriever
from rag.store import VectorStore


def build_retriever(args: argparse.Namespace, with_reranker: bool) -> Retriever:
    store = VectorStore(args.db, args.collection)
    return Retriever(store, Embedder(), Reranker() if with_reranker else None)


def cmd_index(args: argparse.Namespace) -> None:
    pages = load_pdf(args.pdf)
    chunks = chunk_pages(pages, ChunkConfig(args.size, args.overlap))
    store = VectorStore(args.db, args.collection)
    store.add(chunks, Embedder().embed_documents([c.text for c in chunks]))
    print(f"Indexed {len(chunks)} chunks from {pages[0].doc_name}. Collection holds {store.count()} chunks.")


def cmd_search(args: argparse.Namespace) -> None:
    retriever = build_retriever(args, with_reranker=args.mode == "hybrid_rerank")
    results = retriever.search(args.query, k=args.k, mode=args.mode)
    for rank, r in enumerate(results, start=1):
        print(f"\n#{rank}  score={r.score:.3f}  {r.chunk.doc_name}  p.{r.chunk.page_number}")
        print(r.chunk.text[: args.chars])


def cmd_compare(args: argparse.Namespace) -> None:
    retriever = build_retriever(args, with_reranker=True)
    for mode in MODES:
        print(f"\n=== {mode} ===")
        for rank, r in enumerate(retriever.search(args.query, k=args.k, mode=mode), start=1):
            print(f"#{rank} p.{r.chunk.page_number:<3} {r.chunk.text[:90]}")


def cmd_ask(args: argparse.Namespace) -> None:
    retriever = build_retriever(args, with_reranker=args.mode == "hybrid_rerank")
    results = retriever.search(args.question, k=args.k, mode=args.mode)
    try:
        answer = answer_question(args.question, results, OpenAICompatLLM())
    except Exception as exc:  # bad key, network, rate limit...
        raise SystemExit(f"LLM call failed: {exc}")

    print(f"\n{answer.text}\n")
    if not answer.grounded:
        print("WARNING: no verifiable citation in this answer - treat it with caution.\n")
    for c in answer.citations:
        print(f"  [{c.number}] {c.doc_name}, p. {c.page_number}: {c.snippet[:150]}...")


def main() -> None:
    load_dotenv()  # reads the LLM settings from .env
    parser = argparse.ArgumentParser(prog="rag")
    parser.add_argument("--db", default="chroma_db")
    parser.add_argument("--collection", default="default")
    sub = parser.add_subparsers(dest="command", required=True)

    p_index = sub.add_parser("index", help="Index a PDF")
    p_index.add_argument("pdf")
    p_index.add_argument("--size", type=int, default=500)
    p_index.add_argument("--overlap", type=int, default=100)
    p_index.set_defaults(func=cmd_index)

    p_search = sub.add_parser("search", help="Search the index")
    p_search.add_argument("query")
    p_search.add_argument("-k", type=int, default=5)
    p_search.add_argument("--mode", choices=MODES, default="hybrid_rerank")
    p_search.add_argument("--chars", type=int, default=300, help="characters of each chunk to print")
    p_search.set_defaults(func=cmd_search)

    p_compare = sub.add_parser("compare", help="Show top results for every mode")
    p_compare.add_argument("query")
    p_compare.add_argument("-k", type=int, default=3)
    p_compare.set_defaults(func=cmd_compare)

    p_ask = sub.add_parser("ask", help="Ask a question and get a cited answer")
    p_ask.add_argument("question")
    p_ask.add_argument("-k", type=int, default=5)
    p_ask.add_argument("--mode", choices=MODES, default="hybrid_rerank")
    p_ask.set_defaults(func=cmd_ask)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()