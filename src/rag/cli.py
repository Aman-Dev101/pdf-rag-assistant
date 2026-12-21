"""Command line tool: index a PDF, then search it."""
from __future__ import annotations

import argparse

from rag.chunking import ChunkConfig, chunk_pages
from rag.embeddings import Embedder
from rag.ingest import load_pdf
from rag.store import VectorStore


def cmd_index(args: argparse.Namespace) -> None:
    pages = load_pdf(args.pdf)
    chunks = chunk_pages(pages, ChunkConfig(args.size, args.overlap))
    store = VectorStore(args.db, args.collection)
    store.add(chunks, Embedder().embed_documents([c.text for c in chunks]))
    print(f"Indexed {len(chunks)} chunks from {pages[0].doc_name}. Collection holds {store.count()} chunks.")


def cmd_search(args: argparse.Namespace) -> None:
    store = VectorStore(args.db, args.collection)
    results = store.search(Embedder().embed_query(args.query), k=args.k)
    for rank, r in enumerate(results, start=1):
        print(f"\n#{rank}  score={r.score:.3f}  {r.chunk.doc_name}  p.{r.chunk.page_number}")
        print(r.chunk.text[:300])


def main() -> None:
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
    p_search.set_defaults(func=cmd_search)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()