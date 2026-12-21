"""Retrieval evaluation: Hit@k and MRR against a hand-labelled question set."""
from __future__ import annotations

import argparse
import csv
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from rag.embeddings import Embedder
from rag.retrieval import MODES, Reranker, Retriever
from rag.store import SearchResult, VectorStore

KS = (1, 3, 5)
UNANSWERABLE = "unanswerable"


@dataclass(frozen=True)
class EvalQuestion:
    id: str
    question: str
    doc: str
    pages: frozenset[int]
    type: str


@dataclass(frozen=True)
class Outcome:
    question: EvalQuestion
    rank: int | None  # rank of the first relevant chunk; None if it was not retrieved
    top_pages: list[str]


def load_questions(path: str | Path) -> list[EvalQuestion]:
    questions: list[EvalQuestion] = []
    with open(path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            qid = (row.get("id") or "").strip()
            qtype = (row.get("type") or "").strip()
            doc = (row.get("doc") or "").strip()
            pages_text = (row.get("pages") or "").strip()
            try:
                pages = frozenset(int(p) for p in pages_text.replace(",", ";").split(";") if p.strip())
            except ValueError:
                raise ValueError(f"Question {qid}: pages must be numbers like 5 or 5;6") from None
            if qtype != UNANSWERABLE and (not doc or not pages):
                raise ValueError(f"Question {qid}: answerable questions need a doc and at least one page")
            questions.append(EvalQuestion(qid, (row.get("question") or "").strip(), doc, pages, qtype))
    return questions


def first_relevant_rank(results: list[SearchResult], question: EvalQuestion) -> int | None:
    for rank, r in enumerate(results, start=1):
        if r.chunk.doc_name == question.doc and r.chunk.page_number in question.pages:
            return rank
    return None


def summarize(outcomes: list[Outcome], ks: tuple[int, ...] = KS) -> dict[str, float]:
    n = len(outcomes)
    row = {
        f"hit@{k}": sum(1 for o in outcomes if o.rank is not None and o.rank <= k) / n for k in ks
    }
    row[f"mrr@{max(ks)}"] = sum(1 / o.rank for o in outcomes if o.rank is not None) / n
    return row


def by_type(outcomes: list[Outcome], k: int = 3) -> dict[str, float]:
    groups: dict[str, list[Outcome]] = defaultdict(list)
    for o in outcomes:
        groups[o.question.type or "other"].append(o)
    return {
        t: sum(1 for o in group if o.rank is not None and o.rank <= k) / len(group)
        for t, group in groups.items()
    }


def evaluate_mode(
    retriever: Retriever, questions: list[EvalQuestion], mode: str, k: int = max(KS)
) -> tuple[list[Outcome], float]:
    outcomes: list[Outcome] = []
    started = time.perf_counter()
    for q in questions:
        results = retriever.search(q.question, k=k, mode=mode)
        top = [f"{r.chunk.doc_name} p.{r.chunk.page_number}" for r in results[:3]]
        outcomes.append(Outcome(q, first_relevant_rank(results, q), top))
    latency_ms = (time.perf_counter() - started) * 1000 / len(questions)
    return outcomes, latency_ms


def markdown_table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate retrieval quality")
    parser.add_argument("questions", help="CSV file, e.g. eval/questions.csv")
    parser.add_argument("--db", default="chroma_db")
    parser.add_argument("--collection", default="default")
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument("--misses", choices=MODES, default="hybrid_rerank",
                        help="list the questions this mode got wrong")
    parser.add_argument("--out", help="also write the tables to this markdown file")
    args = parser.parse_args()

    all_questions = load_questions(args.questions)
    questions = [q for q in all_questions if q.type != UNANSWERABLE]
    if not questions:
        raise SystemExit("No answerable questions found.")

    store = VectorStore(args.db, args.collection)
    if store.count() == 0:
        raise SystemExit("The collection is empty. Index your PDFs first (python -m rag.cli index ...).")
    retriever = Retriever(store, Embedder(), Reranker() if "hybrid_rerank" in args.modes else None)

    results: dict[str, tuple[list[Outcome], float]] = {}
    for mode in args.modes:
        print(f"Running {mode} ...", flush=True)
        results[mode] = evaluate_mode(retriever, questions, mode)

    header = ["mode", *[f"hit@{k}" for k in KS], f"mrr@{max(KS)}", "ms/query"]
    rows = []
    for mode, (outcomes, latency) in results.items():
        scores = summarize(outcomes)
        rows.append([mode, *[f"{v:.2f}" for v in scores.values()], f"{latency:.0f}"])

    type_scores = {mode: by_type(outcomes) for mode, (outcomes, _) in results.items()}
    types = sorted({q.type or "other" for q in questions})
    counts = {t: sum(1 for q in questions if (q.type or "other") == t) for t in types}
    type_rows = [
        [f"{t} ({counts[t]})", *[f"{type_scores[m][t]:.2f}" for m in args.modes]] for t in types
    ]

    report = "\n".join(
        [
            f"Questions evaluated: {len(questions)} answerable "
            f"({len(all_questions) - len(questions)} unanswerable skipped); "
            f"{store.count()} chunks indexed",
            "",
            markdown_table(header, rows),
            "",
            "hit@3 by question type:",
            "",
            markdown_table(["type (n)", *args.modes], type_rows),
        ]
    )
    print("\n" + report)
    if args.out:
        Path(args.out).write_text(report + "\n", encoding="utf-8")

    miss_mode = args.misses if args.misses in results else args.modes[0]
    misses = [o for o in results[miss_mode][0] if o.rank is None]
    print(f"\nMisses for {miss_mode} (right page not in top {max(KS)}): {len(misses)}")
    for o in misses:
        q = o.question
        print(f"- {q.id} [{q.type}] {q.question}")
        print(f"    expected: {q.doc} p.{sorted(q.pages)}   got: {', '.join(o.top_pages)}")


if __name__ == "__main__":
    main()