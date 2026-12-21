---
title: PDF RAG Assistant
emoji: 📚
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# PDF RAG Assistant

![CI](https://github.com/Aman-Dev101/pdf-rag-assistant/actions/workflows/ci.yml/badge.svg)

Chat with PDFs and get answers that **cite the exact pages** they came from. Retrieval quality is **measured** on a hand-labelled question set, and the chunking settings were chosen by experiment.

**Live demo:** https://huggingface.co/spaces/YOUR_HF_USERNAME/pdf-rag-assistant
*(The free Space sleeps when idle, so the first load can take a minute.)*

![Screenshot](docs/screenshot.png)

## Highlights

- **Verified page citations:** the LLM cites excerpt numbers like `[2]`, and the code maps them to real pages. An invented citation is flagged, not trusted.
- **Hybrid retrieval:** vector search (bge-small) plus BM25 keyword search, merged with reciprocal rank fusion. An optional cross-encoder reranker is included.
- **Says "I couldn't find this"** when the PDF doesn't contain the answer.
- **Evaluated:** 40 hand-labelled questions over 5 papers, scored with Hit@k and MRR.
- **Chunking experiments:** 6 chunk-size and overlap settings compared on the same questions.
- **Engineering:** FastAPI backend, Streamlit UI, Docker, GitHub Actions CI (lint, tests, image smoke test), ruff, pytest.
- **Provider-agnostic LLM:** any OpenAI-compatible API (Groq, Gemini, OpenRouter, Ollama), configured in `.env`.

## How it works

```mermaid
flowchart LR
  PDF --> Ingest[Extract text per page] --> Chunk[Sentence-aware chunks with page metadata] --> Embed[bge-small embeddings] --> DB[(ChromaDB)]
  Q[Question] --> Vec[Vector search]
  Q --> BM[BM25 search]
  DB --> Vec
  DB --> BM
  Vec --> RRF[Reciprocal rank fusion]
  BM --> RRF
  RRF --> LLM[LLM answers from numbered excerpts]
  LLM --> Check[Code maps citations to real pages]
  Check --> A[Answer with page citations]
```

## Results

Evaluation set: 40 answerable questions (plus 4 unanswerable) over 5 arXiv papers (Attention Is All You Need, BERT, RAG, LoRA, DPR), written by hand with the answer's page number as the label. 812 chunks (size 500, overlap 100). Top-5 chunks per query. One question is worth 2.5 percentage points, so small gaps are noise.

### Retrieval modes

| mode | hit@1 | hit@3 | hit@5 | mrr@5 | ms/query |
|---|---|---|---|---|---|
| vector | 0.55 | 0.82 | 0.90 | 0.69 | 84 |
| bm25 | 0.55 | 0.75 | 0.82 | 0.65 | 7 |
| **hybrid (default)** | **0.68** | **0.85** | 0.88 | **0.76** | 34 |
| hybrid + rerank | 0.60 | 0.85 | 0.88 | 0.71 | 887 |

hit@3 by question type (n): concept (6) 1.00 for vector, hybrid and rerank; fact (20) 0.80 vector, 0.90 hybrid; keyword (5) 0.80 for all; multi-page (4) 1.00 for all; paraphrase (5) 0.60 vector, 0.40 hybrid.

### Chunking comparison (hybrid)

| chunk size | overlap | chunks | avg chars | hit@1 | hit@3 | hit@5 | mrr@5 |
|---|---|---|---|---|---|---|---|
| 200 | 0 | 2027 | 152 | 0.53 | 0.80 | 0.90 | 0.67 |
| 200 | 50 | 2083 | 152 | 0.53 | 0.80 | 0.88 | 0.66 |
| 500 | 0 | 766 | 404 | 0.65 | 0.88 | 0.90 | 0.76 |
| **500** | **100** | 812 | 409 | **0.68** | 0.85 | 0.88 | **0.76** |
| 1000 | 0 | 373 | 830 | 0.65 | 0.85 | 0.88 | 0.74 |
| 1000 | 200 | 410 | 848 | 0.65 | 0.82 | 0.88 | 0.74 |

Vector-only results at the same settings are in `eval/chunking_results.md`.

### What I learned

- **Hybrid beat vector-only at all six chunk settings** on hit@1 (by 0.05 to 0.13) and MRR (by 0.04 to 0.07). A consistent gap across settings is stronger evidence than one row.
- **The reranker did not help here.** Its hit@1 was lower than hybrid's (0.60 vs 0.68), hit@3 and hit@5 were equal, and it was about 26 times slower. A plausible reason is that this reranker was trained on web-search passages, while the chunks are noisy PDF text. I did not test that explanation.
- **200-character chunks were clearly worse.** They carry too little context and inflate the index to about 2,000 chunks.
- **500 and 1000 are close** (MRR 0.76 vs 0.74), which is within two questions, so I don't claim a winner. I chose 500/100 for the best hit@1.
- **Overlap showed no consistent effect.** It raised hit@1 at size 500 but lowered hit@3 at both 500 and 1000.
- **Pure keyword search is weak alone**, because common words like "what" and "used" match unrelated pages, but it adds value when merged with vector search.
- **Hit@5 stalls near 0.90** for every setting of 500 or more, so the remaining misses are probably not a chunking problem.

### Error analysis

With hybrid + rerank, 5 of 40 questions missed the right page in the top 5. In 4 of them the right paper was retrieved but the wrong page, and one retrieved the wrong paper (a paraphrased question that never used the paper's own terms). Several misses are paraphrase questions, but with only 5 of them this is a hint, not a conclusion.

## Bugs found and fixed

| Bug | Cause | Fix |
|---|---|---|
| Only the last PDF page was kept | A mis-indented line made the "keep this page" check run once after the loop | Fixed; unit tests assert page numbers, which caught it |
| Crash on short collection names | ChromaDB needs names of 3 or more characters | Added validation with a clear error, plus a test |
| Correct answers flagged as "no verifiable citation" | The LLM wrote full-width brackets 【2】 instead of [2] | Normalise bracket styles before parsing, with regression tests |
| Keyword search returned nothing on a 2-page upload | BM25 scores a word as zero when it occurs in half of a tiny index | Test fixed; documented as a limitation for very small uploads |
| CI failed on first push | Unsorted imports, and several files had never been committed | Fixed imports, pinned the ruff rule set in `pyproject.toml`, and committed the missing files |

## Run it locally

```bash
git clone https://github.com/Aman-Dev101/pdf-rag-assistant.git
cd pdf-rag-assistant
python -m venv .venv && .venv\Scripts\activate      # macOS/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt && pip install -e .
cp .env.example .env                                  # add your LLM key (Groq free plan works)
python -m rag.samples                                 # downloads and indexes the 5 sample papers
streamlit run app.py                                  # UI at http://localhost:8501
uvicorn rag.api:app --reload                          # API docs at http://127.0.0.1:8000/docs
```

Command line: `python -m rag.cli ask "How many attention heads are used?"`, `python -m rag.cli compare "<question>"`.
Evaluate: `python -m rag.evaluate eval/questions.csv`. Chunking experiments: `python -m rag.experiments`.
Tests: `pytest -m "not slow"` (the `slow` tests download models). Docker: `docker build -t pdf-rag-assistant .`

## Tech stack

Python 3.12+, PyMuPDF, sentence-transformers (`BAAI/bge-small-en-v1.5`, `cross-encoder/ms-marco-MiniLM-L-6-v2`), ChromaDB, rank-bm25, FastAPI, Streamlit, Docker, GitHub Actions, pytest, ruff. LLM: `openai/gpt-oss-20b` on Groq by default, configurable.

## Known limitations

- Chunks never cross page boundaries, so a sentence that runs across two pages is split.
- PDF extraction keeps figure captions and table fragments as noise. There is no OCR, so scanned PDFs are rejected.
- Hyphen rejoining can wrongly merge a real compound split at a line end ("state-of-the-art").
- The evaluation set is small (40 questions, 5 paraphrase questions) and labelled by one person at page level.
- Chunking settings were compared at a fixed top-5 chunks, so small chunks cover less text per query.
- On very small uploads (1 or 2 pages) keyword search contributes nothing, and only vector search works.
- The demo uses free-tier LLM limits, so it caps questions per session. Uploaded PDFs are sent to the LLM provider, so don't upload private documents.
- Tested manually on one unseen non-ML PDF (an urban water conservation report); no systematic answer-quality evaluation yet.

## Roadmap (not done yet)

- Audit page labels for four near-miss questions, and add about 10 more paraphrase questions
- Evaluate answer quality: faithfulness, and behaviour on the unanswerable questions
- Try a top-k sweep (hit@8), weighted fusion, BM25 with stopword removal or a different idf, and cross-page chunking
- Try query rewriting (costs an extra LLM call) and a stricter answer prompt, and measure whether either helps
- Fine-tune the embedding model on Colab and compare Hit@k before and after
- Bump GitHub Actions versions, and deploy to the Space automatically from CI

## Project layout

```
src/rag/    ingest, chunking, embeddings, store, retrieval, generate, service, api, samples, evaluate, experiments, cli
app.py      Streamlit UI
eval/       questions.csv, results.md, chunking_results.md
tests/      unit tests (fast and slow)
```

## License

MIT