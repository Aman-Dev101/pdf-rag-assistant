Questions evaluated: 40 answerable (4 unanswerable skipped); 812 chunks indexed

| mode | hit@1 | hit@3 | hit@5 | mrr@5 | ms/query |
|---|---|---|---|---|---|
| vector | 0.55 | 0.82 | 0.90 | 0.69 | 84 |
| bm25 | 0.55 | 0.75 | 0.82 | 0.65 | 7 |
| hybrid | 0.68 | 0.85 | 0.88 | 0.76 | 34 |
| hybrid_rerank | 0.60 | 0.85 | 0.88 | 0.71 | 887 |

hit@3 by question type:

| type (n) | vector | bm25 | hybrid | hybrid_rerank |
|---|---|---|---|---|
| concept (6) | 1.00 | 0.83 | 1.00 | 1.00 |
| fact (20) | 0.80 | 0.70 | 0.90 | 0.90 |
| keyword (5) | 0.80 | 0.80 | 0.80 | 0.80 |
| multi_page (4) | 1.00 | 1.00 | 1.00 | 1.00 |
| paraphrase (5) | 0.60 | 0.60 | 0.40 | 0.40 |
