# GESCI HR Manual – RAG system + LLM-judge evaluation

Question answering over the GESCI HR Policies & Procedures Manual (`Gesci_Project.txt`), evaluated on the 57 questions in `Gesci_RAG_Evaluation.xlsx`.

**Stack:** chunking (own code) → `gemini-embedding-001` → Pinecone (serverless, cosine) → retrieve top-K → `gemini-3.5-flash-lite` answers with section citations → `gemini-3.5-flash` judges against the expected answer.

## Layout
```
rag/chunking.py   fixed sliding-window and section-aware chunkers (page + section metadata)
rag/core.py       embeddings, Pinecone index build, dense/hybrid retrieval, generation, LLM judge
rag/config.py     models, price table, the experiment grid
rag/run_eval.py   runs every question for a config -> results/<config>.json
rag/report.py     builds Gesci_RAG_Evaluation_filled.xlsx and results/COMPARISON.md
index_pdf.py      original baseline indexing script (1000 words / 200 overlap)
```
Run: `pip install -r requirements.txt`, copy `.env.example` to `.env` and fill in keys, then
`python -m rag.run_eval` (all experiments; skips finished ones) and `python -m rag.report`.

## Judge
Per question the judge sees question, expected answer and response and returns 1–5 for
**correctness**, **citation** (same manual section as expected) and **conciseness**, plus a written justification.
`overall` (0–100) = 50 % correctness + 30 % citation + 20 % conciseness, rescaled. Judge is a different model than the generator, temperature 0.

## Results (57 questions each)
Cost = generation cost per 100 queries (USD) from measured token usage; latency = retrieve + generate, mean seconds (judge excluded).

| config | chunking | K | dim | retrieval | overall | correct | cite | concise | latency s | $/100q |
|---|---|---|---|---|---|---|---|---|---|---|
| fixed500_o0_k4 | fixed 500w/0 | 4 | 768 | dense | **93.0** | 4.65 | 4.75 | 4.84 | 1.88 | 0.0295 |
| fixed300_o50_k4 | fixed 300w/50 | 4 | 768 | dense | 92.7 | 4.63 | 4.77 | 4.81 | 1.80 | 0.0198 |
| fixed500_o100_k4 | fixed 500w/100 | 4 | 768 | dense | 92.3 | 4.60 | 4.75 | 4.84 | 1.71 | 0.0295 |
| section400_k6_d1536 | section ≤400w | 6 | 1536 | dense | 91.9 | 4.67 | 4.60 | 4.82 | 1.84 | 0.0233 |
| section400_k4 | section ≤400w | 4 | 768 | dense | 91.8 | 4.67 | 4.56 | 4.86 | 1.79 | **0.0174** |
| section400_k6_hybrid | section ≤400w | 6 | 768 | dense+BM25 (RRF) | 91.7 | 4.67 | 4.53 | 4.88 | 1.91 | 0.0249 |
| section400_k6 | section ≤400w | 6 | 768 | dense | 91.6 | 4.67 | 4.53 | 4.86 | 1.76 | 0.0236 |
| section400_k10 | section ≤400w | 10 | 768 | dense | 91.3 | 4.63 | 4.54 | 4.86 | 1.67 | 0.0357 |
| section400_k6_d256 | section ≤400w | 6 | 256 | dense | 90.7 | 4.60 | 4.61 | 4.74 | 1.67 | 0.0235 |
| baseline_fixed1000_k4 | fixed 1000w/200 | 4 | 768 | dense | 88.2 | 4.39 | 4.63 | 4.72 | 1.69 | 0.0540 |
| section400_k2 | section ≤400w | 2 | 768 | dense | 87.4 | 4.46 | 4.44 | 4.68 | 1.53 | 0.0112 |

Full table: `results/COMPARISON.md`; per-question responses, scores and justifications: `Gesci_RAG_Evaluation_filled.xlsx` (sheet 1 = best config, plus `Experiments` and `Per-question scores`).

## Takeaways
- **Chunk size matters most.** The original 1000-word chunks scored lowest of the reasonable options (88.2) and were the most expensive (~$0.054/100q, ~2x the prompt tokens) – big chunks dilute the relevant passage. Moving to 300–500 words gives +4–5 points at roughly half the cost.
- **Overlap barely matters** (0 vs 100 words: within noise); the manual is already organised in short numbered sections.
- **Top-K:** K=2 loses ~4 points (multi-part and "list every …" questions need several passages); K=4→10 gives no gain and costs ~2x more tokens. K≈4–6 is the sweet spot.
- **Embedding dimension:** 256 / 768 / 1536 all land within ~1–2 points; 768 is a good default, 256 is viable if storage matters.
- **Hybrid BM25 + dense** did not help over dense alone on this small, well-structured document (and adds latency/complexity).
- **Section-aware chunking** gives the best correctness (4.67) and the cheapest good config (K=4, $0.0174/100q), but slightly lower citation scores than fixed chunks.
- **Remaining failures** are mostly aggregation questions ("list every situation where a 7-day period applies", Q55) and answers that omit a secondary detail; these need multi-hop/query-decomposition retrieval, not tuning.

## Caveats (please read)
- Each config was run once. Re-running the same config moved the score by about ±1–2 points (LLM nondeterminism), so **the top ~6 configs are statistically indistinguishable**; only the gaps vs the 1000-word baseline, K=2 and (to a lesser degree) 256-dim are clearly real. A recommended production pick is therefore `section400_k4` (near-top quality, lowest cost) rather than the nominal #1.
- The LLM judge is a single model and can be lenient/strict inconsistently; spot-check justifications in the spreadsheet.
- Prices in `rag/config.py` are placeholder list prices (not verified) – the *relative* cost between configs is reliable (token counts are measured), absolute dollars are not.
- Bug found and fixed during the experiments: freshly written Pinecone serverless namespaces are eventually consistent, and querying right after upsert returned zero matches for a few questions (this temporarily depressed three runs, one to 66 points). `build_index` now waits until all vectors are visible and retrieval raises on an empty result; the affected runs were re-done.
