# Retrieval: design, experiments and results

How the assistant finds the policy text it answers from, why it is built this way,
and how well it works. Every number here comes from `scripts/eval_retrieval.py` on the
labelled question set in `evals/questions.jsonl`; the full experiment log is in
`evals/results/README.md`.

## Final setup

```
question
  -> bge-m3 vector search in Qdrant, top 16 candidates          (~30 ms)
  -> bge-reranker-v2-m3 cross-encoder, fp16, re-scores the 16  (~900 ms on an M-series Mac)
  -> at most 2 chunks per document
  -> top 5 chunks to the LLM
```

Old policy versions stay in the index but are filtered out by default (`is_current`).
In code: `default_retriever()` in `src/travel_assistant/retrieval/retriever.py`.

## Results

Retrieval is judged at document level: a question is answered from one or more
`source_files`; translations of the same page (`_en` / `_hi`) count as one document.

| Split | Setup | hit@1 | recall@5 | all docs found@5 | MRR | p50 latency |
|---|---|---|---|---|---|---|
| dev (34 q) | vector baseline | 0.85 | 0.92 | 0.85 | 0.91 | 29 ms |
| dev (34 q) | **final** | 0.85 | 0.97 | 0.94 | 0.91 | ~1.0 s |
| test (16 q) | vector baseline | 0.75 | 0.80 | 0.75 | 0.81 | 32 ms |
| test (16 q) | **final** | **0.88** | **0.89** | **0.81** | **0.91** | ~0.9 s |

The setup was chosen on dev only. Test was run once, after freezing it.
On test the final setup fixed 2 questions and broke none compared with the baseline.
With 16 questions, one question is about 6 points, so the exact values are rough;
the direction (better on every metric, nothing broken) is the reliable part.

## What was tried, and what the data decided

| Idea | Result on dev | Decision |
|---|---|---|
| e5-small instead of bge-m3 | all found 0.85 -> 0.62; fails on Hinglish and distractors | rejected (bge-m3 is 15 ms slower, irrelevant next to the LLM) |
| BM25 keyword search alone | all found 0.59 | rejected |
| Hybrid (vector + BM25, RRF) | hit@1 +0.06 but all found -0.09 | rejected: RRF halves the score of documents only one retriever can find, and BM25 cannot match Hindi to English or paraphrases |
| Max 2 chunks per document | no effect alone; +2 questions after reranking | kept |
| MMR diversification | no gain over the cap, +41 ms | rejected |
| Cross-encoder reranker | all found 0.85 -> 0.94 with the cap | kept |
| Hybrid as the reranker's pool | same as the vector pool once reranked | rejected: simpler without BM25 |
| fp16 reranker | no ranking changed, ~10% faster | kept |
| Rerank 30 / 20 / 16 / 10 candidates | 16 keeps all quality at ~1 s; 10 loses 2 questions | 16 |

Two findings worth knowing:

- **The per-document cap only works after reranking.** Before, the missing second
  document sat far down the list; after reranking it sits just below the cut-off,
  where the cap makes room for it.
- **A profiler caught an eval bug.** The reranker cost turned out to be ~90 ms per
  question-chunk pair, but "rerank 16" and "rerank 30" had measured the same. The
  reranker was scoring `max(k, N)` pairs, and the eval always asks for 30. Fixed,
  with a regression test; the affected runs were discarded.

## Known failures

| Question | Type | Why it fails | Planned fix |
|---|---|---|---|
| q038, q039 | versioning | the old Neelkamal policy is filtered out by design | date-aware filter (`effective_from <= travel date`) |
| q028, q032 | 3-4 operator comparisons | each chunk answers only part of the question; the last operator falls outside the 16 candidates | query decomposition: one search per operator |
| q055 | Hinglish | "main late pahucha aur bus nikal gayi" (I was late) matched policies about *the bus* being late; the right page is not in the top 30 | query rewriting before search |
| q042 | distractor | "TDR" pulls train and TNSTC TDR pages above the KSRTC page | to check in the answer evaluation: does the LLM still answer correctly? |

Observations to verify later, not acted on:

- On test, q032's missing document was at vector rank ~17, just outside the 16
  reranked candidates. 16 was chosen on dev; more labelled data would show whether
  20 is safer. Not changed, because changing it after looking at test would make
  the test number meaningless.
- Reranker scores separate relevant from irrelevant chunks much better than cosine
  scores, but they are low for Hinglish questions even when the top chunk is right
  (UPI refund question: 0.04). A "no relevant document" threshold would need to be
  checked per language before use.

## Reproduce

```bash
python scripts/build_index.py                       # chunks -> bge-m3 -> Qdrant
python scripts/eval_retrieval.py --default          # dev
python scripts/eval_retrieval.py --default --split test
python scripts/search.py "KSRTC cancel 72 hours before departure"
```