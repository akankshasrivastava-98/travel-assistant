# Retrieval experiments

All runs on the dev split (34 answerable questions), k=5, current policy versions only.

| # | Date | Retriever | hit@1 | hit@5 | all_found@5 | MRR | p50 ms | Decision |
|---|---|---|---|---|---|---|---|---|
| 1 | 2026-12-20 | vector bge-m3 | 0.85 | 1.00 | 0.85 | 0.91 | 27 | baseline, default |
| 2 | 2026-12-20 | vector e5-small | 0.71 | 0.82 | 0.62 | 0.76 | 12 | rejected |

## Notes
- **#2:** e5-small broke 9 questions, fixed 1. Fails on Hinglish (q017, q051: romanised
  Hindi + typos), distractors (q042: "TDR" pulled it to IRCTC), Hindi (q025).
  15 ms faster, but irrelevant next to LLM latency. Reconsider only if RAM limits deployment.
- **Remaining misses (bge-m3):** all multi-document questions; one document takes 3–4 of
  the 5 places (q014, q028, q034). q030: exact operator name underweighted.
  q038: v1 hidden by is_current filter, by design (needs date-aware filter).
- hit@5 is saturated on dev; from here, judge changes by all_found@5 and MRR.