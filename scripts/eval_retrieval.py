"""Score retrieval on the eval set.

    python scripts/eval_retrieval.py                     # bge-m3, dev split
    python scripts/eval_retrieval.py --model e5-small
    python scripts/eval_retrieval.py --show-misses       # what came back instead
    python scripts/eval_retrieval.py --retriever bm25
    python scripts/eval_retrieval.py --retriever hybrid --cap 2
    python scripts/eval_retrieval.py --mmr 0.7
    python scripts/eval_retrieval.py --retriever hybrid --rerank 30 --cap 2
    python scripts/eval_retrieval.py --rerank 30 --cap 2 --fp16 --rerank-batch 32
    python scripts/eval_retrieval.py --default           # the chosen setup (Step 4)
    python scripts/eval_retrieval.py --default --split test   # only for final numbers!

Only answerable questions are scored here: an unanswerable question has no
right document to find. Whether the assistant then says "I don't know" is
checked later, in the answer evaluation.

Each run is saved to evals/results/ so runs can be compared later with
scripts/compare_runs.py.
"""
import argparse
import json
import statistics
import subprocess
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from travel_assistant.evals.retrieval_metrics import (
    doc_group, hit_at_k, mean, recall_at_k, reciprocal_rank)
from travel_assistant.ingest.embedder import MODELS
from travel_assistant.retrieval.retriever import (
    DEFAULT_RETRIEVER, build_retriever, default_retriever)

ROOT = Path(__file__).resolve().parent.parent

ap = argparse.ArgumentParser()
ap.add_argument("--default", action="store_true",
                help=f"use the chosen setup {DEFAULT_RETRIEVER}; other retriever options are ignored")
ap.add_argument("--retriever", default="vector", choices=["vector", "bm25", "hybrid"])
ap.add_argument("--model", default="bge-m3", choices=list(MODELS))
ap.add_argument("--cap", type=int, help="at most N chunks per document")
ap.add_argument("--mmr", type=float, metavar="LAMBDA", help="MMR re-ordering, e.g. 0.7")
ap.add_argument("--rerank", type=int, metavar="N", help="rerank the top N candidates, e.g. 30")
ap.add_argument("--rerank-batch", type=int, default=16, help="pairs per reranker model pass")
ap.add_argument("--fp16", action="store_true", help="run the reranker in half precision")
ap.add_argument("--split", default="dev", choices=["dev", "test", "all"])
ap.add_argument("-k", type=int, default=5)
ap.add_argument("--show-misses", action="store_true")
args = ap.parse_args()

if args.split != "dev":
    print(f"NOTE: scoring the '{args.split}' split. Use test only for the final, frozen setup.\n")

questions = [json.loads(line) for line in open(ROOT / "evals/questions.jsonl", encoding="utf-8")]
questions = [q for q in questions if q["answerable"] and q["source_files"]
             and (args.split == "all" or q["split"] == args.split)]

retriever = default_retriever() if args.default else build_retriever(
                            args.retriever, args.model, cap=args.cap, mmr=args.mmr,
                            rerank=args.rerank, rerank_batch=args.rerank_batch, fp16=args.fp16)
K_VALUES = sorted({1, 3, args.k, 10})
POOL = 30        # recall@30 = "is the right document among the candidates at all?"
deepest = POOL

retriever.retrieve("warm-up", k=1)          # load the model before timing anything

rows, latencies = [], []
for q in questions:
    t0 = time.perf_counter()
    hits = retriever.retrieve(q["question"], k=deepest)   # default: current versions only
    latencies.append((time.perf_counter() - t0) * 1000)
    docs = [h.doc_file for h in hits]
    rel = q["source_files"]
    row = {"id": q["id"], "category": q["category"], "language": q["language"],
           "question": q["question"], "relevant": rel,
           "retrieved": [{"doc_file": h.doc_file, "chunk_index": h.chunk_index,
                          "score": round(h.score, 4)} for h in hits[:10]],
           "rr": reciprocal_rank(docs[:args.k], rel),
           f"recall@{POOL}": recall_at_k(docs, rel, POOL)}
    for k in K_VALUES:
        row[f"hit@{k}"] = hit_at_k(docs, rel, k)
        row[f"recall@{k}"] = recall_at_k(docs, rel, k)
    rows.append(row)


def summarise(subset):
    out = {"n": len(subset), "mrr": mean([r["rr"] for r in subset])}
    for k in K_VALUES:
        out[f"hit@{k}"] = mean([r[f"hit@{k}"] for r in subset])
        out[f"recall@{k}"] = mean([r[f"recall@{k}"] for r in subset])
    out[f"all_found@{args.k}"] = mean([float(r[f"recall@{args.k}"] == 1) for r in subset])
    out[f"recall@{POOL}"] = mean([r[f"recall@{POOL}"] for r in subset])
    return out


COLS = ([f"hit@{k}" for k in K_VALUES]
        + [f"recall@{args.k}", f"all_found@{args.k}", "mrr", f"recall@{POOL}"])


def print_table(title, groups):
    print(f"\n{title:<12}{'n':>4}" + "".join(f"{c:>13}" for c in COLS))
    for name, subset in groups.items():
        s = summarise(subset)
        print(f"{name:<12}{s['n']:>4}" + "".join(f"{s[c]:>13.2f}" for c in COLS))


def grouped(field):
    groups = defaultdict(list)
    for r in rows:
        groups[r[field]].append(r)
    return dict(sorted(groups.items()))


try:
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                            capture_output=True, text=True).stdout.strip() or "unknown"
except OSError:
    commit = "unknown"

p50 = statistics.median(latencies)
p95 = sorted(latencies)[int(0.95 * (len(latencies) - 1))]
print(f"retriever: {retriever.name}   split: {args.split}   questions scored: {len(rows)}")
print(f"latency per query: p50 {p50:.0f} ms, p95 {p95:.0f} ms   commit: {commit}")
print_table("overall", {"all": rows})
print_table("category", grouped("category"))
print_table("language", grouped("language"))

misses = [r for r in rows if r[f"recall@{args.k}"] < 1]
print(f"\n{len(misses)} questions with recall@{args.k} < 1:", " ".join(r["id"] for r in misses))
if args.show_misses:
    for r in misses:
        found = {doc_group(d["doc_file"]) for d in r["retrieved"][:args.k]}
        print(f"\n{r['id']} [{r['category']}, {r['language']}] {r['question']}")
        print("   missing:   ", ", ".join(d for d in r["relevant"] if doc_group(d) not in found))
        for i, d in enumerate(r["retrieved"], 1):
            mark = "*" if doc_group(d["doc_file"]) in {doc_group(x) for x in r["relevant"]} else " "
            cut = "   ---- top-k cut-off ----\n" if i == args.k + 1 else ""
            print(f"{cut}   {mark}{i:>2}. {d['score']:.3f}  {d['doc_file']} #{d['chunk_index']}")

name = retriever.name.replace(":", "_").replace("+", "_")
out = ROOT / f"evals/results/retrieval__{name}__{args.split}.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps({
    "retriever": retriever.name, "split": args.split, "k": args.k, "commit": commit,
    "run_at": datetime.now().isoformat(timespec="seconds"),
    "latency_ms": {"p50": round(p50, 1), "p95": round(p95, 1)},
    "summary": summarise(rows),
    "by_category": {g: summarise(s) for g, s in grouped("category").items()},
    "by_language": {g: summarise(s) for g, s in grouped("language").items()},
    "questions": rows}, ensure_ascii=False, indent=1))
print(f"\nsaved {out.relative_to(ROOT)}")