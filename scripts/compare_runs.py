"""Compare two saved retrieval runs, question by question.

    python scripts/compare_runs.py evals/results/retrieval__vector_bge-m3__dev.json \
                                   evals/results/retrieval__vector_e5-small__dev.json

The totals say WHETHER one run is better; the flipped questions say WHY.
With ~40 questions, one question is ~2.5 points, so always read the list.
"""
import json
import sys

if len(sys.argv) != 3:
    sys.exit(__doc__)
a, b = (json.load(open(p, encoding="utf-8")) for p in sys.argv[1:])
k = a["k"]
metric = f"recall@{k}"

print(f"A = {a['retriever']}   B = {b['retriever']}   split: {a['split']}\n")
print(f"{'':<16}{'A':>8}{'B':>8}{'B-A':>8}")
for m in [f"hit@1", f"hit@{k}", metric, f"all_found@{k}", "mrr", "recall@30"]:
    if m not in a["summary"] or m not in b["summary"]:
        continue                     # runs saved before this metric existed
    va, vb = a["summary"][m], b["summary"][m]
    print(f"{m:<16}{va:>8.2f}{vb:>8.2f}{vb - va:>+8.2f}")
la, lb = a.get("latency_ms", {}).get("p50"), b.get("latency_ms", {}).get("p50")
if la and lb:
    print(f"{'latency p50 ms':<16}{la:>8.0f}{lb:>8.0f}{lb - la:>+8.0f}")

qa = {q["id"]: q for q in a["questions"]}
qb = {q["id"]: q for q in b["questions"]}
better = [i for i in qa if i in qb and qb[i][metric] > qa[i][metric]]
worse = [i for i in qa if i in qb and qb[i][metric] < qa[i][metric]]
rank_moves = [i for i in qa if i in qb and qa[i][metric] == qb[i][metric]
              and qa[i]["rr"] != qb[i]["rr"]]


def show(title, ids):
    print(f"\n{title} ({len(ids)})")
    for i in ids:
        print(f"  {i} [{qa[i]['category']}, {qa[i]['language']}] "
              f"{metric} {qa[i][metric]:.1f} -> {qb[i][metric]:.1f}, "
              f"rr {qa[i]['rr']:.2f} -> {qb[i]['rr']:.2f}   {qa[i]['question'][:70]}")


show("B fixed", better)
show("B broke", worse)
show("same recall, rank changed", rank_moves)