"""Compare two judges that graded the SAME answers.

    python scripts/compare_judges.py evals/results/answers__..._v1__dev__judge-gemini.json \
                                     evals/results/answers__..._v1__dev.json

Where two judges from different model families agree, the verdict is probably
right. Where they disagree, at least one is wrong: check those by hand first.
"""
import json
import sys
from collections import Counter

if len(sys.argv) != 3:
    sys.exit(__doc__)
a, b = (json.load(open(p, encoding="utf-8")) for p in sys.argv[1:])
print(f"A: {a['judge_model']}   B: {b['judge_model']}\n")

qa = {r["id"]: r for r in a["questions"]}
qb = {r["id"]: r for r in b["questions"]}
both = [i for i in qa if i in qb and qa[i].get("judge") and qb[i].get("judge")]

changed = [i for i in both if qa[i].get("answer") != qb[i].get("answer")]
if changed:
    print(f"WARNING: {len(changed)} answers differ between the runs ({', '.join(changed)}); "
          "those are not a fair judge comparison.\n")

pairs = Counter((qa[i]["judge"]["correct"], qb[i]["judge"]["correct"]) for i in both)
agree = sum(n for (x, y), n in pairs.items() if x == y)
print(f"graded by both: {len(both)}   same verdict: {agree} ({agree / len(both):.0%})\n")

labels = ["yes", "partial", "no"]
print("rows = A, columns = B")
print(f"{'':>9}" + "".join(f"{l:>9}" for l in labels))
for x in labels:
    print(f"{x:>9}" + "".join(f"{pairs.get((x, y), 0):>9}" for y in labels))

for field in ("abstained", "contradicts_itself", "language_ok"):
    diff = [i for i in both if qa[i]["judge"].get(field) != qb[i]["judge"].get(field)]
    if diff:
        print(f"\n'{field}' differs on: {', '.join(diff)}")

disagree = [i for i in both if qa[i]["judge"]["correct"] != qb[i]["judge"]["correct"]]
print(f"\nverdicts that differ ({len(disagree)}), check these by hand first:")
for i in disagree:
    print(f"\n  {i} [{qa[i]['category']}, {qa[i]['language']}] {qa[i]['question'][:80]}")
    print(f"    A {qa[i]['judge']['correct']:<7} {qa[i]['judge'].get('reason', '')}")
    print(f"    B {qb[i]['judge']['correct']:<7} {qb[i]['judge'].get('reason', '')}")

only = sorted(set(qa) ^ set(qb) | {i for i in qa if i in qb and not (qa[i].get('judge') and qb[i].get('judge'))})
if only:
    print(f"\nnot graded by both: {', '.join(only)}")